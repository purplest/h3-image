/* AppState: the app-level state machine (PLAN-macos-app.md).
 *
 *   noWeights -> downloading | located -> ready -> generating -> ready
 *
 * Every screen is a function of this state; generation runs on the
 * Generator's serial queue and reports back here on the main actor. */
import Foundation
import SwiftUI
import ServiceManagement

enum Tab: String, CaseIterable, Identifiable {
    case generate, gallery, settings
    var id: String { rawValue }
}

/* The four user-visible steps of a generation; engine phases map onto
 * them. Internal so RunState and the progress view share one mapping. */
enum RunStep: Int, CaseIterable {
    case encode, prepare, denoise, decode

    static func step(for phase: String) -> RunStep {
        switch phase {
        case "encode prompt": return .encode
        case "load DiT blocks", "refine text": return .prepare
        case "denoise block", "denoise step": return .denoise
        case "decode image": return .decode
        default: return .encode
        }
    }

    var titleKey: String {
        switch self {
        case .encode: return "gen.step.encode"
        case .prepare: return "gen.step.prepare"
        case .denoise: return "gen.step.denoise"
        case .decode: return "gen.step.decode"
        }
    }
}

struct RunState {
    var phase = ""
    var completed = 0
    var total = 0
    var params: GenParams
    var startedAt = Date()

    /* Denoise bookkeeping. The engine reports blocks 1..50 (resetting at
     * every step) plus a step-boundary callback whose completed value is
     * off-by-one odd (2..7 of 6), so mixing the two made the bar run
     * backwards at each step start. Instead: count step boundaries and
     * keep the current block — the sub-progress is then monotonic by
     * construction. */
    var denoiseStep = 0          /* steps fully done */
    var denoiseBlock = 0         /* 0-based block within the current step */
    var denoiseStepTotal = 6
    var denoiseBlockTotal = 50
    var barValue = 0.0           /* monotonic overall fraction */

    var elapsed: Double { Date().timeIntervalSince(startedAt) }

    mutating func apply(_ event: ProgressEvent) {
        switch event.phase {
        case "denoise block":
            if event.total > 0 { denoiseBlockTotal = event.total }
            denoiseBlock = min(max(event.completed - 1, 0),
                               denoiseBlockTotal - 1)
        case "denoise step":
            if event.total > 0 { denoiseStepTotal = event.total }
            denoiseStep = min(denoiseStep + 1, denoiseStepTotal)
            denoiseBlock = 0
        default:
            break
        }
        phase = event.phase
        completed = event.completed
        total = event.total
        barValue = max(barValue, overallFraction)
    }

    /* Overall 0..1: step index plus that step's own slice. The prepare
     * step has two sub-phases (streamed weight load, then refine), so
     * they split its slice in half; everything else is completed/total. */
    var overallFraction: Double {
        let steps = Double(RunStep.allCases.count)
        let index = Double(RunStep.step(for: phase).rawValue)
        let slice: Double
        switch phase {
        case "denoise block", "denoise step":
            let st = Double(denoiseStepTotal > 0 ? denoiseStepTotal : 6)
            let bl = Double(denoiseBlockTotal > 0 ? denoiseBlockTotal : 50)
            slice = min(1, (Double(denoiseStep)
                            + Double(denoiseBlock) / bl) / st)
        case "load DiT blocks":
            slice = total > 0
                ? 0.5 * min(1, Double(completed) / Double(total)) : 0
        case "refine text":
            slice = total > 0
                ? 0.5 + 0.5 * min(1, Double(completed) / Double(total))
                : 0.5
        default:
            slice = total > 0 ? min(1, Double(completed) / Double(total)) : 0
        }
        return min(1, (index + slice) / steps)
    }
}

struct RunResult {
    var output: GenOutput
    var item: GalleryItem
    var pngURL: URL?
}

@MainActor
final class AppState: ObservableObject {
    @Published var settings: AppSettings
    @Published var selectedTab: Tab = .generate

    /* Weights */
    @Published var weightsPath: String?      /* nil -> not usable yet */
    @Published var weightsManaged = false
    @Published var weightsBroken = false     /* a custom path went missing */

    /* Run. showRunProgress flips exactly ONCE per generation and stays
     * true until it finishes: the progress sheet must never be bound to
     * `run` itself, which changes ~300 times per run (once per denoise
     * block) — rapid binding changes made SwiftUI re-present the sheet,
     * popping a window per step. */
    @Published var run: RunState?
    @Published var showRunProgress = false
    @Published var result: RunResult?
    @Published var errorMessage: String?
    @Published var cancelled = false

    /* Cross-view handoff: gallery "re-run" fills the generate form. */
    @Published var pendingRerun: GalleryItem?

    let generator = Generator()
    let gallery = Gallery()
    let downloader = WeightsDownloadManager()

    init() {
        settings = SettingsStore.shared.load()
        Localize.language = settings.language
        refreshWeights()
    }

    var canGenerate: Bool { weightsPath != nil && run == nil }

    var downloadInProgress: Bool { downloader.isRunning }

    /* ---- settings ---- */

    func updateSettings(_ mutate: (inout AppSettings) -> Void) {
        let languageBefore = settings.language
        mutate(&settings)
        if settings.language != languageBefore {
            Localize.language = settings.language
            Localize.reset()
            objectWillChange.send()   /* re-render localized strings */
        }
        if settings.loginItem {
            try? SMAppService.mainApp.register()
        } else {
            try? SMAppService.mainApp.unregister()
        }
        SettingsStore.shared.save(settings)
        refreshWeights()
    }

    /* ---- weights ---- */

    func refreshWeights() {
        if let found = WeightsFolders.locate(settings: settings) {
            weightsPath = found.path
            weightsManaged = found.managed
            weightsBroken = false
        } else {
            weightsPath = nil
            weightsManaged = false
            weightsBroken = settings.weightsPath != nil
        }
    }

    func weightsWeightsDirURL() -> URL {
        URL(fileURLWithPath: weightsPath ?? AppPaths.managedWeights.path)
    }

    func beginDownload(source: WeightsSource) {
        let dest = AppPaths.managedWeights
        downloader.start(source: source, dest: dest) { [weak self] success in
            guard let self else { return }
            if success {
                /* Point the app at the freshly downloaded directory. */
                self.updateSettings { $0.weightsPath = nil }
                self.refreshWeights()
            }
        }
    }

    /* ---- generation ---- */

    func startGeneration(prompt: String, references: [String],
                         width: Int, height: Int, minArea: Int64,
                         seed: UInt64) {
        guard canGenerate, let weightsPath = weightsPath else { return }
        var params = GenParams(prompt: prompt, references: references,
                               width: width, height: height, minArea: minArea,
                               seed: seed, weightsDir: weightsPath)
        params.engineRaw = settings.engine.engineRaw
        params.splitPercent = settings.splitPercent
        params.weightsModeRaw = settings.weightsMode.configRaw

        run = RunState(params: params)
        showRunProgress = true
        result = nil
        errorMessage = nil
        cancelled = false

        generator.generate(
            params,
            onProgress: { [weak self] event in
                Task { @MainActor in
                    self?.run?.apply(event)
                }
            },
            completion: { [weak self] outcome in
                Task { @MainActor in self?.finishGeneration(outcome) }
            })
    }

    func cancelGeneration() {
        generator.cancelActive()
    }

    private func finishGeneration(_ outcome: Result<GenOutput, GenError>) {
        let params = run?.params
        run = nil
        showRunProgress = false
        switch outcome {
        case .failure(.cancelled):
            cancelled = true
        case .failure(.failed(let message)):
            errorMessage = message
        case .success(let output):
            guard let params else { return }
            let item = GalleryItem(
                id: Gallery.newID(),
                prompt: params.prompt,
                references: params.references,
                width: output.width, height: output.height,
                canvasWidth: output.canvasWidth,
                canvasHeight: output.canvasHeight,
                seed: params.seed,
                engine: settings.engine.rawValue,
                splitPercent: settings.engine == .split ? settings.splitPercent
                    : nil,
                weightsMode: settings.weightsMode.rawValue,
                weightsDir: params.weightsDir,
                neuralEngine: output.neuralEngine,
                secondsTotal: output.secondsTotal,
                secondsText: output.secondsText,
                secondsDit: output.secondsDit,
                secondsVae: output.secondsVae,
                imageTokens: output.imageTokens,
                createdAt: Date())
            var pngURL: URL?
            if let png = Gallery.pngData(pixels: output.pixels,
                                         width: output.width,
                                         height: output.height) {
                pngURL = gallery.save(png: png, item: item)
            }
            result = RunResult(output: output, item: item, pngURL: pngURL)
            /* Remember the form state for next launch. */
            updateSettings {
                $0.lastPrompt = params.prompt
                $0.lastSeed = params.seed
            }
        }
    }

    /* Gallery re-run: load the item's parameters into the form. */
    func applyRerun(_ item: GalleryItem) {
        pendingRerun = item
        selectedTab = .generate
    }

    func resetTuning() {
        updateSettings {
            $0.engine = .auto
            $0.splitPercent = 25
            $0.weightsMode = .auto
        }
    }

    func resetAllSettings() {
        let keep = (weightsPath: settings.weightsPath,
                    source: settings.weightsSource,
                    license: settings.licenseAcceptedVersion)
        settings = AppSettings()
        settings.weightsPath = keep.weightsPath
        settings.weightsSource = keep.source
        settings.licenseAcceptedVersion = keep.license
        SettingsStore.shared.save(settings)
        Localize.language = settings.language
        Localize.reset()
        refreshWeights()
        objectWillChange.send()
    }

    /* Diagnostics snapshot for the clipboard. */
    func diagnostics() -> String {
        var lines: [String] = []
        lines.append("H3 Image \(Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?")")
        lines.append("macOS \(ProcessInfo.processInfo.operatingSystemVersionString)")
        lines.append("chip: \(ProcessInfo.processInfo.activeProcessorCount) cores, \(ProcessInfo.processInfo.physicalMemory / (1024 * 1024 * 1024)) GiB")
        lines.append("weights: \(weightsPath ?? "(none)")\(weightsManaged ? " (app-managed)" : "")")
        lines.append("engine: \(settings.engine.rawValue) split=\(settings.splitPercent) weightsMode=\(settings.weightsMode.rawValue)")
        if let err = errorMessage {
            lines.append("lastError: \(err)")
        }
        if let data = try? JSONEncoder.prettyPrinted.encode(settings),
           let json = String(data: data, encoding: .utf8) {
            lines.append("settings: \(json)")
        }
        return lines.joined(separator: "\n")
    }
}