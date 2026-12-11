/* GenerateView: the core screen — prompt, reference images (edit path),
 * size presets, seed, engine picker, and the run/result panes. Size
 * presets compute W/H/min-area so users never see those flags. */
import SwiftUI
import AppKit
import UniformTypeIdentifiers

enum SeedMode: String, CaseIterable, Identifiable {
    case random, fixed, reuse
    var id: String { rawValue }
}

struct GenerateView: View {
    @EnvironmentObject var state: AppState

    @State private var prompt = ""
    @State private var references: [String] = []
    @State private var presetName = "square1024"
    @State private var customWidth = 1024
    @State private var customHeight = 1024
    @State private var seedMode: SeedMode = .random
    @State private var seedText = ""
    @State private var isDropping = false
    @State private var loadError: String?

    private var isCustom: Bool { presetName == "custom" }

    var body: some View {
        HStack(spacing: 0) {
            form
                .frame(width: 400)
            Divider()
            resultPane
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        /* Presented from the stored flag (flips once per run), never
         * from `run` — see AppState.showRunProgress. */
        .sheet(isPresented: $state.showRunProgress) {
            RunProgressView()
        }
        .onAppear(perform: loadFromSettings)
        .onChange(of: state.pendingRerun) { _, item in
            guard let item else { return }
            apply(item)
            state.pendingRerun = nil
        }
    }

    /* ---- left column: the form ---- */

    private var form: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                promptSection
                referencesSection
                sizeSection
                seedSection
                engineSection
                Button {
                    start()
                } label: {
                    Label(L("gen.generate"), systemImage: "sparkles")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(!state.canGenerate || prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .keyboardShortcut(.return, modifiers: .command)

                if let error = state.errorMessage ?? loadError {
                    Label(error, systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.red)
                        .font(.callout)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if state.cancelled {
                    Label(L("run.cancelled"), systemImage: "stop.circle")
                        .foregroundStyle(.secondary)
                        .font(.callout)
                }
                if state.weightsPath == nil {
                    Label(L("gen.wait.weights"), systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                        .font(.callout)
                }
            }
            .padding(20)
        }
    }

    private var promptSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(L("gen.prompt")).font(.headline)
            TextEditor(text: $prompt)
                .font(.body)
                .scrollContentBackground(.hidden)
                .frame(height: 96)
                .padding(6)
                .background(Color(nsColor: .textBackgroundColor))
                .overlay(RoundedRectangle(cornerRadius: 6)
                    .stroke(Color(nsColor: .separatorColor)))
        }
    }

    private var referencesSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(L("gen.refs")).font(.headline)
                Spacer()
                Text("\(references.count)/16")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Button {
                    addReferences()
                } label: {
                    Image(systemName: "plus.circle")
                }
                .buttonStyle(.borderless)
                .help(L("gen.refs.add"))
                .disabled(references.count >= 16)
                if !references.isEmpty {
                    Button {
                        references.removeAll()
                    } label: {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(.borderless)
                    .help(L("gen.refs.clear"))
                }
            }
            VStack(spacing: 4) {
                ForEach(Array(references.enumerated()), id: \.offset) { index, path in
                    HStack {
                        Image(nsImage: NSImage(contentsOfFile: path) ?? NSImage())
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .frame(width: 32, height: 32)
                            .clipShape(RoundedRectangle(cornerRadius: 4))
                        Text((path as NSString).lastPathComponent)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer()
                        Button {
                            references.remove(at: index)
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.borderless)
                    }
                    .padding(.vertical, 2)
                }
            }
            .background(
                RoundedRectangle(cornerRadius: 6)
                    .strokeBorder(isDropping ? Color.accentColor
                                             : Color(nsColor: .separatorColor),
                                  style: StrokeStyle(lineWidth: isDropping ? 2 : 1,
                                                     dash: [4])))
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .fill(isDropping ? Color.accentColor.opacity(0.08)
                                     : Color.clear)
            )
            .onDrop(of: [UTType.fileURL], isTargeted: $isDropping) { providers in
                drop(providers)
            }
            Text(L("gen.refs.hint"))
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    private var sizeSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(L("gen.size")).font(.headline)
            Picker("", selection: $presetName) {
                ForEach(SizePreset.presets) { preset in
                    Text(L("gen.preset.\(preset.name)")).tag(preset.name)
                }
                Text(L("gen.preset.custom")).tag("custom")
            }
            .labelsHidden()
            if isCustom {
                HStack {
                    TextField("", value: $customWidth, format: .number)
                        .frame(width: 80)
                    Text("×")
                    TextField("", value: $customHeight, format: .number)
                        .frame(width: 80)
                }
                .textFieldStyle(.roundedBorder)
            }
        }
    }

    private var seedSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(L("gen.seed")).font(.headline)
            Picker("", selection: $seedMode) {
                Text(L("gen.seed.random")).tag(SeedMode.random)
                Text(L("gen.seed.fixed")).tag(SeedMode.fixed)
                Text(L("gen.seed.reuse")).tag(SeedMode.reuse)
            }
            .labelsHidden()
            .pickerStyle(.segmented)
            if seedMode == .fixed {
                TextField("0", text: $seedText)
                    .textFieldStyle(.roundedBorder)
            } else if seedMode == .reuse, state.settings.lastSeed == nil {
                Text(L("gen.seed.reuse.none"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var engineSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(L("gen.engine")).font(.headline)
            Picker("", selection: Binding(
                get: { state.settings.engine },
                set: { value in state.updateSettings { $0.engine = value } })) {
                Text(L("gen.engine.auto")).tag(EngineChoice.auto)
                Text(L("gen.engine.gpu")).tag(EngineChoice.gpu)
                Text(L("gen.engine.ane")).tag(EngineChoice.ane)
                Text(L("gen.engine.split")).tag(EngineChoice.split)
            }
            .labelsHidden()
            if state.settings.engine == .split {
                HStack {
                    Slider(value: Binding(
                        get: { Double(state.settings.splitPercent) },
                        set: { value in
                            state.updateSettings {
                                $0.splitPercent = Int(value.rounded())
                            }
                        }), in: 0...99)
                    Text("\(state.settings.splitPercent)%")
                        .monospacedDigit()
                        .frame(width: 44, alignment: .trailing)
                }
            } else if state.settings.engine == .auto {
                Text(L("gen.engine.auto.hint"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    /* ---- right column: result ---- */

    private var resultPane: some View {
        Group {
            if let result = state.result {
                ResultPane(result: result)
            } else {
                VStack(spacing: 10) {
                    Image(systemName: "sparkles")
                        .font(.system(size: 44))
                        .foregroundStyle(.tertiary)
                    Text(L("gen.placeholder"))
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    /* ---- actions ---- */

    private func loadFromSettings() {
        prompt = state.settings.lastPrompt
        presetName = state.settings.lastPresetName
        customWidth = state.settings.lastCustomWidth
        customHeight = state.settings.lastCustomHeight
        if state.settings.lastSeed != nil {
            seedMode = .reuse
        }
    }

    private func apply(_ item: GalleryItem) {
        prompt = item.prompt
        references = item.references.filter {
            FileManager.default.fileExists(atPath: $0)
        }
        if let preset = SizePreset.presets.first(where: {
            $0.width == item.width && $0.height == item.height
        }) {
            presetName = preset.name
        } else {
            presetName = "custom"
            customWidth = item.width
            customHeight = item.height
        }
        seedMode = .fixed
        seedText = String(item.seed)
        loadError = nil
    }

    private func resolvedSize() -> (Int, Int, Int64)? {
        let w: Int, h: Int
        if isCustom {
            w = customWidth
            h = customHeight
        } else if let preset = SizePreset.presets.first(where: { $0.name == presetName }) {
            w = preset.width
            h = preset.height
        } else {
            return nil
        }
        guard w >= 16, h >= 16, w <= 16384, h <= 16384 else { return nil }
        return (w, h, Int64(w) * Int64(h))
    }

    private func resolvedSeed() -> UInt64? {
        switch seedMode {
        case .random:
            return UInt64.random(in: 0...UInt64.max)
        case .fixed:
            return UInt64(seedText)
        case .reuse:
            return state.settings.lastSeed ?? UInt64.random(in: 0...UInt64.max)
        }
    }

    private func start() {
        guard let (w, h, minArea) = resolvedSize() else {
            loadError = L("gen.size.invalid")
            return
        }
        guard let seed = resolvedSeed() else {
            loadError = L("gen.seed.invalid")
            return
        }
        loadError = nil
        state.settings.lastPresetName = presetName
        state.settings.lastCustomWidth = customWidth
        state.settings.lastCustomHeight = customHeight
        state.startGeneration(prompt: prompt, references: references,
                              width: w, height: h, minArea: minArea, seed: seed)
    }

    private func addReferences() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.image]
        guard panel.runModal() == .OK else { return }
        for url in panel.urls {
            if references.count < 16, !references.contains(url.path) {
                references.append(url.path)
            }
        }
    }

    private func drop(_ providers: [NSItemProvider]) -> Bool {
        var collected: [String] = []
        let group = DispatchGroup()
        for provider in providers {
            group.enter()
            _ = provider.loadObject(ofClass: URL.self) { url, _ in
                defer { group.leave() }
                guard let url,
                      let type = UTType(filenameExtension: url.pathExtension),
                      type.conforms(to: .image) else { return }
                collected.append(url.path)
            }
        }
        group.notify(queue: .main) {
            for path in collected {
                if self.references.count < 16, !self.references.contains(path) {
                    self.references.append(path)
                }
            }
        }
        return true
    }
}

/* ---- run progress sheet: ONE stable panel listing every step ---- */

/* The four user-visible steps of a generation and which engine phase
 * belongs to each. */
private enum RunStep: Int, CaseIterable {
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

struct RunProgressView: View {
    @EnvironmentObject var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(L("gen.running"))
                .font(.headline)
            if let run = state.run {
                let current = RunStep.step(for: run.phase)
                ForEach(RunStep.allCases, id: \.rawValue) { step in
                    stepRow(step, current: current)
                }
                if current == .denoise {
                    /* Sub-detail inside the long denoise step. */
                    Text(denoiseDetail(run.phase, run.completed, run.total))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                ProgressView(value: progress(run.phase, run.completed,
                                             run.total))
                    .frame(width: 340)
                HStack {
                    TimelineView(.periodic(from: run.startedAt, by: 0.5)) { _ in
                        Text(String(format: L("run.elapsed.fmt"), run.elapsed))
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                    }
                    Spacer()
                    Button {
                        state.cancelGeneration()
                    } label: {
                        Label(L("run.cancel"), systemImage: "stop.circle")
                    }
                }
            } else {
                ProgressView()
            }
        }
        .padding(28)
        .frame(width: 420)
    }

    private func stepRow(_ step: RunStep, current: RunStep) -> some View {
        HStack(spacing: 8) {
            Image(systemName: symbol(step, current: current))
                .foregroundStyle(color(step, current: current))
                .frame(width: 16)
            Text(L(step.titleKey))
                .foregroundStyle(step == current ? .primary : .secondary)
            Spacer()
        }
        .font(.callout)
    }

    private func symbol(_ step: RunStep, current: RunStep) -> String {
        if step.rawValue < current.rawValue { return "checkmark.circle.fill" }
        if step == current { return "circle.lefthalf.filled" }
        return "circle"
    }

    private func color(_ step: RunStep, current: RunStep) -> Color {
        if step.rawValue < current.rawValue { return .green }
        if step == current { return .accentColor }
        return Color(nsColor: .tertiaryLabelColor)
    }

    private func denoiseDetail(_ phase: String, _ completed: Int,
                               _ total: Int) -> String {
        switch phase {
        case "denoise block":
            return L("phase.block", "\(min(completed, total))/\(total)")
        case "denoise step":
            /* The engine reports s+1 after the increment, so the last
             * call can read total+1; clamp for display. */
            return L("phase.step", "\(min(completed, total))/\(total)")
        default:
            return ""
        }
    }

    /* Overall bar: steps advance the base, the active step's own
     * completed/total fills its slice. */
    private func progress(_ phase: String, _ completed: Int,
                          _ total: Int) -> Double {
        let steps = Double(RunStep.allCases.count)
        let index = Double(RunStep.step(for: phase).rawValue)
        let slice = total > 0 ? min(1, Double(completed) / Double(total)) : 0
        return min(1, (index + slice) / steps)
    }
}

/* ---- finished result ---- */

private struct ResultPane: View {
    @EnvironmentObject var state: AppState
    let result: RunResult

    var body: some View {
        VStack(spacing: 12) {
            if let image = Gallery.nsImage(pixels: result.output.pixels,
                                           width: result.output.width,
                                           height: result.output.height) {
                Image(nsImage: image)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .padding(12)
            }
            HStack(spacing: 10) {
                Button {
                    savePanel()
                } label: {
                    Label(L("res.save"), systemImage: "square.and.arrow.down")
                }
                Button {
                    if let url = result.pngURL {
                        NSWorkspace.shared.activateFileViewerSelecting([url])
                    }
                } label: {
                    Label(L("res.reveal"), systemImage: "magnifyingglass")
                }
                .disabled(result.pngURL == nil)
                Button {
                    copyToPasteboard()
                } label: {
                    Label(L("res.copy"), systemImage: "doc.on.doc")
                }
                Spacer()
                Text(paramsLine)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Button {
                    state.result = nil
                    state.cancelled = false
                    state.errorMessage = nil
                } label: {
                    Label(L("res.new"), systemImage: "plus")
                }
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 12)
        }
    }

    private var paramsLine: String {
        String(format: L("res.params.fmt"),
               result.item.width, result.item.height,
               result.item.seed,
               String(format: "%.1f", result.output.secondsTotal))
    }

    private func savePanel() {
        guard let data = Gallery.pngData(pixels: result.output.pixels,
                                         width: result.output.width,
                                         height: result.output.height) else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "h3-image-\(result.item.id).png"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        try? data.write(to: url)
    }

    private func copyToPasteboard() {
        guard let image = Gallery.nsImage(pixels: result.output.pixels,
                                          width: result.output.width,
                                          height: result.output.height),
              let tiff = image.tiffRepresentation,
              let bitmap = NSBitmapImageRep(data: tiff),
              let png = bitmap.representation(using: .png, properties: [:])
        else { return }
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setData(png, forType: .png)
    }
}