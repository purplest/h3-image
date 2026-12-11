/* Onboarding: license acceptance, then weights (download or pick an
 * existing folder). Shown until a usable weights directory exists. */
import SwiftUI
import AppKit

struct OnboardingView: View {
    @EnvironmentObject var state: AppState

    var body: some View {
        VStack(spacing: 0) {
            if state.settings.licenseAcceptedVersion < 1 {
                LicensePane()
            } else {
                WeightsPane()
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor))
    }
}

/* ---- license ---- */

private struct LicensePane: View {
    @EnvironmentObject var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(L("onb.title"))
                .font(.largeTitle.bold())
            Text(L("onb.subtitle"))
                .foregroundStyle(.secondary)
            GroupBox(label: Text(L("onb.license.title")).font(.headline)) {
                VStack(alignment: .leading, spacing: 10) {
                    Text(L("onb.license.body"))
                        .fixedSize(horizontal: false, vertical: true)
                    HStack {
                        Link(L("onb.license.link.hf"),
                             destination: URL(string: "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image")!)
                        Link(L("onb.license.link.ms"),
                             destination: URL(string: "https://www.modelscope.cn/models/MiniMax/MiniMax-H3-Image")!)
                    }
                    .font(.callout)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }
            .frame(maxHeight: 320)
            HStack {
                Button(L("onb.license.decline")) {
                    NSApp.terminate(nil)
                }
                Spacer()
                Button {
                    state.updateSettings { $0.licenseAcceptedVersion = 1 }
                } label: {
                    Text(L("onb.license.accept"))
                        .frame(minWidth: 120)
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(32)
        .frame(maxWidth: 640)
    }
}

/* ---- weights: download or pick ---- */

private struct WeightsPane: View {
    @EnvironmentObject var state: AppState
    @State private var busyError: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(L("onb.weights.title"))
                .font(.largeTitle.bold())

            if state.weightsBroken {
                Label(L("onb.broken.body"), systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
            }

            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    /* Bound to the persisted setting so the choice is
                     * remembered (it is also the re-download source). */
                    Picker(L("onb.source"), selection: Binding(
                        get: { state.settings.weightsSource },
                        set: { value in
                            state.updateSettings { $0.weightsSource = value }
                        })) {
                        Text(L("onb.source.ms")).tag(WeightsSource.modelscope)
                        Text(L("onb.source.hf")).tag(WeightsSource.huggingface)
                    }
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 360)
                    Text(L("onb.download.hint"))
                        .font(.callout)
                        .foregroundStyle(.secondary)
                    HStack {
                        if state.downloader.isRunning {
                            DownloadProgress()
                        } else {
                            Button {
                                busyError = nil
                                state.beginDownload(
                                    source: state.settings.weightsSource)
                            } label: {
                                Label(L("onb.download"), systemImage: "arrow.down.circle")
                                    .frame(minWidth: 160)
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.large)
                        }
                        Spacer()
                    }
                    if let err = state.downloader.lastError ?? busyError {
                        Text(err)
                            .font(.callout)
                            .foregroundStyle(.red)
                            .fixedSize(horizontal: false, vertical: true)
                        Button(L("dl.retry")) {
                            busyError = nil
                            state.downloader.restart()
                        }
                    }
                }
                .padding(8)
            }

            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Text(L("onb.pick.hint"))
                        .font(.callout)
                        .foregroundStyle(.secondary)
                    Button {
                        pickFolder()
                    } label: {
                        Label(L("onb.pick"), systemImage: "folder")
                            .frame(minWidth: 160)
                    }
                    .controlSize(.large)
                }
                .padding(8)
            }

            Spacer()
            Text(L("onb.weights.note"))
                .font(.footnote)
                .foregroundStyle(.tertiary)
        }
        .padding(32)
        .frame(maxWidth: 640)
    }

    private func pickFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = L("onb.pick.prompt")
        panel.message = L("onb.pick.message")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if let problem = Generator.validateWeights(url.path) {
            busyError = problem
            return
        }
        busyError = nil
        state.updateSettings { $0.weightsPath = url.path }
    }
}

/* Per-file download progress with pause/resume. */
private struct DownloadProgress: View {
    @EnvironmentObject var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                ProgressView(value: state.downloader.overallFraction)
                    .frame(width: 260)
                Text("\(Int(state.downloader.overallFraction * 100))%")
                    .monospacedDigit()
                    .frame(width: 44, alignment: .trailing)
                Spacer()
                Button(state.downloader.phase == .idle
                       ? L("dl.resume") : L("dl.pause")) {
                    if state.downloader.phase == .idle {
                        state.beginDownload(source: state.settings.weightsSource)
                    } else {
                        state.downloader.pause()
                    }
                }
            }
            ForEach(state.downloader.files) { file in
                HStack(spacing: 8) {
                    Image(systemName: fileIcon(file))
                        .foregroundStyle(fileColor(file))
                        .frame(width: 16)
                    Text(file.name)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer()
                    Text(GiB(file.size))
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                    if case .failed(let message) = file.state {
                        Text(message)
                            .font(.caption)
                            .foregroundStyle(.red)
                            .lineLimit(1)
                    }
                }
                .font(.callout)
            }
        }
    }

    private func fileIcon(_ file: WeightsDownloadManager.FileState) -> String {
        switch file.state {
        case .done: return "checkmark.circle.fill"
        case .failed: return "xmark.circle.fill"
        case .verifying: return "checkmark.seal"
        case .downloading: return "arrow.down.circle"
        case .pending: return "circle"
        }
    }

    private func fileColor(_ file: WeightsDownloadManager.FileState) -> Color {
        switch file.state {
        case .done: return .green
        case .failed: return .red
        case .verifying: return .blue
        default: return .secondary
        }
    }

    private func GiB(_ bytes: Int64) -> String {
        String(format: "%.1f GiB", Double(bytes) / (1024.0 * 1024.0 * 1024.0))
    }
}