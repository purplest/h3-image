/* SettingsView: five panes (General / Weights / Storage / Performance /
 * Diagnostics). Rule: anything on the generate form is NOT here, only
 * its default. */
import SwiftUI
import AppKit
import UniformTypeIdentifiers

struct SettingsView: View {
    @EnvironmentObject var state: AppState
    @State private var pane = 0

    private let panes = ["set.general", "set.weights", "set.storage",
                         "set.performance", "set.diagnostics"]

    var body: some View {
        VStack(spacing: 0) {
            Picker("", selection: $pane) {
                ForEach(panes.indices, id: \.self) { index in
                    Text(L(panes[index])).tag(index)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .padding()

            Divider()

            Group {
                switch pane {
                case 0: GeneralPane()
                case 1: WeightsPane()
                case 2: StoragePane()
                case 3: PerformancePane()
                default: DiagnosticsPane()
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity,
                   alignment: .topLeading)
        }
        .navigationTitle(L("tabs.settings"))
    }
}

/* ---- General ---- */

private struct GeneralPane: View {
    @EnvironmentObject var state: AppState

    var body: some View {
        Form {
            Picker(L("set.language"), selection: Binding(
                get: { state.settings.language },
                set: { value in state.updateSettings { $0.language = value } })) {
                Text(L("set.language.system")).tag("system")
                Text("English").tag("en")
                Text("简体中文").tag("zh-Hans")
            }
            Toggle(L("set.login"), isOn: Binding(
                get: { state.settings.loginItem },
                set: { value in state.updateSettings { $0.loginItem = value } }))
            Section(L("set.about")) {
                LabeledContent("H3 Image",
                               value: Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?")
                Text(L("set.about.body"))
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .padding()
    }
}

/* ---- Weights ---- */

private struct WeightsPane: View {
    @EnvironmentObject var state: AppState
    @State private var confirmRemove = false

    var body: some View {
        Form {
            Section(L("set.weights.active")) {
                if let path = state.weightsPath {
                    LabeledContent(L("set.weights.path"), value: path)
                        .textSelection(.enabled)
                    LabeledContent(L("set.weights.size"),
                                   value: sizeString(path))
                    if state.weightsManaged {
                        Label(L("set.weights.managed"), systemImage: "checkmark.seal")
                            .foregroundStyle(.secondary)
                    }
                    HStack {
                        Button {
                            NSWorkspace.shared.activateFileViewerSelecting(
                                [URL(fileURLWithPath: path)])
                        } label: {
                            Label(L("set.weights.reveal"), systemImage: "magnifyingglass")
                        }
                        Button {
                            switchFolder()
                        } label: {
                            Label(L("set.weights.switch"), systemImage: "folder.badge.gearshape")
                        }
                        if state.weightsManaged {
                            Button(role: .destructive) {
                                confirmRemove = true
                            } label: {
                                Label(L("set.weights.remove"), systemImage: "trash")
                            }
                        }
                    }
                } else {
                    Text(L("set.weights.none"))
                        .foregroundStyle(.secondary)
                }
            }
            Section(L("set.weights.source")) {
                Picker("", selection: Binding(
                    get: { state.settings.weightsSource },
                    set: { value in state.updateSettings { $0.weightsSource = value } })) {
                    Text(L("onb.source.hf")).tag(WeightsSource.huggingface)
                    Text(L("onb.source.ms")).tag(WeightsSource.modelscope)
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .frame(maxWidth: 320)
                Text(L("set.weights.source.hint"))
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            Section(L("set.license")) {
                Button(L("set.license.view")) { showLicense() }
                if state.settings.licenseAcceptedVersion > 0 {
                    Text(L("set.license.accepted",
                             String(state.settings.licenseAcceptedVersion)))
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
        .padding()
        .confirmationDialog(L("set.weights.remove.confirm"),
                            isPresented: $confirmRemove) {
            Button(L("set.weights.remove"), role: .destructive) {
                WeightsFolders.removeManaged()
                state.updateSettings { $0.weightsPath = nil }
                state.refreshWeights()
            }
        }
    }

    private func sizeString(_ path: String) -> String {
        let bytes = WeightsFolders.directorySize(path)
        return String(format: "%.1f GiB", Double(bytes) / (1024.0 * 1024.0 * 1024.0))
    }

    private func switchFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = L("onb.pick.prompt")
        panel.message = L("onb.pick.message")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if Generator.validateWeights(url.path) == nil {
            state.updateSettings { $0.weightsPath = url.path }
        }
    }

    private func showLicense() {
        let alert = NSAlert()
        alert.messageText = L("onb.license.title")
        alert.informativeText = L("onb.license.body")
        alert.runModal()
    }
}

/* ---- Storage ---- */

private struct StoragePane: View {
    @EnvironmentObject var state: AppState

    var body: some View {
        Form {
            Section(L("set.gallery")) {
                LabeledContent(L("set.gallery.location"),
                               value: AppPaths.gallery.path)
                    .textSelection(.enabled)
                LabeledContent(L("set.gallery.size"),
                               value: String(format: "%.2f GiB",
                                             Double(state.gallery.totalBytes())
                                             / (1024.0 * 1024.0 * 1024.0)))
                Button {
                    NSWorkspace.shared.open(AppPaths.gallery)
                } label: {
                    Label(L("set.gallery.reveal"), systemImage: "magnifyingglass")
                }
            }
            Section(L("set.output")) {
                Text(L("set.output.hint"))
                    .font(.callout)
                    .foregroundStyle(.secondary)
                Text(AppPaths.gallery.path)
                    .font(.callout)
                    .textSelection(.enabled)
            }
        }
        .formStyle(.grouped)
        .padding()
    }
}

/* ---- Performance ---- */

private struct PerformancePane: View {
    @EnvironmentObject var state: AppState

    var body: some View {
        Form {
            Section(L("set.engine")) {
                Picker(L("set.engine.default"), selection: Binding(
                    get: { state.settings.engine },
                    set: { value in state.updateSettings { $0.engine = value } })) {
                    Text(L("gen.engine.auto")).tag(EngineChoice.auto)
                    Text(L("gen.engine.gpu")).tag(EngineChoice.gpu)
                    Text(L("gen.engine.ane")).tag(EngineChoice.ane)
                    Text(L("gen.engine.split")).tag(EngineChoice.split)
                }
                if state.settings.engine == .split {
                    Stepper(L("set.split", "\(state.settings.splitPercent)%"),
                            value: Binding(
                                get: { state.settings.splitPercent },
                                set: { value in
                                    state.updateSettings { $0.splitPercent = value }
                                }),
                            in: 0...99)
                }
                Text(L("set.engine.hint"))
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            Section(L("set.weights.mode")) {
                Picker("", selection: Binding(
                    get: { state.settings.weightsMode },
                    set: { value in state.updateSettings { $0.weightsMode = value } })) {
                    Text(L("set.weights.mode.auto")).tag(WeightsMode.auto)
                    Text(L("set.weights.mode.resident")).tag(WeightsMode.resident)
                    Text(L("set.weights.mode.stream")).tag(WeightsMode.stream)
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .frame(maxWidth: 360)
                Text(L("set.weights.mode.hint"))
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            Section {
                Button(L("set.reset.tuning")) {
                    state.resetTuning()
                }
            }
        }
        .formStyle(.grouped)
        .padding()
    }
}

/* ---- Diagnostics ---- */

private struct DiagnosticsPane: View {
    @EnvironmentObject var state: AppState
    @State private var copied = false

    var body: some View {
        Form {
            Section(L("set.diagnostics")) {
                Text(state.diagnostics())
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                HStack {
                    Button {
                        let pasteboard = NSPasteboard.general
                        pasteboard.clearContents()
                        pasteboard.setString(state.diagnostics(),
                                             forType: .string)
                        copied = true
                    } label: {
                        Label(copied ? L("set.diag.copied") : L("set.diag.copy"),
                              systemImage: copied ? "checkmark" : "doc.on.doc")
                    }
                    Button {
                        NSWorkspace.shared.open(AppPaths.support)
                    } label: {
                        Label(L("set.diag.folder"), systemImage: "magnifyingglass")
                    }
                }
            }
            Section {
                Button(role: .destructive) {
                    state.resetAllSettings()
                } label: {
                    Label(L("set.reset.all"), systemImage: "arrow.counterclockwise")
                }
                Text(L("set.reset.all.hint"))
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .padding()
    }
}