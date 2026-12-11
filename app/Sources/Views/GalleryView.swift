/* GalleryView: grid of past runs with a detail inspector — parameters,
 * re-run (loads the form), re-run as-is, reveal, save, delete. */
import SwiftUI
import AppKit
import UniformTypeIdentifiers

struct GalleryView: View {
    @EnvironmentObject var state: AppState
    @State private var selection: GalleryItem.ID?

    private var selected: GalleryItem? {
        selection.flatMap { id in state.gallery.items.first { $0.id == id } }
    }

    var body: some View {
        HStack(spacing: 0) {
            grid
            if let item = selected {
                Divider()
                detail(item)
                    .frame(width: 340)
            }
        }
        .navigationTitle(L("gal.title"))
    }

    private var grid: some View {
        ScrollView {
            if state.gallery.items.isEmpty {
                VStack(spacing: 10) {
                    Image(systemName: "photo.on.rectangle.angled")
                        .font(.system(size: 44))
                        .foregroundStyle(.tertiary)
                    Text(L("gal.empty"))
                        .foregroundStyle(.secondary)
                    Text(L("gal.empty.hint"))
                        .font(.caption)
                        .foregroundStyle(.tertiary)
                }
                .frame(maxWidth: .infinity)
                .padding(.top, 120)
            } else {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 170),
                                             spacing: 12)], spacing: 12) {
                    ForEach(state.gallery.items) { item in
                        GalleryCell(item: item,
                                    selected: item.id == selection)
                            .onTapGesture {
                                selection = (selection == item.id) ? nil : item.id
                            }
                            .contextMenu {
                                Button(L("gal.reveal")) { state.gallery.reveal(item) }
                                Button(L("gal.save")) { savePanel(item) }
                                Button(L("gal.delete"), role: .destructive) {
                                    state.gallery.delete(item)
                                    if selection == item.id { selection = nil }
                                }
                            }
                    }
                }
                .padding(16)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .toolbar {
            ToolbarItem {
                Button {
                    state.gallery.reload()
                } label: {
                    Label(L("gal.reload"), systemImage: "arrow.clockwise")
                }
            }
        }
    }

    private func detail(_ item: GalleryItem) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Text(L("gal.params")).font(.headline)
                GroupBox {
                    VStack(alignment: .leading, spacing: 6) {
                        row(L("gal.prompt"), item.prompt)
                        row(L("gal.seed"), String(item.seed))
                        row(L("gal.size"), "\(item.width)×\(item.height)")
                        row(L("gal.canvas"), "\(item.canvasWidth)×\(item.canvasHeight)")
                        row(L("gal.engine"), engineName(item))
                        row(L("gal.time"), String(format: "%.1f s", item.secondsTotal))
                        row(L("gal.date"), item.createdAt.formatted(date: .abbreviated, time: .shortened))
                        if !item.references.isEmpty {
                            row(L("gal.refs"), "\(item.references.count)")
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(6)
                }
                VStack(spacing: 8) {
                    Button {
                        state.applyRerun(item)
                    } label: {
                        Label(L("gal.rerun"), systemImage: "slider.horizontal.3")
                            .frame(maxWidth: .infinity)
                    }
                    .controlSize(.large)
                    Button {
                        rerunAsIs(item)
                    } label: {
                        Label(L("gal.rerun.asis"), systemImage: "arrow.clockwise")
                            .frame(maxWidth: .infinity)
                    }
                    .disabled(state.run != nil)
                    HStack {
                        Button {
                            state.gallery.reveal(item)
                        } label: {
                            Label(L("gal.reveal"), systemImage: "magnifyingglass")
                        }
                        Spacer()
                        Button {
                            savePanel(item)
                        } label: {
                            Label(L("gal.save"), systemImage: "square.and.arrow.down")
                        }
                        Spacer()
                        Button(role: .destructive) {
                            state.gallery.delete(item)
                            selection = nil
                        } label: {
                            Label(L("gal.delete"), systemImage: "trash")
                        }
                    }
                }
            }
            .padding(16)
        }
    }

    private func row(_ key: String, _ value: String) -> some View {
        HStack(alignment: .top) {
            Text(key)
                .foregroundStyle(.secondary)
                .frame(width: 90, alignment: .leading)
            Text(value)
                .textSelection(.enabled)
            Spacer(minLength: 0)
        }
        .font(.callout)
    }

    private func engineName(_ item: GalleryItem) -> String {
        switch item.engine {
        case "auto": return L("gen.engine.auto")
        case "gpu": return L("gen.engine.gpu")
        case "ane": return L("gen.engine.ane")
        case "split":
            if let percent = item.splitPercent {
                return L("gen.engine.split") + " \(percent)%"
            }
            return L("gen.engine.split")
        default: return item.engine
        }
    }

    private func rerunAsIs(_ item: GalleryItem) {
        guard state.canGenerate else { return }
        state.startGeneration(prompt: item.prompt,
                              references: item.references.filter {
                                  FileManager.default.fileExists(atPath: $0)
                              },
                              width: item.width, height: item.height,
                              minArea: Int64(item.width) * Int64(item.height),
                              seed: item.seed)
    }

    private func savePanel(_ item: GalleryItem) {
        let url = state.gallery.imageURL(item)
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = url.lastPathComponent
        guard panel.runModal() == .OK, let target = panel.url else { return }
        try? FileManager.default.copyItem(at: url, to: target)
    }
}

private struct GalleryCell: View {
    let item: GalleryItem
    let selected: Bool

    var body: some View {
        VStack(spacing: 4) {
            if let image = NSImage(contentsOf: state_imageURL) {
                Image(nsImage: image)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(height: 160)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
            } else {
                RoundedRectangle(cornerRadius: 6)
                    .fill(Color(nsColor: .quaternaryLabelColor))
                    .frame(height: 160)
                    .overlay {
                        Image(systemName: "photo")
                            .foregroundStyle(.secondary)
                    }
            }
            Text(promptPreview)
                .font(.caption)
                .lineLimit(1)
                .foregroundStyle(.secondary)
        }
        .padding(4)
        .background(
            RoundedRectangle(cornerRadius: 8)
                .fill(selected ? Color.accentColor.opacity(0.15) : Color.clear))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(selected ? Color.accentColor : .clear, lineWidth: 2))
    }

    @EnvironmentObject private var state: AppState

    private var state_imageURL: URL { state.gallery.imageURL(item) }

    private var promptPreview: String {
        item.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}