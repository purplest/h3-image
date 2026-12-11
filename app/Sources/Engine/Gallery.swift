/* Gallery: every result lands in ~/Library/Application Support/H3Image/
 * Gallery as <id>.png plus a <id>.json sidecar with the exact parameters
 * (prompt, seed, size, engine, timing, weight set). The index is rebuilt
 * by scanning the directory, so there is no separate database to corrupt. */
import Foundation
import AppKit

struct GalleryItem: Codable, Identifiable, Hashable {
    let id: String
    let prompt: String
    let references: [String]
    let width: Int
    let height: Int
    let canvasWidth: Int
    let canvasHeight: Int
    let seed: UInt64
    let engine: String          /* EngineChoice raw value */
    let splitPercent: Int?
    let weightsMode: String
    let weightsDir: String
    let neuralEngine: Bool
    let secondsTotal: Double
    let secondsText: Double
    let secondsDit: Double
    let secondsVae: Double
    let imageTokens: Int
    let createdAt: Date

    static func == (lhs: GalleryItem, rhs: GalleryItem) -> Bool { lhs.id == rhs.id }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }

    var imageFileName: String { "\(id).png" }
}

@MainActor
final class Gallery: ObservableObject {
    @Published private(set) var items: [GalleryItem] = []

    private var directory: URL {
        let configured = UserDefaults.standard.string(forKey: "galleryDirectory")
        let base = configured.map { URL(fileURLWithPath: $0, isDirectory: true) }
            ?? AppPaths.gallery
        return base
    }

    init() {
        reload()
    }

    func reload() {
        let fm = FileManager.default
        guard let urls = try? fm.contentsOfDirectory(at: directory,
                                                     includingPropertiesForKeys: nil)
        else {
            items = []
            return
        }
        var loaded: [GalleryItem] = []
        for url in urls where url.pathExtension == "json" {
            guard let data = try? Data(contentsOf: url),
                  let item = try? JSONDecoder().decode(GalleryItem.self, from: data)
            else { continue }
            loaded.append(item)
        }
        items = loaded.sorted { $0.createdAt > $1.createdAt }
    }

    func imageURL(_ item: GalleryItem) -> URL {
        directory.appendingPathComponent(item.imageFileName)
    }

    /* Persist one finished run. Returns the sidecar URL, or nil on I/O
     * failure (the image is still shown; the gallery entry is best
     * effort). */
    @discardableResult
    func save(png data: Data, item: GalleryItem) -> URL? {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            try data.write(to: imageURL(item))
            let json = try JSONEncoder.prettyPrinted.encode(item)
            try json.write(to: directory.appendingPathComponent("\(item.id).json"))
            items.insert(item, at: 0)
            return imageURL(item)
        } catch {
            NSLog("H3Image: gallery save failed: %{public}@",
                  error.localizedDescription)
            return nil
        }
    }

    func delete(_ item: GalleryItem) {
        try? FileManager.default.removeItem(at: imageURL(item))
        try? FileManager.default.removeItem(
            at: directory.appendingPathComponent("\(item.id).json"))
        items.removeAll { $0.id == item.id }
    }

    func reveal(_ item: GalleryItem) {
        NSWorkspace.shared.activateFileViewerSelecting([imageURL(item)])
    }

    func totalBytes() -> Int64 {
        WeightsFolders.directorySize(directory.path)
    }

    /* Fresh id: local timestamp + random suffix (collision-safe enough
     * for a single-user gallery). */
    static func newID() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let stamp = formatter.string(from: Date())
        return "\(stamp)-\(UUID().uuidString.prefix(8).lowercased())"
    }

    /* RGB pixels + dimensions -> PNG data (requested size). Pure
     * functions, so they stay callable off the main actor (selftest). */
    nonisolated static func pngData(pixels: Data, width: Int,
                                    height: Int) -> Data? {
        guard let cg = makeCGImage(pixels: pixels, width: width,
                                   height: height) else { return nil }
        let rep = NSBitmapImageRep(cgImage: cg)
        return rep.representation(using: .png, properties: [:])
    }

    nonisolated static func nsImage(pixels: Data, width: Int,
                                    height: Int) -> NSImage? {
        guard let cg = makeCGImage(pixels: pixels, width: width,
                                   height: height) else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: width, height: height))
    }

    private nonisolated static func makeCGImage(pixels: Data, width: Int,
                                                height: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: pixels as CFData),
              pixels.count == width * height * 3 else { return nil }
        /* 24bpp packed RGB: the alpha info must be `none` (0). The
         * SkipLast and SkipFirst variants describe 32bpp layouts and
         * make CGImageCreate return nil for a 24bpp buffer (verified —
         * that is why the first app build showed blank results). */
        return CGImage(width: width, height: height, bitsPerComponent: 8,
                       bitsPerPixel: 24, bytesPerRow: width * 3,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue:
                           CGImageAlphaInfo.none.rawValue),
                       provider: provider,
                       decode: nil, shouldInterpolate: false,
                       intent: .defaultIntent)
    }
}