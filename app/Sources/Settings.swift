/* Persisted app settings: one JSON file we own (PLAN-macos-app.md).
 * Everything here persists across launches; anything shown on the
 * generate form is NOT duplicated here, only its default. */
import Foundation

enum EngineChoice: String, Codable, CaseIterable, Identifiable {
    case auto      /* --neural-split auto equivalent (default) */
    case split     /* fixed split percent */
    case ane       /* all rows on the ANE */
    case gpu

    var id: String { rawValue }

    /* h3i_app_engine raw values (src/app/api.h). */
    var engineRaw: UInt32 {
        switch self {
        case .gpu: return 0
        case .ane: return 1
        case .split: return 2
        case .auto: return 3
        }
    }
}

enum WeightsSource: String, Codable, CaseIterable, Identifiable {
    case huggingface
    case modelscope

    var id: String { rawValue }
}

enum WeightsMode: String, Codable, CaseIterable, Identifiable {
    case auto
    case resident
    case stream

    var id: String { rawValue }

    var configRaw: Int32 {
        switch self {
        case .auto: return 0
        case .resident: return 1
        case .stream: return 2
        }
    }
}

struct SizePreset: Codable, Equatable, Identifiable, Hashable {
    var name: String        /* localization key suffix, e.g. "square1024" */
    var width: Int
    var height: Int

    var id: String { name }

    static let presets: [SizePreset] = [
        SizePreset(name: "square512", width: 512, height: 512),
        SizePreset(name: "square1024", width: 1024, height: 1024),
        SizePreset(name: "square2048", width: 2048, height: 2048),
        SizePreset(name: "landscape", width: 1536, height: 1024),
        SizePreset(name: "portrait", width: 1024, height: 1536),
    ]

    /* The canvas never goes below this area, so passing the requested
     * area keeps the canvas exactly as asked (rounded to /32). */
    var minArea: Int64 { Int64(width) * Int64(height) }

    static func == (lhs: SizePreset, rhs: SizePreset) -> Bool {
        lhs.name == rhs.name && lhs.width == rhs.width && lhs.height == rhs.height
    }

    func hash(into hasher: inout Hasher) {
        hasher.combine(name)
        hasher.combine(width)
        hasher.combine(height)
    }
}

struct AppSettings: Codable {
    /* General */
    var language: String = "system"        /* system | en | zh-Hans */
    var loginItem: Bool = false

    /* Performance / engine */
    var engine: EngineChoice = .auto
    var splitPercent: Int = 25
    var weightsMode: WeightsMode = .auto

    /* Weights. ModelScope is the default: HuggingFace is unreachable
     * from the app's primary network (verified 2026-12-11), and the
     * CLI's modelscope_get.py defaults the same way. */
    var weightsSource: WeightsSource = .modelscope
    var weightsPath: String? = nil         /* nil -> app-managed dir */
    var licenseAcceptedVersion: Int = 0

    /* Storage */
    var outputDirectory: String? = nil     /* nil -> app-managed gallery */

    /* Last-used generate form state */
    var lastPrompt: String = ""
    var lastSeed: UInt64? = nil
    var lastPresetName: String = "square1024"
    var lastCustomWidth: Int = 1024
    var lastCustomHeight: Int = 1024

    static let schemaVersion = 1
}

/* Atomic read/write of ~/Library/Application Support/H3Image/settings.json. */
final class SettingsStore {
    static let shared = SettingsStore()

    var url: URL {
        AppPaths.support.appendingPathComponent("settings.json")
    }

    func load() -> AppSettings {
        guard let data = try? Data(contentsOf: url),
              let settings = try? JSONDecoder().decode(AppSettings.self, from: data)
        else {
            return AppSettings()
        }
        return settings
    }

    func save(_ settings: AppSettings) {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: AppPaths.support,
                                   withIntermediateDirectories: true)
            let data = try JSONEncoder.prettyPrinted.encode(settings)
            try data.write(to: url, options: .atomic)
        } catch {
            NSLog("H3Image: cannot save settings: %{public}@",
                  error.localizedDescription)
        }
    }
}

extension JSONEncoder {
    static var prettyPrinted: JSONEncoder {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys]
        return e
    }
}

/* All app-owned storage lives under ~/Library/Application Support/H3Image.
 * The weights layout inside Models/ matches tools/download.sh, so app and
 * CLI weights are interchangeable. */
enum AppPaths {
    static var support: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory,
                                            in: .userDomainMask).first!
        return base.appendingPathComponent("H3Image", isDirectory: true)
    }

    static var models: URL {
        support.appendingPathComponent("Models", isDirectory: true)
    }

    /* The app-managed GGUF weights directory (download.sh layout). */
    static var managedWeights: URL {
        models.appendingPathComponent("MiniMax-H3-Image-GGUF", isDirectory: true)
    }

    static var gallery: URL {
        support.appendingPathComponent("Gallery", isDirectory: true)
    }

    static var logs: URL {
        support.appendingPathComponent("Logs", isDirectory: true)
    }
}