/* Localization: en + zh-Hans .strings tables loaded from the bundle,
 * with an in-app language override (settings). Falls back to the key
 * itself so a missing translation is visible, never a crash. */
import Foundation

enum Localize {
    /* "system" follows the user's preferred languages; otherwise the
     * fixed choice. Set from settings at launch and on change. */
    nonisolated(unsafe) static var language: String = "system"

    private static var cache: [String: [String: String]] = [:]

    static func reset() {
        cache.removeAll()
    }

    private static func table(for language: String) -> [String: String] {
        if let hit = cache[language] {
            return hit
        }
        let table = loadTable(language)
        cache[language] = table
        return table
    }

    private static func candidates() -> [String] {
        switch language {
        case "en": return ["en"]
        case "zh-Hans": return ["zh-Hans", "en"]
        case "system":
            var list = Bundle.main.preferredLocalizations
            if list.isEmpty { list = ["en"] }
            return list
        default: return [language, "en"]
        }
    }

    private static func loadTable(_ language: String) -> [String: String] {
        for candidate in candidates() {
            guard let resource = Bundle.main.resourcePath else { continue }
            let path = "\(resource)/\(candidate).lproj/Localizable.strings"
            if let dict = NSDictionary(contentsOf: URL(fileURLWithPath: path))
                as? [String: String], !dict.isEmpty {
                return dict
            }
        }
        return [:]
    }

    static func t(_ key: String) -> String {
        table(for: language)[key] ?? key
    }

    /* Convenience with one argument (%@ substitution). */
    static func t(_ key: String, _ arg: String) -> String {
        t(key).replacingOccurrences(of: "%@", with: arg)
    }
}

/* Shorthand used throughout the views. */
func L(_ key: String) -> String { Localize.t(key) }
func L(_ key: String, _ arg: String) -> String { Localize.t(key, arg) }