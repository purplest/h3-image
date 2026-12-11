/* WeightsManager: the in-app download of the GGUF inference set.
 *
 * Mirrors tools/download.sh (stage_gguf) and tools/modelscope_get.py:
 *  - two hubs (HuggingFace default, ModelScope alternate; the DiT source
 *    differs because Hearthscale has no ModelScope mirror),
 *  - resumable downloads (.part + HTTP Range, retried up to 6 times),
 *  - size + SHA-256 verification against the hub's own metadata,
 *  - a 40 GiB-class free-space pre-check.
 *
 * The destination layout is identical to the CLI's, so weights downloaded
 * here and weights fetched with tools/download.sh are interchangeable. */
import Foundation
import CryptoKit

/* ---- manifest (fixed file list per source) ---- */

enum WeightsManifest {
    struct Entry: Hashable {
        let repo: String
        let path: String
    }

    static let ditFile = "minimax_h3_image_pruned-Q4_K_M.gguf"
    static let teFile = "qwen3vl_32b_minimax_h3-Q2_K_M.gguf"
    static let vaeFile = "vae/minimax_h3_image_vae_fp16.safetensors"
    static let smallFiles = ["tokenizer/tokenizer.json",
                             "vae/config.json",
                             "pdd_config.json"]

    static func entries(source: WeightsSource) -> [Entry] {
        switch source {
        case .huggingface:
            var list: [Entry] = []
            for path in smallFiles {
                list.append(Entry(repo: "MiniMaxAI/MiniMax-H3-Image", path: path))
            }
            list.append(Entry(repo: "Hearthscale/MiniMax-H3-Image-GGUF", path: ditFile))
            list.append(Entry(repo: "leejet/MiniMax-H3-GGUF", path: teFile))
            list.append(Entry(repo: "Comfy-Org/MiniMax-H3-Image", path: vaeFile))
            return list
        case .modelscope:
            var list: [Entry] = []
            for path in smallFiles {
                list.append(Entry(repo: "MiniMax/MiniMax-H3-Image", path: path))
            }
            list.append(Entry(repo: "unsloth/MiniMax-H3-Image-GGUF", path: ditFile))
            list.append(Entry(repo: "leejet/MiniMax-H3-GGUF", path: teFile))
            list.append(Entry(repo: "Comfy-Org/MiniMax-H3-Image", path: vaeFile))
            return list
        }
    }
}

/* ---- hub listings (same endpoints as tools/modelscope_get.py) ---- */

struct HubFile {
    let path: String
    let size: Int64
    let sha256: String
}

enum HubError: Error, LocalizedError {
    case http(Int)
    case parse(String)
    case fileMissing(repo: String, path: String)

    var errorDescription: String? {
        switch self {
        case .http(let code):
            return "hub returned HTTP \(code)"
        case .parse(let what):
            return "cannot parse hub response: \(what)"
        case .fileMissing(let repo, let path):
            return "\(path) not found in \(repo)"
        }
    }
}

enum Hub {
    /* HF_ENDPOINT mirrors the CLI's modelscope_get.py: point the
     * HuggingFace route at a mirror (e.g. hf-mirror.com) when the
     * main site is unreachable. */
    static var hfBase: String {
        let env = ProcessInfo.processInfo.environment["HF_ENDPOINT"]
        if let env, !env.isEmpty {
            return env.hasSuffix("/") ? String(env.dropLast()) : env
        }
        return "https://huggingface.co"
    }

    private static func getJSON(_ url: URL) async throws -> (Data, HTTPURLResponse) {
        var request = URLRequest(url: url)
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        request.setValue("h3-image", forHTTPHeaderField: "User-Agent")
        request.timeoutInterval = 30
        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw HubError.parse("no HTTP response")
        }
        guard http.statusCode == 200 else {
            throw HubError.http(http.statusCode)
        }
        return (data, http)
    }

    static func listing(repo: String, source: WeightsSource) async throws -> [HubFile] {
        switch source {
        case .huggingface:
            return try await hfListing(repo: repo)
        case .modelscope:
            return try await msListing(repo: repo)
        }
    }

    static func fileURL(repo: String, path: String, source: WeightsSource) -> URL {
        switch source {
        case .huggingface:
            return URL(string: "\(hfBase)/\(repo)/resolve/main/\(path)")!
        case .modelscope:
            let encoded = path.addingPercentEncoding(withAllowedCharacters:
                CharacterSet(charactersIn: "/")) ?? path
            return URL(string: "https://www.modelscope.cn/api/v1/models/\(repo)/repo?Revision=master&FilePath=\(encoded)")!
        }
    }

    private static func hfListing(repo: String) async throws -> [HubFile] {
        var out: [HubFile] = []
        var cursor = ""
        while true {
            var urlString = "\(hfBase)/api/models/\(repo)/tree/main?recursive=true"
            if !cursor.isEmpty {
                urlString += "&cursor=" + cursor
            }
            let (data, http) = try await getJSON(URL(string: urlString)!)
            guard let entries = try? JSONSerialization.jsonObject(with: data)
                as? [[String: Any]] else {
                throw HubError.parse("HF tree response for \(repo)")
            }
            for entry in entries {
                guard entry["type"] as? String == "file",
                      let path = entry["path"] as? String else { continue }
                let size = (entry["size"] as? NSNumber)?.int64Value ?? 0
                let sha = (entry["lfs"] as? [String: Any])?["oid"] as? String ?? ""
                out.append(HubFile(path: path, size: size, sha256: sha))
            }
            cursor = ""
            if let link = http.value(forHTTPHeaderField: "Link") {
                for part in link.split(separator: ",") {
                    if part.contains("rel=\"next\""),
                       let open = part.firstIndex(of: "<"),
                       let close = part[part.index(after: open)...].firstIndex(of: ">"),
                       let segment = part[part.index(after: open)..<close]
                           .split(separator: "=").last,
                       segment.count > 0 {
                        cursor = String(segment.split(separator: "&").first ?? "")
                    }
                }
            }
            if cursor.isEmpty { break }
        }
        return out
    }

    private static func msListing(repo: String) async throws -> [HubFile] {
        let url = URL(string: "https://www.modelscope.cn/api/v1/models/\(repo)/repo/files?Recursive=true")!
        let (data, _) = try await getJSON(url)
        guard let root = try? JSONSerialization.jsonObject(with: data)
            as? [String: Any],
              (root["Code"] as? NSNumber)?.intValue == 200,
              let files = (root["Data"] as? [String: Any])?["Files"]
                as? [[String: Any]] else {
            throw HubError.parse("ModelScope listing for \(repo)")
        }
        var out: [HubFile] = []
        for file in files {
            guard file["Type"] as? String == "blob",
                  let path = file["Path"] as? String, path != ".gitattributes"
            else { continue }
            let size = (file["Size"] as? NSNumber)?.int64Value ?? 0
            let sha = file["Sha256"] as? String ?? ""
            out.append(HubFile(path: path, size: size, sha256: sha))
        }
        return out
    }
}

/* ---- one resumable file download ---- */

/* Streams a download into <dest>.part with Range resume, verifies size
 * (+ sha256 when the hub reports one), then renames into place. Mirrors
 * modelscope_get.py's fetch_one: up to 6 attempts, the .part always
 * resumes from its current size. */
final class FileDownloader: NSObject, URLSessionDataDelegate {
    enum Outcome {
        case done
        case cancelled          /* user pause/cancel; .part kept for resume */
        case failed(String)
    }

    private let file: HubFile
    private let repo: String
    private let source: WeightsSource
    private let dest: URL
    private let onBytes: @Sendable (Int64) -> Void  /* cumulative for this file */
    private let completion: @Sendable (Outcome) -> Void

    private var session: URLSession?
    private var task: URLSessionDataTask?
    private var handle: FileHandle?
    private var have: Int64 = 0
    private var restarting = false
    private var finished = false

    init(file: HubFile, repo: String, source: WeightsSource, dest: URL,
         onBytes: @escaping @Sendable (Int64) -> Void,
         completion: @escaping @Sendable (Outcome) -> Void) {
        self.file = file
        self.repo = repo
        self.source = source
        self.dest = dest
        self.onBytes = onBytes
        self.completion = completion
    }

    var partURL: URL {
        URL(fileURLWithPath: dest.path + ".part")
    }

    func start() {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: dest.deletingLastPathComponent(),
                                   withIntermediateDirectories: true)
        } catch {
            completion(.failed(error.localizedDescription))
            return
        }
        var existing: Int64 = 0
        if let attrs = try? fm.attributesOfItem(atPath: partURL.path),
           let size = attrs[.size] as? Int64 {
            existing = size
        }
        if existing > file.size {
            try? fm.removeItem(at: partURL)
            existing = 0
        }
        if existing == file.size, file.size > 0 {
            /* complete part: verify and rename without transferring */
            verifyAndRename()
            return
        }
        have = existing
        onBytes(existing)

        var request = URLRequest(url: Hub.fileURL(repo: repo,
                                                  path: file.path,
                                                  source: source))
        request.timeoutInterval = 300          /* per-read inactivity */
        request.cachePolicy = .reloadIgnoringLocalCacheData
        if existing > 0 {
            request.setValue("bytes=\(existing)-", forHTTPHeaderField: "Range")
        }
        let configuration = URLSessionConfiguration.default
        configuration.timeoutIntervalForRequest = 300
        configuration.timeoutIntervalForResource = 86_400
        configuration.httpAdditionalHeaders = ["User-Agent": "h3-image"]
        let session = URLSession(configuration: configuration,
                                 delegate: self, delegateQueue: nil)
        self.session = session
        self.task = session.dataTask(with: request)
        self.task?.resume()
    }

    func cancel() {
        finished = true
        task?.cancel()
        session?.invalidateAndCancel()
        session = nil
        completion(.cancelled)
    }

    /* URLSessionDataDelegate — streaming append into the .part. */

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask,
                    didReceive response: URLResponse,
                    cachePolicy: URLRequest.CachePolicy,
                    storagePolicy: URLCache.StoragePolicy) async throws -> URLSession.ResponseDisposition {
        guard let http = response as? HTTPURLResponse else {
            return .cancel
        }
        /* A Range request answered with 200 means the server ignored it:
         * restart the .part from zero instead of appending garbage. */
        restarting = (http.statusCode == 200 && have > 0)
        if http.statusCode != 200 && http.statusCode != 206 {
            finishWithFailure("HTTP \(http.statusCode) for \(file.path)")
            throw URLError(.cannotConnectToHost)
        }
        if restarting {
            have = 0
            try? FileManager.default.removeItem(at: partURL)
        }
        if !restarting, have == 0 {
            try? FileManager.default.removeItem(at: partURL)
        }
        fmCreateParent()
        handle = try? FileHandle(forWritingTo: partURL)
        if handle == nil {
            fmCreateParent()
            FileManager.default.createFile(atPath: partURL.path, contents: nil)
            handle = try? FileHandle(forWritingTo: partURL)
        }
        _ = try? handle?.seekToEnd()
        return .allow
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask,
                    didReceive data: Data) {
        guard !finished else { return }
        do {
            try handle?.write(contentsOf: data)
            have += Int64(data.count)
            onBytes(have)
        } catch {
            finishWithFailure(error.localizedDescription)
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask,
                    didCompleteWithError error: Error?) {
        guard !finished else { return }
        finished = true
        try? handle?.close()
        handle = nil
        session.invalidateAndCancel()
        self.session = nil
        if let error = error {
            if (error as? URLError)?.code == .cancelled {
                completion(.cancelled)   /* pause: .part stays for resume */
            } else {
                completion(.failed(error.localizedDescription))
            }
            return
        }
        verifyAndRename()
    }

    private func fmCreateParent() {
        try? FileManager.default.createDirectory(
            at: dest.deletingLastPathComponent(),
            withIntermediateDirectories: true)
    }

    private func finishWithFailure(_ message: String) {
        finished = true
        try? handle?.close()
        handle = nil
        session?.invalidateAndCancel()
        session = nil
        completion(.failed(message))
    }

    private func verifyAndRename() {
        let fm = FileManager.default
        DispatchQueue.global(qos: .utility).async { [weak self] in
            guard let self else { return }
            do {
                let attrs = try fm.attributesOfItem(atPath: self.partURL.path)
                let size = (attrs[.size] as? NSNumber)?.int64Value ?? -1
                guard size == self.file.size else {
                    throw HubError.parse("\(self.file.path): size \(size) != \(self.file.size)")
                }
                if !self.file.sha256.isEmpty {
                    let digest = try Self.sha256OfFile(self.partURL)
                    guard digest == self.file.sha256 else {
                        try? fm.removeItem(at: self.partURL)
                        throw HubError.parse("\(self.file.path): sha256 mismatch")
                    }
                }
                try? fm.removeItem(at: self.dest)
                try fm.moveItem(at: self.partURL, to: self.dest)
                self.onBytes(self.file.size)
                self.completion(.done)
            } catch {
                self.completion(.failed(error.localizedDescription))
            }
        }
    }

    static func sha256OfFile(_ url: URL) throws -> String {
        var hasher = SHA256()
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        while true {
            let chunk = try handle.read(upToCount: 1 << 22)
            if chunk == nil || chunk!.isEmpty { break }
            hasher.update(data: chunk!)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

/* ---- orchestration ---- */

@MainActor
final class WeightsDownloadManager: ObservableObject {
    enum Phase: Equatable {
        case idle
        case listing
        case downloading
        case verifying(String)
        case done
        case failed(String)
    }

    struct FileState: Identifiable, Equatable {
        enum State: Equatable {
            case pending
            case downloading(fraction: Double)
            case verifying
            case done
            case failed(String)
        }
        let id: String           /* repo-relative path */
        let name: String
        let size: Int64
        var done: Int64 = 0
        var state: State = .pending
    }

    @Published var phase: Phase = .idle
    @Published var files: [FileState] = []
    @Published var lastError: String?

    private var source: WeightsSource = .huggingface
    private var dest: URL = AppPaths.managedWeights
    private var downloaders: [String: FileDownloader] = [:]
    private var attempts: [String: Int] = [:]
    private var hubFiles: [String: HubFile] = [:]   /* keyed by dest path */
    private var repos: [String: String] = [:]       /* dest path -> repo */
    private var onFinish: ((Bool) -> Void)?
    private let maxAttempts = 6

    var isRunning: Bool {
        phase == .listing || phase == .downloading
            || files.contains { $0.state == .verifying }
    }

    var overallFraction: Double {
        let total = files.reduce(Int64(0)) { $0 + $1.size }
        guard total > 0 else { return 0 }
        let done = files.reduce(Int64(0)) { $0 + min($1.done, $1.size) }
        return Double(done) / Double(total)
    }

    /* Kick off (or resume) the download into dest. Completed files are
     * skipped; .part files resume from their current size. */
    func start(source: WeightsSource, dest: URL,
               onFinish: @escaping (Bool) -> Void) {
        self.source = source
        self.dest = dest
        self.onFinish = onFinish
        lastError = nil
        phase = .listing
        Task { await runListing() }
    }

    func pause() {
        for (_, downloader) in downloaders {
            downloader.cancel()
        }
        downloaders.removeAll()
        if phase == .downloading {
            phase = .idle
        }
    }

    /* Delete .part files and start over. */
    func restart() {
        pause()
        for file in files {
            try? FileManager.default.removeItem(
                at: URL(fileURLWithPath: dest.path).appendingPathComponent(file.id).appendingPathExtension("part"))
        }
        for key in Array(downloaders.keys) {
            downloaders.removeValue(forKey: key)
        }
        start(source: source, dest: dest) { ok in self.onFinish?(ok) }
    }

    private func runListing() async {
        let entries = WeightsManifest.entries(source: source)
        var resolved: [(entry: WeightsManifest.Entry, file: HubFile)] = []
        do {
            /* One listing per repo; entries from the same repo share it. */
            var listings: [String: [HubFile]] = [:]
            for entry in entries {
                if listings[entry.repo] == nil {
                    listings[entry.repo] = try await Hub.listing(
                        repo: entry.repo, source: source)
                }
                guard let file = listings[entry.repo]?.first(where: { $0.path == entry.path }) else {
                    throw HubError.fileMissing(repo: entry.repo, path: entry.path)
                }
                resolved.append((entry, file))
            }
        } catch {
            let message = (error as? LocalizedError)?.errorDescription
                ?? error.localizedDescription
            phase = .failed(message)
            lastError = message
            onFinish?(false)
            return
        }

        /* Skip files already present at the right size (download.sh rule). */
        let fm = FileManager.default
        hubFiles = [:]
        repos = [:]
        files = resolved.map { item in
            let destPath = dest.appendingPathComponent(item.file.path)
            var state = FileState(id: item.file.path,
                                  name: (item.file.path as NSString).lastPathComponent,
                                  size: item.file.size)
            hubFiles[item.file.path] = item.file
            repos[item.file.path] = item.entry.repo
            if let attrs = try? fm.attributesOfItem(atPath: destPath.path),
               let size = (attrs[.size] as? NSNumber)?.int64Value,
               size == item.file.size {
                state.state = .done
                state.done = item.file.size
            }
            return state
        }

        /* Free-space check: manifest total plus a 2 GiB margin. */
        let needed = files.reduce(Int64(0)) { $0 + ($1.state == .done ? 0 : $1.size) }
            + 2 * 1024 * 1024 * 1024
        if let values = try? URL(fileURLWithPath: dest.path)
            .resourceValues(forKeys: [.volumeAvailableCapacityKey]),
           let available = values.volumeAvailableCapacity,
           available < needed {
            let gib = 1024.0 * 1024.0 * 1024.0
            let message = String(
                format: "need %.0f GiB free, have %.0f GiB",
                Double(needed) / gib, Double(available) / gib)
            phase = .failed(message)
            lastError = message
            onFinish?(false)
            return
        }

        if files.allSatisfy({ $0.state == .done }) {
            finish(success: true)
            return
        }
        phase = .downloading
        startPending()
    }

    private func startPending() {
        for index in files.indices where files[index].state == .pending {
            let key = files[index].id
            guard let file = hubFiles[key] else { continue }
            let destPath = dest.appendingPathComponent(key)
            let downloader = FileDownloader(
                file: file, repo: repos[key] ?? "", source: source,
                dest: destPath,
                onBytes: { [weak self] done in
                    Task { @MainActor in self?.updateDone(key, done) }
                },
                completion: { [weak self] outcome in
                    Task { @MainActor in self?.fileFinished(key, outcome) }
                })
            downloaders[key] = downloader
            attempts[key] = 0
            downloader.start()
        }
    }

    private func updateDone(_ key: String, _ done: Int64) {
        guard let index = files.firstIndex(where: { $0.id == key }) else { return }
        files[index].done = min(done, files[index].size)
        if files[index].state != .verifying {
            let fraction = files[index].size > 0
                ? Double(files[index].done) / Double(files[index].size) : 0
            files[index].state = .downloading(fraction: min(fraction, 1))
        }
    }

    private func fileFinished(_ key: String, _ outcome: FileDownloader.Outcome) {
        downloaders[key] = nil
        guard let index = files.firstIndex(where: { $0.id == key }) else { return }
        switch outcome {
        case .done:
            files[index].state = .done
            files[index].done = files[index].size
        case .cancelled:
            files[index].state = .pending
        case .failed(let message):
            let tries = (attempts[key] ?? 0) + 1
            attempts[key] = tries
            if tries < maxAttempts, phase != .idle {
                /* Mirror the script: resume the .part after a pause. */
                files[index].state = .pending
                DispatchQueue.global().asyncAfter(deadline: .now() + 2) {
                    Task { @MainActor in
                        guard self.phase == .downloading else { return }
                        self.retry(key)
                    }
                }
            } else {
                files[index].state = .failed(message)
                phase = .failed(message)
                lastError = message
                onFinish?(false)
            }
        }
        if phase == .downloading,
           files.allSatisfy({ $0.state == .done || $0.state == .verifying }),
           !files.contains(where: { $0.state == .pending }) {
            finish(success: true)
        }
    }

    private func retry(_ key: String) {
        guard let index = files.firstIndex(where: { $0.id == key }),
              let file = hubFiles[key],
              downloaders[key] == nil else { return }
        files[index].state = .pending
        let destPath = dest.appendingPathComponent(key)
        let downloader = FileDownloader(
            file: file, repo: repos[key] ?? "", source: source, dest: destPath,
            onBytes: { [weak self] done in
                Task { @MainActor in self?.updateDone(key, done) }
            },
            completion: { [weak self] outcome in
                Task { @MainActor in self?.fileFinished(key, outcome) }
            })
        downloaders[key] = downloader
        downloader.start()
    }

    private func finish(success: Bool) {
        if success {
            phase = .done
            onFinish?(true)
        }
    }
}

/* Weights-folder helpers shared by onboarding and settings. */
enum WeightsFolders {
    /* Usable weights directory: app-managed (if present) or the user's
     * registered path. Returns the path plus whether it is app-managed. */
    static func locate(settings: AppSettings) -> (path: String, managed: Bool)? {
        if let custom = settings.weightsPath, !custom.isEmpty {
            return Generator.validateWeights(custom) == nil
                ? (custom, false) : nil
        }
        let managed = AppPaths.managedWeights.path
        if FileManager.default.fileExists(atPath: managed),
           Generator.validateWeights(managed) == nil {
            return (managed, true)
        }
        return nil
    }

    static func directorySize(_ path: String) -> Int64 {
        var total: Int64 = 0
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(atPath: path) else { return 0 }
        for case let item as String in enumerator {
            if let attrs = try? fm.attributesOfItem(atPath:
                    URL(fileURLWithPath: path).appendingPathComponent(item).path),
               let size = attrs[.size] as? Int64 {
                total += size
            }
        }
        return total
    }

    /* Remove app-managed weights (only ever deletes the app's own dir). */
    static func removeManaged() {
        try? FileManager.default.removeItem(at: AppPaths.managedWeights)
    }
}