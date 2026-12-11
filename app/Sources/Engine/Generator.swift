/* Generator: the Swift side of the h3i_app facade (src/app/api.h).
 *
 * One serial queue owns the C handle (h3i_app_create/generate/free) —
 * the engine keeps global state (ANE runner statics, the Metal context),
 * so exactly one generation runs at a time, matching the CLI contract.
 * Progress arrives on a C callback thread and is forwarded to the main
 * actor; the same callback carries cancellation (return nonzero). */
import Foundation

struct GenParams: Sendable {
    var prompt: String
    var references: [String] = []
    var width: Int = 1024
    var height: Int = 1024
    var minArea: Int64 = 0          /* 0 -> engine default */
    var seed: UInt64 = 0
    var engineRaw: UInt32 = 0       /* h3i_app_engine raw value */
    var splitPercent: Int = 25
    var weightsModeRaw: Int32 = 0   /* 0 auto, 1 resident, 2 stream */
    var weightsDir: String
    var aneDir: String? = nil       /* nil -> engine default cache dir */
}

struct GenOutput: Sendable {
    var pixels: Data                /* RGB8, [height][width][3] */
    var width: Int
    var height: Int
    var canvasWidth: Int
    var canvasHeight: Int
    var imageTokens: Int
    var secondsTotal: Double
    var secondsText: Double
    var secondsDit: Double
    var secondsVae: Double
    var neuralEngine: Bool
}

struct ProgressEvent: Sendable {
    var phase: String
    var completed: Int
    var total: Int
    var elapsed: Double
}

enum GenError: Error, Sendable {
    case cancelled
    case failed(String)
}

/* Thread-safe cancel flag + progress forwarder handed to C as the
 * progress opaque pointer. */
final class ProgressBox: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private let handler: (String, Int32, Int32) -> Void

    init(handler: @escaping (String, Int32, Int32) -> Void) {
        self.handler = handler
    }

    func requestCancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    /* C callback body: returns nonzero to abort the run. */
    func fire(phase: UnsafePointer<CChar>?, completed: Int32,
              total: Int32) -> Int32 {
        lock.lock()
        let stop = cancelled
        lock.unlock()
        if stop {
            return 1
        }
        if let phase = phase {
            handler(String(cString: phase), completed, total)
        }
        return 0
    }
}

/* File-scope @convention(c) trampoline: cannot capture, so everything
 * rides on the opaque pointer. */
private let progressTrampoline: @convention(c) (UnsafePointer<CChar>?, Int32,
                                                Int32,
                                                UnsafeMutableRawPointer?) -> Int32 = {
    phase, completed, total, opaque in
    guard let opaque else { return 0 }
    let box = Unmanaged<ProgressBox>.fromOpaque(opaque).takeUnretainedValue()
    return box.fire(phase: phase, completed: completed, total: total)
}

final class Generator {
    private let queue = DispatchQueue(label: "dev.h3image.generate",
                                      qos: .userInitiated)
    private let lock = NSLock()
    private var handle: OpaquePointer?
    private var handleKey = ""
    private var activeBox: ProgressBox?

    /* Validate a weights folder without creating a GPU context.
     * Returns nil when usable, else the engine's message. */
    static func validateWeights(_ dir: String) -> String? {
        var err = [CChar](repeating: 0, count: 512)
        let ok = dir.withUnsafeUTF8Pointer { ptr in
            err.withUnsafeMutableBufferPointer { buf in
                h3i_app_validate_weights(ptr, buf.baseAddress, buf.count)
            }
        }
        return ok != 0 ? nil : String(cString: err)
    }

    func cancelActive() {
        lock.lock()
        let box = activeBox
        lock.unlock()
        box?.requestCancel()
    }

    func close() {
        queue.sync {
            self.releaseHandle()
        }
    }

    func generate(_ params: GenParams,
                  onProgress: @escaping @Sendable (ProgressEvent) -> Void,
                  completion: @escaping @Sendable (Result<GenOutput, GenError>) -> Void) {
        let start = Date()
        queue.async {
            let box = ProgressBox { phase, completed, total in
                onProgress(ProgressEvent(phase: phase,
                                         completed: Int(completed),
                                         total: Int(total),
                                         elapsed: Date().timeIntervalSince(start)))
            }
            self.setActiveBox(box)
            defer { self.setActiveBox(nil) }
            do {
                try self.ensureHandle(params)
                let output = try self.runGenerate(params, box: box)
                completion(.success(output))
            } catch let error as GenError {
                completion(.failure(error))
            } catch {
                completion(.failure(.failed(error.localizedDescription)))
            }
        }
    }

    // MARK: - C handle management (queue thread only)

    private func setActiveBox(_ box: ProgressBox?) {
        lock.lock()
        activeBox = box
        lock.unlock()
    }

    private func releaseHandle() {
        if let handle = handle {
            h3i_app_free(handle)
            self.handle = nil
        }
        handleKey = ""
    }

    private func ensureHandle(_ p: GenParams) throws {
        let ane = p.aneDir ?? ""
        let key = "\(p.weightsDir)|\(p.engineRaw)|\(p.splitPercent)|\(p.weightsModeRaw)|\(ane)"
        if key == handleKey, handle != nil {
            return
        }
        releaseHandle()

        /* C struct members keep their snake_case names in Swift; the
         * strdup'd strings outlive the call and are freed after. */
        var config = h3i_app_config()
        let dir = strdup(p.weightsDir)
        let aneStr = ane.isEmpty ? nil : strdup(ane)
        config.model_dir = dir.map { UnsafePointer($0) }
        config.engine = h3i_app_engine(rawValue: p.engineRaw)
        config.split_percent = Int32(clamping: p.splitPercent)
        config.ane_dir = aneStr.map { UnsafePointer($0) }
        config.shader_path = nil /* H3I_SHADERS is set at launch */
        config.weights_mode = p.weightsModeRaw

        var err = [CChar](repeating: 0, count: 512)
        let created = err.withUnsafeMutableBufferPointer { buf in
            h3i_app_create(&config, buf.baseAddress, buf.count)
        }
        if let dir { free(dir) }
        if let aneStr { free(aneStr) }
        guard let handle = created else {
            throw GenError.failed(String(cString: err))
        }
        self.handle = handle
        handleKey = key
    }

    private func runGenerate(_ p: GenParams, box: ProgressBox) throws -> GenOutput {
        guard let handle = handle else {
            throw GenError.failed("generator handle missing")
        }
        var request = h3i_app_request()
        var refArrays: [UnsafeMutablePointer<UnsafePointer<CChar>?>] = []
        let prompt = strdup(p.prompt)
        request.prompt = prompt.map { UnsafePointer($0) }
        var refOwned: [UnsafeMutablePointer<CChar>] = []
        for ref in p.references {
            if let cstr = strdup(ref) {
                refOwned.append(cstr)
            }
        }
        if refOwned.isEmpty {
            request.references = nil
        } else {
            let refArray =
                UnsafeMutablePointer<UnsafePointer<CChar>?>.allocate(
                    capacity: refOwned.count)
            for (i, ptr) in refOwned.enumerated() {
                refArray[i] = UnsafePointer(ptr)
            }
            request.references = UnsafePointer(refArray)
            refArrays.append(refArray)
        }
        request.reference_count = refOwned.count
        request.width = Int32(clamping: p.width)
        request.height = Int32(clamping: p.height)
        request.min_area = p.minArea
        request.seed = p.seed
        request.progress = progressTrampoline
        request.progress_opaque = Unmanaged.passUnretained(box).toOpaque()

        var result = h3i_gen_result()
        var err = [CChar](repeating: 0, count: 512)
        let ok = err.withUnsafeMutableBufferPointer { buf in
            h3i_app_generate(handle, &request, &result, buf.baseAddress,
                             buf.count)
        }

        /* Release the borrowed C strings and the reference array. */
        for ptr in refOwned { free(ptr) }
        for array in refArrays { array.deallocate() }
        if let prompt { free(prompt) }

        guard ok != 0 else {
            let message = String(cString: err)
            if message.lowercased().contains("cancel") {
                throw GenError.cancelled
            }
            throw GenError.failed(message)
        }

        let width = Int(result.width)
        let height = Int(result.height)
        let output = GenOutput(
            pixels: Data(bytes: result.rgb!, count: width * height * 3),
            width: width,
            height: height,
            canvasWidth: Int(result.canvas_w),
            canvasHeight: Int(result.canvas_h),
            imageTokens: Int(result.image_tokens),
            secondsTotal: result.seconds_total,
            secondsText: result.seconds_text,
            secondsDit: result.seconds_dit,
            secondsVae: result.seconds_vae,
            neuralEngine: result.neural_engine != 0)
        h3i_gen_result_free(&result)
        return output
    }
}

/* Small helper: UTF-8 C string pointer for a Swift String. */
private extension String {
    func withUnsafeUTF8Pointer<T>(_ body: (UnsafePointer<CChar>) -> T) -> T {
        var nullTerminated = Array(utf8)
        nullTerminated.append(0)
        return nullTerminated.withUnsafeBufferPointer { $0.baseAddress!.withMemoryRebound(to: CChar.self, capacity: $0.count) { body($0) } }
    }
}