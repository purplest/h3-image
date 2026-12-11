/* Headless bridge verification: H3Image --selftest [weightsDir].
 *
 * Exercises the exact Swift↔C path the GUI uses (validate -> create ->
 * generate -> free) at 512² with a fixed seed, prints the timing line,
 * and exits 0/1. Skips (exit 0) when no weights are present, so it is
 * CI-safe. Run from inside the built .app so the bundled shader is
 * found:  build/H3Image.app/Contents/MacOS/H3Image --selftest */
import Foundation

enum Selftest {
    static func run() -> Int32 {
        var dir = CommandLine.arguments.dropFirst(2).first
        if dir == nil || dir!.isEmpty {
            dir = ProcessInfo.processInfo.environment["H3I_MODEL_DIR"]
        }
        if dir == nil || dir!.isEmpty {
            let home = NSHomeDirectory()
            dir = "\(home)/models/MiniMax-H3-Image-GGUF"
        }
        guard let weightsDir = dir else { return 1 }

        guard Generator.validateWeights(weightsDir) == nil else {
            print("selftest: skip — no usable weights under \(weightsDir)")
            return 0
        }

        var params = GenParams(prompt: "a red fox sitting in autumn grass",
                               width: 512, height: 512,
                               minArea: 512 * 512, seed: 7,
                               weightsDir: weightsDir)
        params.engineRaw = 0 /* GPU */
        params.weightsModeRaw = 0

        let generator = Generator()
        let semaphore = DispatchSemaphore(value: 0)
        /* Written on the generator queue before signal(), read after
         * wait() — the semaphore edge is the happens-before sync. */
        final class Box: @unchecked Sendable {
            var exitCode: Int32 = 1
        }
        let box = Box()

        generator.generate(
            params,
            onProgress: { event in
                if event.phase == "denoise step" {
                    print("selftest: step \(event.completed)/\(event.total) at \(String(format: "%.1f", event.elapsed))s")
                }
            },
            completion: { outcome in
                switch outcome {
                case .success(let output):
                    /* Cheap content digest: FNV over every 4096th byte. */
                    var hash: UInt64 = 1469598103934665603
                    let base = output.pixels.startIndex
                    var i = 0
                    while i < output.pixels.count {
                        hash ^= UInt64(output.pixels[base + i])
                        hash = hash &* 1099511628211
                        i += 4096
                    }
                    print(String(format: "selftest: ok %dx%d in %.1fs (text %.1f, dit %.1f, vae %.1f) digest=%016llx",
                                 output.width, output.height,
                                 output.secondsTotal, output.secondsText,
                                 output.secondsDit, output.secondsVae,
                                 hash))
                    /* The GUI renders through CGImage/NSBitmapImageRep;
                     * verify that path too (a blank-result bug shipped
                     * once because this check was missing). */
                    guard let png = Gallery.pngData(pixels: output.pixels,
                                                    width: output.width,
                                                    height: output.height),
                          png.count > 100,
                          let ns = Gallery.nsImage(pixels: output.pixels,
                                                   width: output.width,
                                                   height: output.height),
                          ns.isValid,
                          ns.size.width == CGFloat(output.width),
                          ns.size.height == CGFloat(output.height) else {
                        print("selftest: FAIL — pixels do not encode to a valid image")
                        break
                    }
                    print("selftest: image path ok (png \(png.count) bytes, \(output.width)x\(output.height))")
                    box.exitCode = 0
                case .failure(.cancelled):
                    print("selftest: FAIL — cancelled unexpectedly")
                case .failure(.failed(let message)):
                    print("selftest: FAIL — \(message)")
                }
                semaphore.signal()
            })

        _ = semaphore.wait(timeout: .now() + 600)
        generator.close()
        return box.exitCode
    }
}