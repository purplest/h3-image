#!/bin/bash
# Build build/H3Image.app (PLAN-macos-app.md phase 2).
#
# Script-driven bundle instead of an .xcodeproj: reproducible with the
# command line tools alone, no xcodegen/homebrew dependency, and CI can
# run it as-is. The C side comes from `make app-lib` (staged static lib +
# headers + shaders); Swift imports it through the bridging header.
#
#   ./app/build.sh            → build/H3Image.app (arm64, ad-hoc signed)
#   build/H3Image.app/Contents/MacOS/H3Image --selftest   headless bridge check
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
APP="$ROOT/build/H3Image.app"

make app-lib >/dev/null

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp app/Info.plist "$APP/Contents/Info.plist"
cp build/app/h3i_shaders.metal "$APP/Contents/Resources/"
cp -R app/Resources/en.lproj "$APP/Contents/Resources/"
cp -R app/Resources/zh-Hans.lproj "$APP/Contents/Resources/"

SDK="$(xcrun --show-sdk-path)"
# shellcheck disable=SC2046  # deliberate word splitting of the source list
xcrun swiftc \
    -sdk "$SDK" \
    -target arm64-apple-macos15.0 \
    -O -swift-version 5 \
    -import-objc-header "$ROOT/app/Resources/Bridging.h" \
    -Xcc -I"$ROOT/build/app/include" \
    $(find "$ROOT/app/Sources" -name '*.swift' | sort) \
    "$ROOT/build/app/libh3image.a" \
    -framework Foundation -framework SwiftUI -framework AppKit \
    -framework Metal -framework MetalPerformanceShaders \
    -framework MetalPerformanceShadersGraph -framework Accelerate \
    -framework ImageIO -framework CoreGraphics -framework UniformTypeIdentifiers \
    -framework CoreML -framework CryptoKit -framework ServiceManagement \
    -licucore -lm \
    -o "$APP/Contents/MacOS/H3Image"

# Ad-hoc signature so the app runs locally; Developer ID + notarization
# lands with the distribution phase (PLAN-macos-app.md phase 5).
codesign --force --sign - "$APP" 2>/dev/null || true
echo "built $APP"