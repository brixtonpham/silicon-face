#!/usr/bin/env bash
# Packages silicon-face into a self-contained native macOS desktop app bundle:
#   dist/Silicon-Face.app  (~32 MB, zero Electron, zero Python runtime)
# Optional: pass `--dmg` to also produce dist/Silicon-Face-arm64.dmg.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/dist/Silicon-Face.app"
MAKE_DMG=0
[[ "${1:-}" == "--dmg" ]] && MAKE_DMG=1

echo "==> Building release ARM64 binary..."
cd "$ROOT"
cargo build --release
mkdir -p "$ROOT/bin"
cp -f "$ROOT/target/release/silicon-face" "$ROOT/bin/silicon-face"
chmod +x "$ROOT/bin/silicon-face"

if [[ ! -f "$ROOT/ui/dist/index.html" ]]; then
  echo "==> Building Astryx Studio UI..."
  cd "$ROOT/ui"
  bun run build
  cd "$ROOT"
fi

ORT_DYLIB="${ORT_DYLIB_PATH:-$ROOT/../repo/venv/lib/python3.14/site-packages/onnxruntime/capi/libonnxruntime.1.28.0.dylib}"
if [[ ! -f "$ORT_DYLIB" ]]; then
  echo "ERROR: libonnxruntime.dylib not found at $ORT_DYLIB (set ORT_DYLIB_PATH)" >&2
  exit 1
fi

echo "==> Assembling $APP..."
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Frameworks" "$APP/Contents/Resources/ui"

cp -f "$ROOT/bin/silicon-face" "$APP/Contents/MacOS/silicon-face"
chmod +x "$APP/Contents/MacOS/silicon-face"
cp -f "$ORT_DYLIB" "$APP/Contents/Frameworks/libonnxruntime.dylib"
cp -R "$ROOT/ui/dist/." "$APP/Contents/Resources/ui/"

cat > "$APP/Contents/Info.plist" << 'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>Silicon-Face</string>
  <key>CFBundleExecutable</key>
  <string>silicon-face</string>
  <key>CFBundleIdentifier</key>
  <string>dev.siliconface.studio</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Silicon-Face</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.2.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSCameraUsageDescription</key>
  <string>Silicon-Face uses your camera for real-time local face swapping on Apple Silicon. No video leaves your Mac.</string>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
</dict>
</plist>
PLIST

echo "==> Ad-hoc code signing $APP..."
codesign --force --deep --sign - "$APP"

du -sh "$APP"
echo "==> Done! Launch with: open \"$APP\""

if [[ "$MAKE_DMG" == "1" ]]; then
  DMG="$ROOT/dist/Silicon-Face-arm64.dmg"
  rm -f "$DMG"
  hdiutil create -volname "Silicon-Face" -srcfolder "$APP" -ov -format UDZO "$DMG"
  ls -lh "$DMG"
fi
