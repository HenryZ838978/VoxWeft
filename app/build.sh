#!/bin/bash
# Build VoxWeftApp without Xcode (Command Line Tools only).
# SwiftPM's manifest linking is frequently broken on CLT-only installs;
# this compiles the sources directly and lays out a minimal .app bundle.
set -euo pipefail
cd "$(dirname "$0")"
OUT=${1:-build}
APP="$OUT/VoxWeft.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/intro"
echo "compiling…"
swiftc -O -target arm64-apple-macosx14.0 \
  -framework SwiftUI -framework AppKit -framework AVFoundation -framework Accelerate \
  Sources/VoxWeftApp/*.swift -o "$APP/Contents/MacOS/VoxWeftApp"
cp Sources/VoxWeftApp/intro/*.txt "$APP/Contents/Resources/intro/"
cp Resources/logo.png Resources/logo@2x.png "$APP/Contents/Resources/"
cp Resources/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>VoxWeft</string>
  <key>CFBundleIdentifier</key><string>ai.openbmb.voxweft</string>
  <key>CFBundleExecutable</key><string>VoxWeftApp</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.3.0</string>
  <key>CFBundleVersion</key><string>4</string>
  <key>CFBundleDevelopmentRegion</key><string>zh-Hans</string>
  <key>CFBundleLocalizations</key>
  <array>
    <string>zh-Hans</string>
  </array>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSMultipleInstancesProhibited</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>VoxWeft 会在本机听取你的语音并翻译。</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
# Simplified Chinese localization so system menus (Quit / Hide / …) follow zh-Hans.
mkdir -p "$APP/Contents/Resources/zh-Hans.lproj"
cat > "$APP/Contents/Resources/zh-Hans.lproj/InfoPlist.strings" <<'STRINGS'
/* zh-Hans */
CFBundleName = "VoxWeft";
CFBundleDisplayName = "VoxWeft";
NSMicrophoneUsageDescription = "VoxWeft 会在本机听取你的语音并翻译。";
STRINGS

echo "built $APP"
echo "run:   open $APP        (or $APP/Contents/MacOS/VoxWeftApp)"
