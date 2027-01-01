# VoxWeft macOS shell

A thin SwiftUI client for `voxweft serve`. Hold-to-talk, streamed 48 kHz
playback with a 200 ms jitter buffer, per-turn latency chips (ASR / MT /
first audio / total, measured client-side), and a mic-free demo that feeds the
bundled repo intro through the same pipeline — handy for screen recordings.

~500 lines, three files. It is disposable by design: the protocol lives in
`voxweft/runtime/server.py`, not here.

## Build

With Xcode:

```bash
cd app && rm -rf .build && swift build -c release
.build/release/VoxWeftApp
```

With Command Line Tools only (SwiftPM manifest linking is often broken on
CLT installs; this compiles with `swiftc` and lays out a minimal `.app`):

```bash
cd app && ./build.sh && open build/VoxWeft.app
```

`rm -rf .build` before rebuilding after copying sources onto another machine:
SwiftPM trusts mtimes and will report "Build complete" in ~3 s without
compiling anything. A real build is 30+ s.

## Run

Launch `/Applications/VoxWeft.app`. On start the app runs `~/VoxWeft/voxweft_up.sh`
in the background: it starts the LM Studio server on port 1234 if needed, loads
Hy-MT3 under the identifier `hy-mt3`, and starts `voxweft bridge` / `voxweft serve`
if they are not already listening. The header shows **starting / ready / error**;
once ready, the app connects on its own. The first launch can take 10–30 seconds
while the model loads.

Quit with Cmd+Q or by closing the window. That runs `~/VoxWeft/voxweft_down.sh`,
which stops the interpreter and unloads Hy-MT3 (about 31 GB). The LM Studio app
itself is left running. A force-quit (`kill -9`) skips that cleanup.

1. Launch the app and wait until the header says ready / connected.
   macOS will ask for microphone permission once.
2. Pick mode and languages. Hold the big button to talk; release to translate.
   `▶︎ Play repo intro` runs the six bundled sentences without a microphone.

## Recording a demo

```bash
screencapture -v -V 60 demo.mov        # 60 s of the whole screen, with system audio
```

or QuickTime › File › New Screen Recording. Playback goes through the default
output device, so it is captured. Keep the latency chips in frame — they are
the point.

## Notes

* No SwiftUI `Button` in this app. On macOS 26 with Swift 6.3 a plain Button
  click aborts inside `_ButtonGesture` (DEVLOG §7.2); everything is a gesture.
* Capture and playback share one `AVAudioEngine` with voice processing on, so
  the system AEC has the playback signal as reference. Two engines = no AEC.

## 0.3.0 — all 102 Hy-MT3 languages
- Single source of truth: `voxweft/runtime/languages.py` (names, Hy-MT3 codes, ASR/TTS capability).
- After editing it, run `python scripts/gen_swift_languages.py` to regenerate `LanguageTable.swift`.
- Pickers are searchable (Chinese / English / pinyin / code); no source ASR → type text; no reliable TTS → text only (`tts_skipped`).
