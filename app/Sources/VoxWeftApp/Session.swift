import Foundation
import Combine
import AppKit
import UniformTypeIdentifiers

/// One /ws/voice/v2 session: state the UI shows, plus the audio plumbing.
///
/// Everything the server tells us lands here as published properties;
/// the view is a dumb renderer. Latency numbers are measured on this side —
/// they are what the person in front of the machine experiences, not what
/// the server thinks it did.
@MainActor
final class Session: ObservableObject {
    // Connection
    static let defaultServerURL = "ws://127.0.0.1:3100/ws/voice/v2"

    /// 2026-12-25：保存的地址若不是合法的 ws:// / wss:// 地址（例如偏好里被存成了 "b"），
    /// 回退到默认地址，避免连接时抛出 Objective-C 异常导致闪退。
    static func sanitizedServerURL(_ raw: String?) -> String {
        guard let raw else { return defaultServerURL }
        let t = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: t),
              let scheme = url.scheme?.lowercased(),
              scheme == "ws" || scheme == "wss",
              let host = url.host, !host.isEmpty else { return defaultServerURL }
        return t
    }

    @Published var serverURL = Session.sanitizedServerURL(
        UserDefaults.standard.string(forKey: "serverURL"))
    @Published var connected = false
    @Published var status = "空闲"

    // Config
    @Published var mode = "interpreter" {
        didSet {
            if continuous && !usesToggle { stopContinuous(flush: false) }
            finishRecordingNow()
            pushConfig()
        }
    }
    // 自动互译（2027-01-01）：默认开启。开启时向服务端发送 mode="auto"，
    // 服务端对每段话判断是中文还是英文：中文→英文，英文→中文。
    @Published var autoBilingual: Bool =
        (UserDefaults.standard.object(forKey: "autoBilingual") as? Bool) ?? true {
        didSet {
            UserDefaults.standard.set(autoBilingual, forKey: "autoBilingual")
            if continuous && !usesToggle { stopContinuous(flush: false) }
            finishRecordingNow()
            pushConfig()
        }
    }
    /// 实际发给服务端的 mode。
    var effectiveMode: String { (autoBilingual && mode != "agent") ? "auto" : mode }
    /// 自动互译的语言对 A ⇄ B（2027-01-01 pair）。默认 中文 ⇄ 英语，重启后保留。
    @Published var autoLangA: String = Session.savedPairLang("autoLangA", fallback: "zh") {
        didSet {
            // 选了和 B 相同的语言，等于交换 A/B。
            if autoLangA == autoLangB && oldValue != autoLangA { autoLangB = oldValue }
            UserDefaults.standard.set(autoLangA, forKey: "autoLangA")
            UserDefaults.standard.set(autoLangB, forKey: "autoLangB")
            pushConfig()
        }
    }
    @Published var autoLangB: String = Session.savedPairLang("autoLangB", fallback: "en") {
        didSet {
            if autoLangA == autoLangB && oldValue != autoLangB { autoLangA = oldValue }
            UserDefaults.standard.set(autoLangA, forKey: "autoLangA")
            UserDefaults.standard.set(autoLangB, forKey: "autoLangB")
            pushConfig()
        }
    }
    static func savedPairLang(_ key: String, fallback: String) -> String {
        guard let v = UserDefaults.standard.string(forKey: key),
              let info = Languages.info(v), info.asr else { return fallback }
        return v
    }
    func swapAutoPair() {
        let a = autoLangA
        // 直接写存储属性会触发 didSet；先把 B 改掉再改 A 会经过相等状态。
        // 用一个不会触发交换判断的顺序：A、B 不同，先设 A 为 B 会把 B 改成旧 A。
        autoLangA = autoLangB
        _ = a
    }
    @Published var srcLang = "zh" { didSet { pushConfig() } }
    @Published var tgtLang = "en" { didSet { pushConfig() } }
    @Published var routes = ""

    // 语速（2026-12-09）：侧栏「语速」滑块。写入 ~/VoxWeft/tts_speed，后端在每句
    // 开始朗读时重新读取该文件，所以下一句就生效，无需重启；文件保留，重启后仍有效。
    static let ttsSpeedMin = 0.6
    static let ttsSpeedMax = 1.2
    static let ttsSpeedStep = 0.05
    static let ttsSpeedDefault = 0.85
    static var ttsSpeedFile: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("VoxWeft").appendingPathComponent("tts_speed")
    }
    @Published var ttsSpeed: Double = Session.loadTTSSpeed() {
        didSet {
            let snapped = Session.snapTTSSpeed(ttsSpeed)
            if snapped != ttsSpeed { ttsSpeed = snapped; return }
            if snapped != oldValue { Session.saveTTSSpeed(snapped) }
        }
    }

    static func snapTTSSpeed(_ v: Double) -> Double {
        guard v.isFinite else { return ttsSpeedDefault }
        let steps = ((v - ttsSpeedMin) / ttsSpeedStep).rounded()
        let snapped = ttsSpeedMin + steps * ttsSpeedStep
        return (min(max(snapped, ttsSpeedMin), ttsSpeedMax) * 100).rounded() / 100
    }

    static func loadTTSSpeed() -> Double {
        guard let text = try? String(contentsOf: ttsSpeedFile, encoding: .utf8),
              let v = Double(text.split(whereSeparator: \.isWhitespace).first ?? "") else {
            return ttsSpeedDefault
        }
        return snapTTSSpeed(v)
    }

    static func saveTTSSpeed(_ v: Double) {
        let text = String(format: "%.2f\n", v)
        do {
            try text.write(to: ttsSpeedFile, atomically: true, encoding: .utf8)
        } catch {
            NSLog("VoxWeft: cannot write tts_speed: %@", error.localizedDescription)
        }
    }

    func nudgeTTSSpeed(_ delta: Double) {
        ttsSpeed = Session.snapTTSSpeed(ttsSpeed + delta)
    }

    // 音色（2026-12-25）：侧栏「音色」选择。写入 ~/VoxWeft/tts_voice
    // （default / male / female / custom），后端每句开始朗读时重新读取，下一句即生效；
    // 文件保留，重启后仍有效。「我的声音」的录音保存在 ~/VoxWeft/voices/my_voice.wav。
    enum VoiceMode: String, CaseIterable, Identifiable {
        case `default`, male, female, custom
        var id: String { rawValue }
        var label: String {
            switch self {
            case .default: return "默认"
            case .male: return "男声"
            case .female: return "女声"
            case .custom: return "我的声音"
            }
        }
    }

    nonisolated static var voxweftDir: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("VoxWeft")
    }
    static var ttsVoiceFile: URL { voxweftDir.appendingPathComponent("tts_voice") }
    nonisolated static var voicesDir: URL { voxweftDir.appendingPathComponent("voices") }
    nonisolated static var customVoiceFile: URL { voicesDir.appendingPathComponent("my_voice.wav") }
    nonisolated static let bridgeURL = URL(string: "http://127.0.0.1:8133")!

    @Published var voiceMode: VoiceMode = Session.loadVoiceMode() {
        didSet {
            guard voiceMode != oldValue else { return }
            Session.saveVoiceMode(voiceMode)
            if voiceMode == .custom { ensureCustomVoiceRegistered() }
        }
    }
    @Published var customVoiceImported = FileManager.default.fileExists(atPath: Session.customVoiceFile.path)
    @Published var voiceImportStatus = ""
    @Published var voiceImporting = false

    static func loadVoiceMode() -> VoiceMode {
        guard let text = try? String(contentsOf: ttsVoiceFile, encoding: .utf8),
              let first = text.split(whereSeparator: \.isWhitespace).first,
              let mode = VoiceMode(rawValue: first.lowercased()) else { return .default }
        return mode
    }

    static func saveVoiceMode(_ mode: VoiceMode) {
        do {
            try FileManager.default.createDirectory(at: voxweftDir, withIntermediateDirectories: true)
            try (mode.rawValue + "\n").write(to: ttsVoiceFile, atomically: true, encoding: .utf8)
        } catch {
            NSLog("VoxWeft: cannot write tts_voice: %@", error.localizedDescription)
        }
    }

    /// 选了「我的声音」但 bridge 上还没注册 custom（例如导入时后端没启动）时补注册。
    func ensureCustomVoiceRegistered() {
        customVoiceImported = FileManager.default.fileExists(atPath: Session.customVoiceFile.path)
        guard customVoiceImported else { return }
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            if Session.bridgeHasVoice("custom") { return }
            let ok = Session.registerCustomVoice()
            DispatchQueue.main.async { [weak self] in
                if ok { self?.voiceImportStatus = "已导入：my_voice.wav" }
            }
        }
    }

    /// 「导入录音…」：选文件 → afconvert 转成 WAV → 存为 my_voice.wav → 通知 bridge 注册 custom。
    func importCustomVoice() {
        let panel = NSOpenPanel()
        panel.title = "选择一段 5–10 秒的录音"
        panel.prompt = "导入"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = ["wav", "m4a", "mp3", "aiff", "aif", "caf"].compactMap { UTType(filenameExtension: $0) }
        guard panel.runModal() == .OK, let src = panel.url else { return }
        voiceImporting = true
        voiceImportStatus = "正在导入…"
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let result = Session.convertAndInstallCustomVoice(from: src)
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.voiceImporting = false
                switch result {
                case .success(let registered):
                    self.customVoiceImported = true
                    self.voiceImportStatus = registered
                        ? "已导入：my_voice.wav"
                        : "已导入：my_voice.wav（后端启动后自动生效）"
                    if self.voiceMode != .custom { self.voiceMode = .custom }
                case .failure(let message):
                    self.voiceImportStatus = "导入失败：\(message)"
                }
            }
        }
    }

    enum ImportResult { case success(Bool), failure(String) }

    nonisolated static func convertAndInstallCustomVoice(from src: URL) -> ImportResult {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: voicesDir, withIntermediateDirectories: true)
        } catch {
            return .failure(error.localizedDescription)
        }
        let tmp = voicesDir.appendingPathComponent("my_voice.importing.wav")
        try? fm.removeItem(at: tmp)
        // bridge 会把参考音频统一转成 16 kHz 单声道；这里先转成 24 kHz 单声道 16-bit WAV。
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/afconvert")
        p.arguments = ["-f", "WAVE", "-d", "LEI16@24000", "-c", "1", src.path, tmp.path]
        let errPipe = Pipe()
        p.standardError = errPipe
        p.standardOutput = Pipe()
        do {
            try p.run()
        } catch {
            return .failure(error.localizedDescription)
        }
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0, fm.fileExists(atPath: tmp.path) else {
            let msg = String(data: errData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            try? fm.removeItem(at: tmp)
            return .failure(msg.isEmpty ? "无法转换这个音频文件" : msg)
        }
        do {
            if fm.fileExists(atPath: customVoiceFile.path) {
                _ = try fm.replaceItemAt(customVoiceFile, withItemAt: tmp)
            } else {
                try fm.moveItem(at: tmp, to: customVoiceFile)
            }
        } catch {
            try? fm.removeItem(at: tmp)
            return .failure(error.localizedDescription)
        }
        return .success(registerCustomVoice())
    }

    nonisolated static func bridgeHasVoice(_ id: String) -> Bool {
        var req = URLRequest(url: bridgeURL.appendingPathComponent("voices"))
        req.timeoutInterval = 5
        guard let data = syncRequest(req),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let voices = obj["voices"] as? [[String: Any]] else { return false }
        return voices.contains { ($0["external_id"] as? String) == id }
    }

    nonisolated static func registerCustomVoice() -> Bool {
        guard let wav = try? Data(contentsOf: customVoiceFile) else { return false }
        var req = URLRequest(url: bridgeURL.appendingPathComponent("add_prompt"))
        req.httpMethod = "POST"
        req.timeoutInterval = 60
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: [
            "external_id": "custom",
            "wav_base64": wav.base64EncodedString(),
        ])
        guard let data = syncRequest(req),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return (obj["installed"] as? Bool) ?? false
    }

    nonisolated private static func syncRequest(_ req: URLRequest) -> Data? {
        let sem = DispatchSemaphore(value: 0)
        var out: Data?
        URLSession.shared.dataTask(with: req) { data, resp, _ in
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 { out = data }
            sem.signal()
        }.resume()
        sem.wait()
        return out
    }

    // Transcript
    struct Turn: Identifiable {
        let id = UUID()
        var seq: Int = 0          // server segment seq; 0 = text_input turn
        var src = ""
        var out = ""
        var firstAudioMs: Int?
        var asrMs: Int?
        var mtMs: Int?
        /// When the text reached VoxCPM2. `first audio` is measured from here,
        /// not from the press: the wait the listener perceives as "the voice
        /// is slow to start" begins when the TTS has something to say.
        var ttsAt: Date?
        /// Target language has no reliable TTS: translation shown, nothing spoken.
        var textOnly = false
        /// 自动互译时服务端为本句判定的方向（Hy-MT3 代码）。
        var srcLang: String?
        var tgtLang: String?
    }
    @Published var turns: [Turn] = []

    /// Which box of ASR → LLM → TTS is working right now; drives the dashboard.
    enum Stage: Int, Comparable {
        case idle, listening, asr, llm, tts
        static func < (a: Stage, b: Stage) -> Bool { a.rawValue < b.rawValue }
    }
    @Published var stage: Stage = .idle

    // Live levels
    @Published var micLevel: Float = 0
    @Published var speakerLevel: Float = 0
    @Published var recording = false
    /// 自动互译的连续聆听开关（2027-01-01 toggle）。打开后麦克风一直送到服务端，
    /// 服务端按停顿自动分句；点「停止」才结束并冲出最后一句。
    @Published var continuous = false
    /// 连续聆听只用于自动互译。
    var usesToggle: Bool { effectiveMode == "auto" }

    // 会话录音与双语记录（2027-01-01 record）
    let recorder = SessionRecorder()
    @Published var autoSaveRecords: Bool =
        (UserDefaults.standard.object(forKey: "autoSaveRecords") as? Bool) ?? true {
        didSet { UserDefaults.standard.set(autoSaveRecords, forKey: "autoSaveRecords") }
    }
    /// 当前正在录音的会话文件夹
    private var recordingFolder: URL?
    /// 已点停止，等待最后几句的识别、翻译和朗读结束后再写记录
    private var recordFinishPending = false
    private var recordFinishTimer: Timer?
    private var recordLastEvent = Date()
    /// 停止后显示的「已保存」提示
    @Published var savedRecordNote = ""
    @Published var savedRecordURL: URL?
    /// 本次会话里已经提交、但还没收到译文的段
    private var recordOpenSeqs: Set<Int> = []
    @Published var lastError = ""
    @Published var audioNote = ""

    // Local backend lifecycle (LM Studio + interpreter), shown in the header.
    @Published var runtimeStatus: BackendStatus = .starting
    @Published var runtimeMessage = "启动中"
    private var backendStarted = false

    private let ws = WebSocketManager()
    private let audio = AudioEngine()
    private var configDirty = false
    private var sourcePlaying = false
    private var demoQueue: [String] = []
    private var demoTimer: Timer?

    init() {
        ws.onConnected = { [weak self] in
            Task { @MainActor in self?.connected = true; self?.status = "已连接" }
        }
        ws.onDisconnected = { [weak self] why in
            Task { @MainActor in
                self?.connected = false; self?.status = "已断开：\(why)"
                self?.stage = .idle
                // 连续聆听的开关保持打开；重连后在 ready 里重新开始送音。
            }
        }
        ws.onJSON = { [weak self] obj in
            Task { @MainActor in self?.handle(obj) }
        }
        ws.onAudio = { [weak self] data in
            Task { @MainActor in self?.handleAudio(data) }
        }
        SessionRecorderNames.lookup = { L10n.languageName($0) }
        SessionRegistry.current = self
        audio.onRawMic = { [weak self] data in self?.recorder.appendMic(data) }
        audio.onMicFrame = { [weak self] frame in
            guard let self else { return }
            // 按住说话：只在按住期间发送。连续聆听：一直发送。
            if self.continuous || self.recording { self.ws.sendAudio(frame) }
        }
        audio.onMicLevel = { [weak self] lvl in
            Task { @MainActor in self?.micLevel = lvl }
        }
        audio.onSpeakerLevel = { [weak self] lvl in
            Task { @MainActor in self?.speakerLevel = lvl }
        }
    }

    // MARK: backend lifecycle

    func startBackendIfNeeded(force: Bool = false) {
        if backendStarted && !force { return }
        if runtimeStatus == .starting && backendStarted { return }
        backendStarted = true
        runtimeStatus = .starting
        runtimeMessage = "启动中"
        lastError = ""
        Backend.start(progress: { [weak self] line in
            Task { @MainActor in
                self?.runtimeMessage = L10n.progress(line)
            }
        }, completion: { [weak self] result in
            Task { @MainActor in
                guard let self else { return }
                switch result {
                case .success:
                    self.runtimeStatus = .ready
                    self.runtimeMessage = "已就绪"
                    if !self.connected { self.connect() }
                case .failure(let error):
                    self.backendStarted = false
                    self.runtimeStatus = .error
                    self.runtimeMessage = error.localizedDescription
                    self.lastError = error.localizedDescription
                    self.status = "后端出错"
                }
            }
        })
    }

    // MARK: connection

    func connect() {
        serverURL = Session.sanitizedServerURL(serverURL)
        UserDefaults.standard.set(serverURL, forKey: "serverURL")
        status = "正在连接…"
        ws.connect(to: serverURL)
        do {
            try audio.start()
            audioNote = audio.voiceProcessing ? "" : "回声消除已关闭（不支持麦克风阵列）— 请使用耳机或把音量调低"
        } catch {
            lastError = "音频：\(error.localizedDescription)"
        }
    }

    func disconnect() {
        if continuous { stopContinuous(flush: false) }
        finishRecordingNow()
        ws.disconnect(); audio.stop(); connected = false; status = "空闲"; stage = .idle
    }

    private func pushConfig() {
        guard connected else { return }
        // Never reconfigure mid-press: the server would rebuild the
        // orchestrator under audio already in flight (DEVLOG §4.7).
        // Remember and send on release instead of dropping the change.
        guard !recording else { configDirty = true; return }
        configDirty = false
        // 自动互译：src/tgt 就是语言对 A/B，服务端逐句判断方向。
        let auto = effectiveMode == "auto"
        ws.sendJSON(["type": "session_config", "mode": effectiveMode,
                     "src_lang": auto ? autoLangA : srcLang,
                     "tgt_lang": auto ? autoLangB : tgtLang])
    }

    // MARK: push-to-talk

    /// Whether the chosen source language can be recognised from speech.
    var srcCanListen: Bool { effectiveMode == "auto" ? true : (Languages.info(srcLang)?.asr ?? false) }
    /// How well the chosen target language can be spoken.
    var tgtSpeech: TTSLevel { Languages.info(tgtLang)?.tts ?? .none }

    @Published var typedText = ""

    /// Type-in path (works for every language, including those without ASR).
    func sendText() {
        let text = typedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard connected, !text.isEmpty else { return }
        typedText = ""
        audio.stopPlayback()
        stage = .llm
        turns.append(Turn(src: text))
        ws.sendJSON(["type": "text_input", "text": text, "speak_source": false])
    }

    // MARK: continuous listening (auto mode)

    func toggleContinuous() {
        if continuous { stopContinuous(flush: true) } else { startContinuous() }
    }

    func startContinuous() {
        guard connected, usesToggle, !continuous else { return }
        continuous = true
        stage = .listening
        lastError = ""
        beginRecording()
        ws.sendJSON(["type": "ptt_start", "continuous": true])
    }

    /// flush=true：告诉服务端把当前这句冲出来翻译；false：直接丢弃（切换模式时）。
    func stopContinuous(flush: Bool) {
        guard continuous else { return }
        continuous = false
        if connected {
            ws.sendJSON(["type": "ptt_end"])
        }
        scheduleRecordingFinish()
        stage = flush ? .asr : .idle
        if configDirty { pushConfig() }
    }

    func pttDown() {
        guard connected, srcCanListen, !recording else { return }
        audio.stopPlayback()
        recording = true
        stage = .listening
        ws.sendJSON(["type": "ptt_start"])
    }

    func pttUp() {
        guard recording else { return }
        recording = false
        stage = .asr
        ws.sendJSON(["type": "ptt_end"])
        if configDirty { pushConfig() }
    }

    func interrupt() {
        audio.stopPlayback()
        // 连续聆听时打断只停掉当前译文和正在说的这句，继续听。
        stage = continuous ? .listening : .idle
        ws.sendJSON(["type": "interrupt", "reason": "user"])
    }

    // MARK: mic-free demo — feeds the bundled intro text as text_input

    func playIntro() {
        guard connected, demoQueue.isEmpty else { return }
        guard let text = Self.introText(lang: srcLang) else {
            lastError = "没有「\(L10n.languageName(srcLang))」的示例介绍"; return
        }
        demoQueue = text.split(separator: "\n").map(String.init)
            .map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        status = "演示：\(demoQueue.count) 句"
        sendNextDemoLine()
    }

    func stopIntro() {
        demoQueue.removeAll(); demoTimer?.invalidate(); demoTimer = nil
        sourcePlaying = false
        interrupt()
        status = "已连接"
    }

    private func sendNextDemoLine() {
        guard !demoQueue.isEmpty else { status = "已连接"; return }
        let line = demoQueue.removeFirst()
        stage = .llm
        turns.append(Turn(src: line))
        ws.sendJSON(["type": "text_input", "text": line])
    }

    // MARK: session recording

    static var recordsRoot: URL { SessionRecorder.rootFolder }

    private func beginRecording() {
        // 上一次会话若还在等最后几句，先把它写完。
        if recordFinishPending { finishRecordingNow() }
        savedRecordNote = ""
        savedRecordURL = nil
        recordOpenSeqs.removeAll()
        guard autoSaveRecords else { recordingFolder = nil; return }
        recordingFolder = recorder.begin(pairA: autoLangA, pairB: autoLangB)
        if recordingFolder == nil { lastError = "无法创建录音记录文件夹" }
    }

    /// 停止后，最后一句还要经过识别、翻译和朗读；等它们结束（或超时）再写文件。
    private func scheduleRecordingFinish() {
        guard recorder.active else { return }
        recordFinishPending = true
        recordLastEvent = Date()
        let stoppedAt = Date()
        recordFinishTimer?.invalidate()
        recordFinishTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.recordFinishPending else { return }
                let idle = Date().timeIntervalSince(self.recordLastEvent)
                let waited = Date().timeIntervalSince(stoppedAt)
                if (self.recordOpenSeqs.isEmpty && idle > 2.0) || waited > 45 {
                    self.finishRecordingNow()
                }
            }
        }
    }

    /// 立即写完当前会话的记录（退出、切换模式、断开时）。
    func finishRecordingNow() {
        recordFinishTimer?.invalidate(); recordFinishTimer = nil
        guard recordFinishPending || recorder.active else { return }
        recordFinishPending = false
        guard let dir = recorder.finish(wait: true) else { recordingFolder = nil; return }
        recordingFolder = nil
        savedRecordURL = dir
        savedRecordNote = "已保存：\(dir.lastPathComponent)"
    }

    func openRecordsFolder() {
        let root = Self.recordsRoot
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        NSWorkspace.shared.open(root)
    }

    func revealSavedRecord() {
        guard let url = savedRecordURL else { openRecordsFolder(); return }
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }

    // MARK: server events

    private func handle(_ obj: [String: Any]) {
        guard let type = obj["type"] as? String else { return }
        switch type {
        case "ready":
            pushConfig()
            if continuous && usesToggle {
                ws.sendJSON(["type": "ptt_start", "continuous": true])
                stage = .listening
            }
        case "session_config_ack":
            routes = obj["routes"] as? String ?? ""
        case "segment_committed":
            stage = .asr
            let cseq = (obj["seq"] as? NSNumber)?.intValue ?? 0
            turns.append(Turn(seq: cseq))
            if recorder.active {
                recorder.noteSegment(seq: cseq)
                recordOpenSeqs.insert(cseq)
                recordLastEvent = Date()
            }
        case "asr":
            if recorder.active {
                recorder.noteASR(seq: (obj["seq"] as? NSNumber)?.intValue ?? 0,
                                 text: obj["text"] as? String ?? "",
                                 src: obj["src_lang"] as? String, tgt: obj["tgt_lang"] as? String)
                recordLastEvent = Date()
            }
            let i = turnIndex(for: obj)
            turns[i].src = obj["text"] as? String ?? ""
            if let v = obj["src_lang"] as? String { turns[i].srcLang = v }
            if let v = obj["tgt_lang"] as? String { turns[i].tgtLang = v }
            turns[i].asrMs = (obj["latency_ms"] as? NSNumber)?.intValue
            stage = .llm
        case "translation", "llm":
            if recorder.active {
                let tseq = (obj["seq"] as? NSNumber)?.intValue ?? 0
                recorder.noteTranslation(seq: tseq,
                                         text: obj["text"] as? String ?? "",
                                         src: obj["src_lang"] as? String, tgt: obj["tgt_lang"] as? String)
                if (obj["text"] as? String ?? "").isEmpty { recordOpenSeqs.remove(tseq) }
                recordLastEvent = Date()
            }
            let i = turnIndex(for: obj)
            turns[i].out = obj["text"] as? String ?? ""
            if let v = obj["src_lang"] as? String { turns[i].srcLang = v }
            if let v = obj["tgt_lang"] as? String { turns[i].tgtLang = v }
            turns[i].mtMs = (obj["latency_ms"] as? NSNumber)?.intValue
            // The server hands this same text to the TTS on the next line, so
            // its arrival is the closest the client can stand to "VoxCPM2 got
            // the text" — and that is what `first audio` is measured against.
            if turns[i].ttsAt == nil { turns[i].ttsAt = Date() }
            stage = .tts
        case "llm_sentence":
            let i = turnIndex(for: obj)
            turns[i].out += obj["text"] as? String ?? ""
            if turns[i].ttsAt == nil { turns[i].ttsAt = Date() }
            stage = .tts
        case "state":
            switch obj["state"] as? String {
            case "thinking": stage = .llm
            case "speaking": stage = .tts
            case "idle": stage = .idle
            default: break
            }
        case "source_audio":
            // Demo: the source line is read aloud first. It is TTS work, but
            // not the turn being timed — `ttsAt` is still unset here.
            sourcePlaying = true
            stage = .tts
        case "audio_end":
            if recorder.active {
                recorder.ttsSegmentEnded()
                recordOpenSeqs.remove((obj["seq"] as? NSNumber)?.intValue ?? 0)
                recordLastEvent = Date()
            }
            audio.endOfUtterance()
            sourcePlaying = false
        case "audio_start":
            if recorder.active, !sourcePlaying {
                recorder.ttsSegmentStarted(seq: (obj["seq"] as? NSNumber)?.intValue ?? 0)
                recordLastEvent = Date()
            }
            stage = .tts
            if sourcePlaying { break }
            let i = turnIndex(for: obj)
            guard turns[i].firstAudioMs == nil else { break }
            if let t = turns[i].ttsAt {
                turns[i].firstAudioMs = Int(Date().timeIntervalSince(t) * 1000)
            } else if let ms = (obj["tts_latency_ms"] as? NSNumber)?.intValue {
                // `speak` turns carry no translation event; take the server's
                // own text-to-first-chunk measurement instead.
                turns[i].firstAudioMs = ms
            }
        case "turn_end":
            if recorder.active {
                recordOpenSeqs.remove((obj["seq"] as? NSNumber)?.intValue ?? 0)
                recordLastEvent = Date()
            }
            stage = .idle
            if !demoQueue.isEmpty {
                // Give playback a beat to drain before the next line.
                demoTimer = Timer.scheduledTimer(withTimeInterval: 0.6, repeats: false) { [weak self] _ in
                    Task { @MainActor in self?.sendNextDemoLine() }
                }
            }
        case "no_speech":
            let quiet = (obj["too_quiet"] as? Bool) ?? false
            lastError = quiet ? "声音太小（峰值 \(obj["peak_rms"] ?? "?") < \(obj["threshold"] ?? "?")）"
                              : "未检测到语音"
            stage = .idle
        case "interrupted":
            audio.stopPlayback()
            stage = .idle
        case "tts_skipped":
            // The server declined to speak a language it cannot speak reliably.
            if (obj["role"] as? String) != "source", !turns.isEmpty {
                turns[turns.count - 1].textOnly = true
                if recorder.active {
                    let sseq = (obj["seq"] as? NSNumber)?.intValue ?? turns[turns.count - 1].seq
                    recorder.noteTextOnly(seq: sseq)
                    recordOpenSeqs.remove(sseq)
                }
            }
            if stage == .tts { stage = .llm }
        case "error":
            lastError = "\(obj["stage"] ?? ""): \(obj["message"] ?? "")"
            stage = .idle
        default:
            break
        }
    }

    /// Events carry the server's segment `seq`; match on it. `seq` 0 (or
    /// absent) is a text_input turn, which the client created itself — use
    /// the last turn. Segments are committed synchronously while their ASR
    /// arrives later, so "the last turn" is wrong as soon as two segments
    /// are in flight.
    private func turnIndex(for obj: [String: Any]) -> Int {
        let seq = (obj["seq"] as? NSNumber)?.intValue ?? 0
        if seq > 0, let i = turns.lastIndex(where: { $0.seq == seq }) { return i }
        if turns.isEmpty { turns.append(Turn(seq: seq)) }
        return turns.count - 1
    }

    private func handleAudio(_ data: Data) {
        if recorder.active, !sourcePlaying {
            recorder.appendTTS(data)
            recordLastEvent = Date()
        }
        if !sourcePlaying, !turns.isEmpty, turns[turns.count - 1].firstAudioMs == nil,
           let t = turns[turns.count - 1].ttsAt {
            turns[turns.count - 1].firstAudioMs = Int(Date().timeIntervalSince(t) * 1000)
        }
        audio.play(data, sampleRate: 48000)
    }

    /// Bundled intro text. Under SwiftPM it is a package resource; when built
    /// with plain `swiftc` (app/build.sh, for machines with only Command Line
    /// Tools) it sits in an `intro/` directory next to the executable.
    private static func introText(lang: String) -> String? {
        let name = "intro_\(lang)"
        var candidates: [URL] = []
        #if SWIFT_PACKAGE
        if let u = Bundle.module.url(forResource: name, withExtension: "txt", subdirectory: "intro") {
            candidates.append(u)
        }
        #endif
        if let exe = Bundle.main.executableURL {
            candidates.append(exe.deletingLastPathComponent().appendingPathComponent("intro/\(name).txt"))
            candidates.append(exe.deletingLastPathComponent()
                .appendingPathComponent("../Resources/intro/\(name).txt").standardized)
        }
        for u in candidates {
            if let t = try? String(contentsOf: u, encoding: .utf8) { return t }
        }
        return nil
    }
}
