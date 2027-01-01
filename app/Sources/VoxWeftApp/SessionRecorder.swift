import Foundation
import AppKit

/// 自动互译的会话录音与双语记录（2027-01-01 record）。
///
/// 一次会话 = 点「开始互译」到点「停止」。保存到
/// ~/Documents/VoxWeft记录/<yyyy-MM-dd HHmmss>/：
///   原声录音.wav   整段麦克风原声（门控之前的原始采集）
///   译文朗读.wav   按顺序拼接的译文语音（48 kHz）
///   记录.md / 记录.txt / 记录.srt
///
/// 所有磁盘写入都在自己的串行队列上，音频线程只做一次异步派发。
final class SessionRecorder: @unchecked Sendable {
    static let rootFolder: URL = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Documents/VoxWeft记录", isDirectory: true)

    private let queue = DispatchQueue(label: "voxweft.session-recorder", qos: .utility)

    struct Entry {
        let seq: Int
        var offset: TimeInterval
        var srcLang: String?
        var tgtLang: String?
        var src = ""
        var out = ""
        var textOnly = false
        /// 译文语音在 译文朗读.wav 中的起止（秒）
        var audioStart: TimeInterval?
        var audioEnd: TimeInterval?
    }

    private(set) var active = false
    private var folder: URL?
    private var startedAt = Date()
    private var pairA = "zh"
    private var pairB = "en"
    private var micFile: FileHandle?
    private var ttsFile: FileHandle?
    private var micBytes = 0
    private var ttsBytes = 0
    private var entries: [Entry] = []
    private var currentTTSSeq: Int?
    private let micRate = 16000
    private let ttsRate = 48000

    // MARK: lifecycle

    /// 在主线程调用；返回会话文件夹。
    func begin(pairA: String, pairB: String) -> URL? {
        if active { _ = finish(wait: true) }
        let start = Date()
        let fmt = DateFormatter()
        fmt.dateFormat = "yyyy-MM-dd HHmmss"
        var dir = Self.rootFolder.appendingPathComponent(fmt.string(from: start), isDirectory: true)
        var n = 2
        while FileManager.default.fileExists(atPath: dir.path) {
            dir = Self.rootFolder.appendingPathComponent(fmt.string(from: start) + "-\(n)", isDirectory: true)
            n += 1
        }
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        } catch {
            NSLog("SessionRecorder: cannot create \(dir.path): \(error)")
            return nil
        }
        folder = dir
        startedAt = start
        self.pairA = pairA
        self.pairB = pairB
        entries = []
        micBytes = 0
        ttsBytes = 0
        currentTTSSeq = nil
        active = true
        queue.async { [self] in
            micFile = Self.createWav(dir.appendingPathComponent("原声录音.wav"))
            ttsFile = Self.createWav(dir.appendingPathComponent("译文朗读.wav"))
        }
        return dir
    }

    // MARK: audio (called from audio thread / main thread; returns immediately)

    func appendMic(_ data: Data) {
        guard active else { return }
        queue.async { [self] in
            guard let f = micFile else { return }
            f.write(data)
            micBytes += data.count
        }
    }

    func ttsSegmentStarted(seq: Int) {
        guard active else { return }
        queue.async { [self] in
            closeTTSSegment()
            currentTTSSeq = seq
            let t = Double(ttsBytes / 2) / Double(ttsRate)
            if let i = entries.firstIndex(where: { $0.seq == seq }) {
                entries[i].audioStart = t
            } else {
                var e = Entry(seq: seq, offset: Date().timeIntervalSince(startedAt))
                e.audioStart = t
                entries.append(e)
            }
        }
    }

    func appendTTS(_ data: Data) {
        guard active else { return }
        queue.async { [self] in
            guard let f = ttsFile else { return }
            f.write(data)
            ttsBytes += data.count
        }
    }

    func ttsSegmentEnded() {
        guard active else { return }
        queue.async { [self] in closeTTSSegment() }
    }

    private func closeTTSSegment() {
        guard let seq = currentTTSSeq else { return }
        let t = Double(ttsBytes / 2) / Double(ttsRate)
        if let i = entries.firstIndex(where: { $0.seq == seq }) { entries[i].audioEnd = t }
        currentTTSSeq = nil
    }

    // MARK: text events (main thread)

    func noteSegment(seq: Int) {
        guard active else { return }
        let off = Date().timeIntervalSince(startedAt)
        queue.async { [self] in
            if !entries.contains(where: { $0.seq == seq }) {
                entries.append(Entry(seq: seq, offset: off))
            }
        }
    }

    func noteASR(seq: Int, text: String, src: String?, tgt: String?) {
        guard active else { return }
        let off = Date().timeIntervalSince(startedAt)
        queue.async { [self] in
            let i = self.index(seq, offset: off)
            self.entries[i].src = text
            if let src { self.entries[i].srcLang = src }
            if let tgt { self.entries[i].tgtLang = tgt }
        }
    }

    func noteTranslation(seq: Int, text: String, src: String?, tgt: String?) {
        guard active else { return }
        let off = Date().timeIntervalSince(startedAt)
        queue.async { [self] in
            let i = self.index(seq, offset: off)
            self.entries[i].out = text
            if let src { self.entries[i].srcLang = src }
            if let tgt { self.entries[i].tgtLang = tgt }
        }
    }

    func noteTextOnly(seq: Int) {
        guard active else { return }
        queue.async { [self] in
            if let i = self.entries.firstIndex(where: { $0.seq == seq }) { self.entries[i].textOnly = true }
        }
    }

    private func index(_ seq: Int, offset: TimeInterval) -> Int {
        if let i = entries.firstIndex(where: { $0.seq == seq }) { return i }
        entries.append(Entry(seq: seq, offset: offset))
        return entries.count - 1
    }

    // MARK: finish

    /// 结束会话并写文件。wait=true 时同步等待写完（退出时用）。
    @discardableResult
    func finish(wait: Bool, completion: (@Sendable (URL?) -> Void)? = nil) -> URL? {
        guard active, let dir = folder else { completion?(nil); return nil }
        active = false
        let end = Date()
        let work = { [self] in
            closeTTSSegment()
            Self.finalizeWav(micFile, dataBytes: micBytes, sampleRate: micRate)
            Self.finalizeWav(ttsFile, dataBytes: ttsBytes, sampleRate: ttsRate)
            micFile = nil
            ttsFile = nil
            let list = entries.filter { !$0.src.isEmpty || !$0.out.isEmpty }.sorted { $0.seq < $1.seq }
            let micDur = Double(micBytes / 2) / Double(micRate)
            let ttsDur = Double(ttsBytes / 2) / Double(ttsRate)
            try? renderMarkdown(list, end: end, micDur: micDur, ttsDur: ttsDur)
                .write(to: dir.appendingPathComponent("记录.md"), atomically: true, encoding: .utf8)
            try? renderText(list, end: end, micDur: micDur)
                .write(to: dir.appendingPathComponent("记录.txt"), atomically: true, encoding: .utf8)
            try? renderSRT(list, micDur: micDur)
                .write(to: dir.appendingPathComponent("记录.srt"), atomically: true, encoding: .utf8)
            completion?(dir)
        }
        if wait { queue.sync(execute: work) } else { queue.async(execute: work) }
        return dir
    }

    // MARK: rendering

    private func name(_ code: String?) -> String {
        guard let code else { return "?" }
        return SessionRecorderNames.name(code)
    }

    private func direction(_ e: Entry) -> String {
        "\(name(e.srcLang ?? pairA))→\(name(e.tgtLang ?? pairB))"
    }

    private static let stamp: DateFormatter = {
        let f = DateFormatter(); f.dateFormat = "yyyy-MM-dd HH:mm:ss"; return f
    }()

    static func clock(_ t: TimeInterval) -> String {
        let s = max(0, Int(t.rounded()))
        return String(format: "%02d:%02d:%02d", s / 3600, (s % 3600) / 60, s % 60)
    }

    private static func srtTime(_ t: TimeInterval) -> String {
        let ms = max(0, Int((t * 1000).rounded()))
        return String(format: "%02d:%02d:%02d,%03d", ms / 3600000, (ms / 60000) % 60, (ms / 1000) % 60, ms % 1000)
    }

    private func durationText(_ d: TimeInterval) -> String {
        let s = Int(d.rounded())
        return s >= 60 ? "\(s / 60) 分 \(s % 60) 秒" : "\(s) 秒"
    }

    private func renderMarkdown(_ list: [Entry], end: Date, micDur: Double, ttsDur: Double) -> String {
        var s = "# VoxWeft 自动互译记录\n\n"
        s += "- 日期：\(Self.stamp.string(from: startedAt).prefix(10))\n"
        s += "- 开始：\(Self.stamp.string(from: startedAt))\n"
        s += "- 结束：\(Self.stamp.string(from: end))\n"
        s += "- 时长：\(durationText(end.timeIntervalSince(startedAt)))（原声录音 \(durationText(micDur))）\n"
        s += "- 语言对：\(name(pairA)) ⇄ \(name(pairB))\n"
        s += "- 句数：\(list.count)\n"
        s += "- 音频：原声录音.wav · 译文朗读.wav（\(durationText(ttsDur))）\n\n"
        if list.isEmpty { s += "_本次会话没有识别到语音。_\n" }
        for (n, e) in list.enumerated() {
            s += "## \(n + 1). [\(Self.clock(e.offset))] \(direction(e))\n\n"
            s += "- 原文：\(e.src.isEmpty ? "…" : e.src)\n"
            s += "- 译文：\(e.out.isEmpty ? "…" : e.out)\(e.textOnly ? "（仅文字 · 未朗读）" : "")\n\n"
        }
        return s
    }

    private func renderText(_ list: [Entry], end: Date, micDur: Double) -> String {
        var s = "VoxWeft 自动互译记录\n"
        s += "开始：\(Self.stamp.string(from: startedAt))  结束：\(Self.stamp.string(from: end))\n"
        s += "时长：\(durationText(end.timeIntervalSince(startedAt)))  语言对：\(name(pairA)) ⇄ \(name(pairB))  句数：\(list.count)\n\n"
        for (n, e) in list.enumerated() {
            s += "\(n + 1). [\(Self.clock(e.offset))] \(direction(e))\n"
            s += "原文：\(e.src)\n"
            s += "译文：\(e.out)\(e.textOnly ? "（仅文字 · 未朗读）" : "")\n\n"
        }
        return s
    }

    private func renderSRT(_ list: [Entry], micDur: Double) -> String {
        var s = ""
        for (n, e) in list.enumerated() {
            let start = e.offset
            var end: TimeInterval
            if n + 1 < list.count { end = max(start + 0.5, list[n + 1].offset) }
            else { end = max(start + 3, micDur) }
            if end <= start { end = start + 1 }
            s += "\(n + 1)\n\(Self.srtTime(start)) --> \(Self.srtTime(end))\n"
            s += "[\(direction(e))] \(e.src)\n\(e.out)\n\n"
        }
        return s
    }

    // MARK: wav

    private static func wavHeader(dataBytes: Int, sampleRate: Int) -> Data {
        var d = Data()
        func str(_ s: String) { d.append(contentsOf: Array(s.utf8)) }
        func u32(_ v: Int) { var x = UInt32(v).littleEndian; withUnsafeBytes(of: &x) { d.append(contentsOf: $0) } }
        func u16(_ v: Int) { var x = UInt16(v).littleEndian; withUnsafeBytes(of: &x) { d.append(contentsOf: $0) } }
        str("RIFF"); u32(36 + dataBytes); str("WAVE")
        str("fmt "); u32(16); u16(1); u16(1); u32(sampleRate); u32(sampleRate * 2); u16(2); u16(16)
        str("data"); u32(dataBytes)
        return d
    }

    private static func createWav(_ url: URL) -> FileHandle? {
        FileManager.default.createFile(atPath: url.path, contents: wavHeader(dataBytes: 0, sampleRate: 16000))
        guard let f = try? FileHandle(forWritingTo: url) else { return nil }
        f.seekToEndOfFile()
        return f
    }

    private static func finalizeWav(_ f: FileHandle?, dataBytes: Int, sampleRate: Int) {
        guard let f else { return }
        f.seek(toFileOffset: 0)
        f.write(wavHeader(dataBytes: dataBytes, sampleRate: sampleRate))
        try? f.close()
    }
}

/// 语言代码 → 中文名。由 App 启动时注入，避免记录器依赖界面代码。
enum SessionRecorderNames {
    nonisolated(unsafe) static var lookup: @Sendable (String) -> String = { $0 }
    static func name(_ code: String) -> String { lookup(code) }
}
