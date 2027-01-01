import AVFoundation
import Accelerate

/// 全双工音频：一路采集（16kHz 单声道 PCM16），一路播放（48kHz 来自服务端）。
///
/// 为什么用 Swift 而不是网页：展厅是外放 + 麦克风同场，必须开系统级 AEC
/// （`setVoiceProcessingEnabled(true)`）——它拿播放信号做参考来消回声，
/// Chrome 对 WebAudio 的回声消除在扬声器外放时效果很差。
///
/// 采集与播放**必须走同一个 AVAudioEngine**：AEC 是引擎级的，把采集和播放
/// 拆到两个引擎上就失效了，而且更容易产生回声环路。
final class AudioEngine {
    static let micSampleRate: Double = 16000
    static let chunkSamples = 512              // 32ms @16kHz — 与服务端 FRAME_S 对齐

    private var engine = AVAudioEngine()
    private var player = AVAudioPlayerNode()
    private var converter: AVAudioConverter?

    /// 采集到的 16k 单声道 PCM16 帧（1024 字节）
    var onMicFrame: ((Data) -> Void)?
    /// 原始麦克风音频（16 kHz PCM16），在回声门控之前回调，用于会话录音。
    var onRawMic: ((Data) -> Void)?
    var onMicLevel: ((Float) -> Void)?
    var onSpeakerLevel: ((Float) -> Void)?

    private(set) var isRunning = false

    // 回声防护（2027-01-01）：本机播放译文期间（以及播完后一小段尾音时间）不向
    // 服务端送麦克风音频，避免外放的译文被麦克风再次收进去、又被翻译一遍。
    // 这台 Mac 上系统回声消除（voice processing）启动失败，只能靠这个门控。
    private let gateLock = NSLock()
    private var playbackBusy = false
    private var playbackEndedAt = Date.distantPast
    private var gatedFrames = 0
    static let echoTailSeconds: TimeInterval = 0.4
    /// 门控期间保留最近一小段真实麦克风音频；门控结束后若其中有人声，补送出去，
    /// 减少下一句开头被吃掉。只保留尾音阶段（播放已结束）的音频，播放期间的回声不保留。
    private var tailRing = Data()
    private var wasGated = false
    private static let prerollBytes = Int(0.35 * micSampleRate) * 2

    /// 麦克风回调线程调用。
    private func micShouldBeGated() -> Bool {
        gateLock.lock(); defer { gateLock.unlock() }
        if playbackBusy { return true }
        return Date().timeIntervalSince(playbackEndedAt) < Self.echoTailSeconds
    }

    /// 主线程调用：根据播放队列更新门控状态。
    private func updatePlaybackBusy() {
        let busy = queued > 0 || !pendingPlay.isEmpty
        gateLock.lock()
        if playbackBusy && !busy { playbackEndedAt = Date() }
        playbackBusy = busy
        gateLock.unlock()
    }

    private let micFormat = AVAudioFormat(commonFormat: .pcmFormatInt16,
                                          sampleRate: micSampleRate,
                                          channels: 1,
                                          interleaved: true)!

    /// 播放格式随服务端 `audio_start.sample_rate` 变，默认 48k。
    private var playFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                           sampleRate: 48000, channels: 1,
                                           interleaved: false)!

    // 用列表攒帧、统一切成 1024 字节再发——硬件回调给的块大小不固定，
    // 直接转发会让服务端拿到非对齐的帧长。
    private var pendingMic = Data()

    // 下行播放缓冲。
    //
    // 两件事在这里一起解决：
    //  1. WS 消息边界和服务端 200 ms 块不对齐 → 攒到整块再 scheduleBuffer，
    //     不然节点在每个碎片边界各自衔接，听感是周期性「咔」。
    //  2. 服务端产出可能**慢于实时**（M2 上 TTS RTF ≈ 1.5：每 ~300 ms 才来
    //     200 ms 音频）。逐块即到即播，播放器每播完一块就饿 ~100 ms，听感是
    //     一卡一顿的细碎断裂——不是采样率问题，是喂不上。所以开播前先攒
    //     preroll 秒，播放中队列见底就重新进入攒料状态，用一次性的启动延迟
    //     换连续播放。RTF > 1 时每句仍会有一次卡顿（攒的 preroll 用完之后），
    //     preroll 越大越少；实时机器上（M3 Ultra）preroll 只是一次 0.6 s 延迟。
    private var pendingPlay = Data()
    private let playChunkBytes = 9600 * 2      // 200ms @48kHz，与服务端一致
    private var playFlushTimer: Timer?
    /// 攒料阈值（字节）。0.6 s @48k int16。
    private let prerollBytes = 48000 * 2 * 6 / 10
    /// true = 正在攒料，攒够 preroll 前不向节点排队
    private var buffering = true
    /// 已排队未播完的 buffer 数（在 completion 回调里递减）
    private var queued = 0

    // MARK: - 生命周期

    /// 会话是否希望音频处于运行状态（connect 后为 true，disconnect/stop 后为 false）。
    /// 用于设备切换后的自动恢复。
    private var wantsRunning = false
    private var configObserver: NSObjectProtocol?
    private var recoveryScheduled = false

    /// 2026-12-25：启动失败后的重试等待（秒）。VP 失败后系统会拆掉语音处理聚合设备，
    /// 紧接着立刻重建无 VP 引擎时，CoreAudio 仍在重配置（日志：
    /// "Failed to create tap, config change pending"、outputHWFormat 无效、-10875），
    /// 所以先等一小会儿再试。总等待上限 0.35 + 0.6 + 0.6 = 1.55 s。

    func start() throws {
        wantsRunning = true
        installConfigObserverIfNeeded()
        guard !isRunning else { return }
        // Voice processing (system AEC) is what makes speaker + mic in one
        // room work. It is not universally available: on a MacBook Pro whose
        // built-in array reports 3 input channels, enabling VP turns the
        // input into 7 channels and the engine's output unit then fails to
        // initialize (-10875). Try with VP first; if start() fails, rebuild
        // the engine without it. Playback is more important than AEC.
        //
        // 2026-12-25：失败后不立刻重试。顺序：VP → 等 350 ms → VP → 等 600 ms →
        // 无 VP → 等 600 ms → 无 VP。同步调用（connect() 在主线程），用 Thread.sleep。
        var lastError: Error?
        let plan: [(vp: Bool, delay: TimeInterval)] = [
            (true, 0), (true, 0.35), (false, 0.6), (false, 0.6),
        ]
        for (attempt, step) in plan.enumerated() {
            if step.delay > 0 { Thread.sleep(forTimeInterval: step.delay) }
            do {
                try startEngine(voiceProcessing: step.vp)
                if attempt > 0 {
                    NSLog("AudioEngine: started on attempt %d (voice processing: %@)",
                          attempt + 1, step.vp ? "on" : "off")
                }
                return
            } catch {
                lastError = error
                NSLog("AudioEngine: start attempt %d (voice processing: %@) failed: %@",
                      attempt + 1, step.vp ? "on" : "off", "\(error)")
                discardEngine()
            }
        }
        wantsRunning = false
        throw lastError ?? AudioError.noInputDevice
    }

    /// 丢掉一次失败尝试留下的引擎，避免它稍后发出的配置变更通知干扰下一次尝试。
    private func discardEngine() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        isRunning = false
    }

    private func installConfigObserverIfNeeded() {
        guard configObserver == nil else { return }
        configObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: nil, queue: .main
        ) { [weak self] note in
            guard let self,
                  let changed = note.object as? AVAudioEngine,
                  changed === self.engine,
                  self.wantsRunning, self.isRunning,
                  !self.engine.isRunning,
                  !self.recoveryScheduled else { return }
            // 设备切换（如连续互通麦克风接入/断开）会让引擎停止。稍等 CoreAudio 稳定后重建。
            self.recoveryScheduled = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { [weak self] in
                guard let self else { return }
                self.recoveryScheduled = false
                guard self.wantsRunning, !self.engine.isRunning else { return }
                self.engine.inputNode.removeTap(onBus: 0)
                self.isRunning = false
                do {
                    try self.start()
                    NSLog("AudioEngine: restarted after audio configuration change")
                } catch {
                    NSLog("AudioEngine: restart after configuration change failed: %@", "\(error)")
                }
            }
        }
    }

    private(set) var voiceProcessing = false

    private func startEngine(voiceProcessing vp: Bool) throws {
        // A fresh engine each attempt: setVoiceProcessingEnabled cannot be
        // toggled back reliably on a configured graph.
        engine = AVAudioEngine()
        player = AVAudioPlayerNode()
        let input = engine.inputNode

        if vp { try input.setVoiceProcessingEnabled(true) }
        let hwFormat = input.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else {
            throw AudioError.noInputDevice
        }
        // 2026-12-25：输出硬件格式无效（采样率/声道为 0）说明 CoreAudio 正在重配置，
        // 此时 engine.start() 会以 -10875 失败；提前抛出，交给 start() 等待后重试。
        let outHWFormat = engine.outputNode.outputFormat(forBus: 0)
        guard outHWFormat.sampleRate > 0, outHWFormat.channelCount > 0 else {
            throw AudioError.outputUnavailable
        }
        guard let conv = AVAudioConverter(from: hwFormat, to: micFormat) else {
            throw AudioError.converterUnavailable
        }
        converter = conv

        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: playFormat)

        input.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { [weak self] buf, _ in
            self?.handleMic(buf)
        }

        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            throw error
        }
        player.play()
        voiceProcessing = vp
        isRunning = true
    }

    func stop() {
        wantsRunning = false
        guard isRunning else { return }
        engine.inputNode.removeTap(onBus: 0)
        player.stop()
        engine.stop()
        engine.disconnectNodeOutput(player)
        isRunning = false
        pendingMic.removeAll()
    }

    // MARK: - 采集

    private func handleMic(_ buffer: AVAudioPCMBuffer) {
        guard let conv = converter else { return }

        let ratio = micFormat.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 16
        guard let out = AVAudioPCMBuffer(pcmFormat: micFormat, frameCapacity: capacity) else { return }

        var err: NSError?
        var consumed = false
        conv.convert(to: out, error: &err) { _, status in
            // 每块输入只喂一次；再要就报 noData，否则 converter 会重复消费
            if consumed { status.pointee = .noDataNow; return nil }
            consumed = true
            status.pointee = .haveData
            return buffer
        }
        guard err == nil, out.frameLength > 0, let ptr = out.int16ChannelData?[0] else { return }

        let count = Int(out.frameLength)
        let data = Data(bytes: ptr, count: count * 2)

        // 电平表（用采集后的 16k 数据算，和送给服务端的是同一份）
        onMicLevel?(Self.rms(ptr, count))
        onRawMic?(data)

        if micShouldBeGated() {
            // 播放中：不送真实麦克风数据（电平表照常显示），改送同样长度的静音，
            // 这样服务端的停顿计时继续走，上一句能在播放期间正常断句。
            pendingMic.removeAll()
            gatedFrames += 1
            if gatedFrames == 1 || gatedFrames % 100 == 0 {
                NSLog("AudioEngine: mic gated during playback (%d buffers)", gatedFrames)
            }
            gateLock.lock(); let busy = playbackBusy; gateLock.unlock()
            if busy {
                tailRing.removeAll()
            } else {
                tailRing.append(data)
                if tailRing.count > Self.prerollBytes {
                    tailRing.removeFirst(tailRing.count - Self.prerollBytes)
                }
            }
            wasGated = true
            pendingMic.append(Data(count: data.count))
        } else {
            if wasGated {
                wasGated = false
                if Self.hasSpeech(tailRing) { pendingMic.append(tailRing) }
                tailRing.removeAll()
            }
            pendingMic.append(data)
        }
        let frameBytes = Self.chunkSamples * 2      // 1024
        while pendingMic.count >= frameBytes {
            let frame = pendingMic.prefix(frameBytes)
            pendingMic.removeFirst(frameBytes)
            onMicFrame?(Data(frame))
        }
    }


    /// 粗略判断一段 PCM16 里有没有人声。
    private static func hasSpeech(_ data: Data) -> Bool {
        let n = data.count / 2
        guard n > 0 else { return false }
        var sum = 0.0
        data.withUnsafeBytes { raw in
            guard let p = raw.baseAddress?.assumingMemoryBound(to: Int16.self) else { return }
            for i in 0..<n { let v = Double(p[i]) / 32768.0; sum += v * v }
        }
        return (sum / Double(n)).squareRoot() > 0.02
    }

    // MARK: - 播放

    /// 播放服务端下行的一块 PCM16。`sampleRate` 变了会自动重建连接。
    func play(_ data: Data, sampleRate: Double) {
        guard isRunning, !data.isEmpty else { return }
        if abs(playFormat.sampleRate - sampleRate) > 1 {
            rebuildPlayback(sampleRate: sampleRate)
        }
        pendingPlay.append(data)
        updatePlaybackBusy()
        if buffering && pendingPlay.count < prerollBytes {
            scheduleFlushTimer()           // 句子比 preroll 还短时兜底
            return
        }
        buffering = false
        drainPlaybackBuffer()
        if !pendingPlay.isEmpty { scheduleFlushTimer() }
    }

    /// 服务端说这一段结束了：把尾巴冲出去，不必等 preroll。
    func endOfUtterance() {
        playFlushTimer?.invalidate(); playFlushTimer = nil
        buffering = false
        drainPlaybackBuffer()
        if !pendingPlay.isEmpty {
            let rest = pendingPlay; pendingPlay.removeAll(); enqueue(rest)
        }
        buffering = true                    // 下一段重新攒料
    }

    /// 把攒够的整块交给播放节点。
    private func drainPlaybackBuffer() {
        while pendingPlay.count >= playChunkBytes {
            let chunk = pendingPlay.prefix(playChunkBytes)
            pendingPlay.removeFirst(playChunkBytes)
            enqueue(Data(chunk))
        }
    }

    /// 尾块不足一整块、且一段时间没有新数据：也播掉，别吞句尾。
    /// 间隔比服务端最慢出块间隔（M2 ~300 ms）长，避免把正在攒的料截成碎片。
    private func scheduleFlushTimer() {
        playFlushTimer?.invalidate()
        playFlushTimer = Timer.scheduledTimer(withTimeInterval: 0.5,
                                              repeats: false) { [weak self] _ in
            guard let self, !self.pendingPlay.isEmpty else { return }
            self.buffering = false
            let rest = self.pendingPlay
            self.pendingPlay.removeAll()
            self.enqueue(rest)
            self.buffering = true
        }
    }

    private func enqueue(_ data: Data) {
        guard isRunning, data.count >= 2 else { return }

        // 字节数不是偶数时最后一个字节无处安放，丢掉而不是让 vDSP 读越界
        let n = data.count / 2
        guard n > 0,
              let buf = AVAudioPCMBuffer(pcmFormat: playFormat,
                                         frameCapacity: AVAudioFrameCount(n)) else { return }
        buf.frameLength = AVAudioFrameCount(n)

        data.withUnsafeBytes { raw in
            guard let i16 = raw.baseAddress?.assumingMemoryBound(to: Int16.self) else { return }
            guard let out = buf.floatChannelData?[0] else { return }
            // vDSP 一次转完，比逐样本循环快得多（48k 流式播放时这个循环很显眼）
            var scale: Float = 1.0 / 32768.0
            vDSP_vflt16(i16, 1, out, 1, vDSP_Length(n))
            vDSP_vsmul(out, 1, &scale, out, 1, vDSP_Length(n))
        }

        if let ch = buf.floatChannelData?[0] {
            onSpeakerLevel?(Self.rms(ch, n))
        }
        queued += 1
        updatePlaybackBusy()
        player.scheduleBuffer(buf) { [weak self] in
            DispatchQueue.main.async {
                guard let self else { return }
                self.queued -= 1
                self.updatePlaybackBusy()
                // 队列见底 = 服务端没跟上。回到攒料状态，下一次攒够 preroll
                // 再续播，而不是每来一块播一块地断续。
                if self.queued == 0 && self.pendingPlay.count < self.prerollBytes {
                    self.buffering = true
                }
            }
        }
    }

    private func rebuildPlayback(sampleRate: Double) {
        playFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                   sampleRate: sampleRate, channels: 1,
                                   interleaved: false)!
        engine.disconnectNodeOutput(player)
        engine.connect(player, to: engine.mainMixerNode, format: playFormat)
        player.play()
    }

    /// 打断：立刻停掉正在播的内容并清空已排队的块。
    ///
    /// `player.stop()` 会把已 schedule 但未播的 buffer 一并丢弃——这正是
    /// 打断想要的语义。但**紧接着必须 `play()`**，否则后续到达的块不会有
    /// 任何输出（节点停在 stopped 状态，scheduleBuffer 只入队不播放）。
    func stopPlayback() {
        guard isRunning else { return }
        playFlushTimer?.invalidate()
        playFlushTimer = nil
        pendingPlay.removeAll()
        buffering = true
        queued = 0
        updatePlaybackBusy()
        player.stop()
        player.play()
    }

    // MARK: - 工具

    private static func rms(_ p: UnsafePointer<Int16>, _ n: Int) -> Float {
        guard n > 0 else { return 0 }
        var sum: Float = 0
        for i in 0..<n {
            let s = Float(p[i]) / 32768.0
            sum += s * s
        }
        return sqrt(sum / Float(n))
    }

    private static func rms(_ p: UnsafePointer<Float>, _ n: Int) -> Float {
        guard n > 0 else { return 0 }
        var sum: Float = 0
        for i in 0..<n { sum += p[i] * p[i] }
        return sqrt(sum / Float(n))
    }

    enum AudioError: LocalizedError {
        case noInputDevice
        case converterUnavailable
        case outputUnavailable

        var errorDescription: String? {
            switch self {
            case .noInputDevice:
                return "没有检测到麦克风。请到「系统设置 › 声音 › 输入」中检查。"
            case .converterUnavailable:
                return "无法创建音频转换器（硬件采样率可能为 0）。"
            case .outputUnavailable:
                return "音频输出设备暂时不可用，请稍后重新连接。"
            }
        }
    }
}
