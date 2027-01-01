import SwiftUI
import AppKit

struct VoxWeftApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    @StateObject private var session = Session()

    var body: some Scene {
        WindowGroup("VoxWeft") {
            ContentView().environmentObject(session)
                .frame(minWidth: 720, minHeight: 488)
                // The neon dashboard only reads on a dark ground, and the
                // semantic text colours have to follow it.
                .preferredColorScheme(.dark)
                .onAppear { session.startBackendIfNeeded() }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1100, height: 760)
        .windowResizability(.contentMinSize)
    }
}

/// Starts the local backend off the main thread, and tears it down
/// synchronously on quit so the model memory is released.
/// 让退出回调能找到当前会话，退出前写完录音记录。
@MainActor
enum SessionRegistry {
    static weak var current: Session?
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated { SessionRegistry.current?.finishRecordingNow() }
        Backend.stopSync(timeout: 10)
    }
}

// No SwiftUI `Button` anywhere in this app: on macOS 26 + Swift 6.3 a plain
// Button click aborts inside _ButtonGesture (DEVLOG §7.2). Taps and holds go
// through gestures instead.
private struct Tappable: ViewModifier {
    let action: () -> Void
    func body(content: Content) -> some View {
        content.contentShape(Rectangle()).onTapGesture(perform: action)
    }
}

extension View {
    func tappable(_ action: @escaping () -> Void) -> some View { modifier(Tappable(action: action)) }
}

// MARK: - responsive metrics

/// Every size is interpolated between a minimum and a maximum from the window's
/// available width and height. Beyond the ends of the range it stops growing.
struct UILayout: Equatable {
    var width: CGFloat = 1100
    var height: CGFloat = 760

    init(width: CGFloat = 1100, height: CGFloat = 760) {
        self.width = width
        self.height = height
    }
    init(_ size: CGSize) { width = size.width; height = size.height }

    private func clamp(_ x: CGFloat) -> CGFloat { min(1, max(0, x)) }
    var wf: CGFloat { clamp((width - 720) / (1450 - 720)) }
    var hf: CGFloat { clamp((height - 520) / (1000 - 520)) }
    /// The tighter dimension wins, with a little influence from the other.
    var level: CGFloat { min(wf, hf) * 0.75 + (wf + hf) / 2 * 0.25 }

    func v(_ lo: CGFloat, _ hi: CGFloat) -> CGFloat { lo + (hi - lo) * level }
    func vw(_ lo: CGFloat, _ hi: CGFloat) -> CGFloat { lo + (hi - lo) * wf }
    func vh(_ lo: CGFloat, _ hi: CGFloat) -> CGFloat { lo + (hi - lo) * hf }

    /// Scales a previously fixed font or spacing value.
    func font(_ base: CGFloat) -> CGFloat {
        let factor = v(0.84, 1.0)
        return max(min(base, 10), (base * factor * 2).rounded() / 2)
    }
    func space(_ base: CGFloat) -> CGFloat { (base * v(0.55, 0.95) * 2).rounded() / 2 }

    var narrow: Bool { width < 980 }
    var short: Bool { height < 600 }
    var compactPipeline: Bool { height < 700 }
    var pad: CGFloat { vw(12, 20) }
    var sidebarWidth: CGFloat { vw(316, 340) }

    }

private struct UILayoutKey: EnvironmentKey {
    static let defaultValue = UILayout()
}

extension EnvironmentValues {
    var ui: UILayout {
        get { self[UILayoutKey.self] }
        set { self[UILayoutKey.self] = newValue }
    }
}

// MARK: - palette — speed reads as teal on near-black, everything glows

enum Palette {
    static let warp = Color(red: 0.31, green: 0.84, blue: 1.00)      // #4FD6FF  source side
    static let weft = Color(red: 0.16, green: 0.96, blue: 0.76)      // #29F5C2  interpreter side
    static let spring = Color(red: 0.55, green: 0.99, blue: 0.55)    // #8CFD8C  TTS node
    static let ink = Color(red: 0.02, green: 0.05, blue: 0.06)
    static let paper = Color(red: 0.027, green: 0.055, blue: 0.063)  // #070E10
    static let panel = Color(red: 0.016, green: 0.035, blue: 0.043)
    static let card = Color(red: 0.16, green: 0.96, blue: 0.76).opacity(0.045)
    static let hair = Color(red: 0.16, green: 0.96, blue: 0.76).opacity(0.14)
}

/// Layered blur behind a shape — one glow helper so the look stays consistent.
extension View {
    func glow(_ color: Color, radius: CGFloat = 12, opacity: Double = 0.55) -> some View {
        self
            .shadow(color: color.opacity(opacity), radius: radius * 0.4)
            .shadow(color: color.opacity(opacity * 0.6), radius: radius)
            .shadow(color: color.opacity(opacity * 0.3), radius: radius * 2)
    }
}

struct Pill: View {
    let text: String
    var tint: Color = .secondary
    var filled = false
    var mono = false
    var truncatable = false
    @Environment(\.ui) private var ui

    var body: some View {
        Text(text)
            .font(.system(size: ui.v(10.5, 12), weight: .medium, design: mono ? .monospaced : .default))
            .lineLimit(1)
            .truncationMode(.tail)
            .allowsTightening(true)
            .padding(.horizontal, ui.v(7, 10)).padding(.vertical, ui.v(3, 5))
            .background(
                Capsule().fill(filled ? tint.opacity(0.18) : Palette.card)
                    .overlay(Capsule().stroke(filled ? tint.opacity(0.5) : Palette.hair, lineWidth: 1))
            )
            .foregroundStyle(filled ? tint : .secondary)
            .clipShape(Capsule())
            .fixedSize(horizontal: !truncatable, vertical: true)
            .glow(filled ? tint : .clear, radius: 8, opacity: filled ? 0.4 : 0)
    }
}

struct Logo: View {
    var size: CGFloat = 28
    var body: some View {
        Group {
            if let img = Self.image { Image(nsImage: img).resizable().interpolation(.high) }
            else { RoundedRectangle(cornerRadius: size * 0.22).fill(Palette.ink) }
        }
        .frame(width: size, height: size)
        .clipShape(RoundedRectangle(cornerRadius: size * 0.22))
    }
    static let image: NSImage? = {
        for name in ["logo@2x", "logo"] {
            if let u = Bundle.main.url(forResource: name, withExtension: "png"), let i = NSImage(contentsOf: u) { return i }
            if let exe = Bundle.main.executableURL {
                let u = exe.deletingLastPathComponent().appendingPathComponent("../Resources/\(name).png").standardized
                if let i = NSImage(contentsOf: u) { return i }
            }
        }
        return nil
    }()
}

// MARK: - pipeline dashboard

/// ASR → LLM → TTS with the working node breathing. The stage comes straight
/// off the session, so what glows is what the machine is doing right now —
/// that is the whole point of showing it during a demo.
struct PipelineDashboard: View {
    let stage: Session.Stage
    let connected: Bool
    @Environment(\.ui) private var ui


    private struct Node {
        let label: String
        let sub: String
        let stage: Session.Stage
        let tint: Color
    }

    private let nodes = [
        Node(label: "语音识别", sub: "听写", stage: .asr, tint: Palette.warp),
        Node(label: "大模型", sub: "翻译", stage: .llm, tint: Palette.weft),
        Node(label: "语音合成", sub: "播报", stage: .tts, tint: Palette.spring),
    ]

    var body: some View {
        // 30 fps is plenty for a breath and leaves the GPU to the models.
        TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { ctx in
            let t = ctx.date.timeIntervalSinceReferenceDate
            let breath = 0.5 + 0.5 * sin(t * 3.0)           // ~2 s in and out
            let standby = 0.5 + 0.5 * sin(t * 0.9)          // slow idle shimmer

            VStack(spacing: ui.vh(3, 6)) {
                HStack(spacing: 0) {
                    ForEach(Array(nodes.enumerated()), id: \.offset) { i, n in
                        if i > 0 {
                            connector(lit: stage > nodes[i - 1].stage,
                                      flowing: stage == n.stage, t: t, tint: n.tint)
                        }
                        node(n, breath: breath, standby: standby)
                    }
                }
                if !ui.compactPipeline {
                Text("本地推理")
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .kerning(3.6)
                    .foregroundStyle(Palette.weft.opacity(connected ? 0.8 : 0.35))
                    .glow(connected ? Palette.weft : .clear, radius: 7, opacity: 0.45)
            }
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, ui.compactPipeline ? 5 : ui.vh(6, 11))
            .background(dashboardGround(glow: standby))
        }
    }

    private func dashboardGround(glow: Double) -> some View {
        ZStack {
            Palette.panel
            RadialGradient(colors: [Palette.weft.opacity(0.10 + 0.05 * glow), .clear],
                           center: .center, startRadius: 1, endRadius: 420)
        }
        .ignoresSafeArea(edges: .horizontal)
    }

    private func node(_ n: Node, breath: Double, standby: Double) -> some View {
        let active = stage == n.stage
        let done = stage > n.stage
        let lit = active || done
        let pulse = active ? breath : (connected && stage <= .listening ? standby * 0.35 : 0)

                let nodeLayout = ui.compactPipeline
            ? AnyLayout(HStackLayout(spacing: 5))
            : AnyLayout(VStackLayout(spacing: 1))
        return nodeLayout {
            Text(n.label)
                .font(.system(size: ui.compactPipeline ? 11 : ui.v(12, 15), weight: .bold, design: .rounded))
                .kerning(ui.compactPipeline ? 0.5 : 1)
                .lineLimit(1)
            if !ui.compactPipeline {
                Text(n.sub)
                    .font(.system(size: 9, weight: .medium, design: .monospaced)).kerning(0.8)
                    .opacity(0.8)
                    .lineLimit(1)
            }
        }
        .foregroundStyle(lit ? n.tint : n.tint.opacity(0.3 + 0.25 * pulse))
        .frame(width: ui.compactPipeline ? ui.vw(82, 100) : ui.vw(88, 116), height: ui.compactPipeline ? 23 : ui.vh(32, 46))
        .background(
            RoundedRectangle(cornerRadius: 15, style: .continuous)
                .fill(n.tint.opacity(lit ? 0.09 + 0.10 * pulse : 0.025 + 0.02 * pulse))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 15, style: .continuous)
                .stroke(lit ? n.tint.opacity(0.4 + 0.5 * pulse)
                            : n.tint.opacity(0.14 + 0.12 * pulse),
                        lineWidth: active ? 1.6 : 1)
        )
        .glow(lit ? n.tint : .clear,
              radius: active ? 11 + 13 * pulse : (done ? 7 : 0),
              opacity: active ? 0.45 + 0.35 * pulse : (done ? 0.25 : 0))
        .scaleEffect(1 + 0.025 * (active ? breath : 0))
    }

    /// The dot rides the wire into whichever node is currently working.
    private func connector(lit: Bool, flowing: Bool, t: Double, tint: Color) -> some View {
        let w: CGFloat = ui.compactPipeline ? ui.vw(20, 30) : ui.vw(26, 48)
        let p = CGFloat((t * 0.85).truncatingRemainder(dividingBy: 1.0))
        return ZStack(alignment: .leading) {
            Capsule()
                .fill(lit ? tint.opacity(0.4) : Palette.hair)
                .frame(height: 2)
                .glow(lit ? tint : .clear, radius: 5, opacity: 0.4)
            if flowing {
                Circle().fill(tint).frame(width: 5, height: 5)
                    .glow(tint, radius: 7, opacity: 0.9)
                    .offset(x: (w - 5) * p)
            }
        }
        .frame(width: w, height: 6)
    }
}

// MARK: - root

struct ContentView: View {
    var body: some View {
        GeometryReader { geo in
            ResponsiveContentView()
                .environment(\.ui, UILayout(geo.size))
                .frame(width: geo.size.width, height: geo.size.height)
        }
        .background(Palette.paper)
    }
}

struct ResponsiveContentView: View {
    @EnvironmentObject var s: Session
    @Environment(\.ui) private var ui

    /// Settings live in a right-hand panel that can be hidden; remembered across launches.
    @AppStorage("layout.showSettings") private var showSettings = true
    /// On narrow windows the settings panel is collapsed and opens as an overlay.
    @State private var overlaySettings = false

    private var settingsVisible: Bool { ui.narrow ? overlaySettings : showSettings }

    private func toggleSettings() {
        withAnimation(.easeInOut(duration: 0.2)) {
            if ui.narrow { overlaySettings.toggle() } else { showSettings.toggle() }
        }
    }
    private func closeSettings() {
        withAnimation(.easeInOut(duration: 0.2)) {
            if ui.narrow { overlaySettings = false } else { showSettings = false }
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider().overlay(Palette.hair)
            modeBar
            Divider().overlay(Palette.hair)
            if !ui.short {
                PipelineDashboard(stage: s.stage, connected: s.connected)
                Divider().overlay(Palette.hair)
            }
            HStack(spacing: 0) {
                VStack(spacing: 0) {
                    transcript
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .clipped()
                    Divider().overlay(Palette.hair)
                    talkDock
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                if !ui.narrow && showSettings {
                    Divider().overlay(Palette.hair)
                    settingsPanel.frame(width: ui.sidebarWidth)
                        .transition(.move(edge: .trailing).combined(with: .opacity))
                }
            }
        }
        .frame(width: ui.width, height: ui.height, alignment: .top)
        .overlay(alignment: .trailing) {
            if ui.narrow && overlaySettings {
                ZStack(alignment: .trailing) {
                    Color.black.opacity(0.45)
                        .contentShape(Rectangle())
                        .onTapGesture { closeSettings() }
                    settingsPanel
                        .frame(width: min(340, ui.width - 40))
                        .frame(maxHeight: .infinity)
                        .background(Palette.paper)
                        .overlay(alignment: .leading) {
                            Rectangle().fill(Palette.hair).frame(width: 1)
                        }
                        .shadow(color: .black.opacity(0.4), radius: 16)
                        .transition(.move(edge: .trailing).combined(with: .opacity))
                }
            }
        }
        .onChange(of: ui.narrow) { _, _ in overlaySettings = false }
        .background(
            ZStack {
                Palette.paper
                RadialGradient(colors: [Palette.weft.opacity(0.06), .clear],
                               center: .top, startRadius: 40, endRadius: 720)
            }
        )
    }

    // MARK: header

    private var header: some View {
        HStack(spacing: ui.vw(8, 14)) {
            Logo(size: ui.v(20, 28))
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text("VoxWeft").font(.system(size: ui.v(15, 18), weight: .semibold)).kerning(0.3)
                    .lineLimit(1).fixedSize()
                if !ui.narrow {
                    Text("本地同声传译")
                        .font(.system(size: ui.font(11))).foregroundStyle(.secondary)
                        .lineLimit(1).fixedSize()
                }
            }
            Spacer(minLength: 8)
            HStack(spacing: 6) {
                Circle().fill(backendTint)
                    .frame(width: 7, height: 7)
                    .glow(backendTint, radius: 7, opacity: 0.8)
                Text(backendLabel)
                    .font(.system(size: ui.font(12))).foregroundStyle(.secondary)
                    .lineLimit(1).truncationMode(.middle)
            }
            Pill(text: connectLabel, tint: connectTint, filled: !s.connected)
                .tappable { connectTapped() }
            HStack(spacing: 5) {
                Image(systemName: "slider.horizontal.3").font(.system(size: ui.font(12), weight: .semibold))
                Text(settingsVisible ? "隐藏设置" : "设置").font(.system(size: ui.v(10.5, 12), weight: .medium))
                    .lineLimit(1)
            }
            .fixedSize()
            .foregroundStyle(settingsVisible ? Palette.weft : .secondary)
            .padding(.horizontal, ui.v(7, 10)).padding(.vertical, ui.v(3, 5))
            .background(Capsule().fill(settingsVisible ? Palette.weft.opacity(0.14) : Palette.card)
                .overlay(Capsule().stroke(settingsVisible ? Palette.weft.opacity(0.45) : Palette.hair, lineWidth: 1)))
            .tappable { toggleSettings() }
            .help(settingsVisible ? "收起设置" : "打开设置")
        }
        .padding(.horizontal, ui.pad).padding(.vertical, ui.vh(6, 10))
    }

    private var backendTint: Color {
        switch s.runtimeStatus {
        case .starting: return Color.orange
        case .ready: return s.connected ? Palette.weft : Palette.warp
        case .error: return Color.red
        }
    }

    private var backendLabel: String {
        switch s.runtimeStatus {
        case .starting:
            return s.runtimeMessage.isEmpty ? "启动中" : "启动中 · \(s.runtimeMessage)"
        case .ready:
            return s.connected ? "本地模型 · 已连接" : "已就绪"
        case .error:
            return s.runtimeMessage.isEmpty ? "出错" : "出错 · \(s.runtimeMessage)"
        }
    }

    private var connectLabel: String {
        if s.connected { return "断开" }
        switch s.runtimeStatus {
        case .starting: return "启动中…"
        case .error: return "重试"
        case .ready: return "连接"
        }
    }

    private var connectTint: Color {
        s.runtimeStatus == .error ? Color.red : Palette.warp
    }

    private func connectTapped() {
        if s.connected { s.disconnect(); return }
        switch s.runtimeStatus {
        case .starting: return
        case .error: s.startBackendIfNeeded(force: true)
        case .ready: s.connect()
        }
    }


    // MARK: mode bar — the three modes as one segmented control

    private var currentModeKey: String { s.mode == "agent" ? "agent" : (s.autoBilingual ? "auto" : "interpreter") }

    private var modeBar: some View {
        HStack(spacing: ui.vw(10, 16)) {
            ViewThatFits(in: .horizontal) {
                modeControl(showIcons: true)
                modeControl(showIcons: false)
            }
            if !ui.narrow {
                Text(modeHint)
                    .font(.system(size: ui.font(12))).foregroundStyle(.secondary)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            if ui.narrow || ui.short {
                // Keep the pipeline status visible when the diagram itself is hidden.
                if ui.short {
                    HStack(spacing: 5) {
                        Circle().fill(s.connected ? Palette.weft : Color.secondary).frame(width: 6, height: 6)
                        Text(stageLabel).font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(1)
                    }
                    .fixedSize()
                } else {
                    Image(systemName: "info.circle")
                        .font(.system(size: 12)).foregroundStyle(.secondary)
                        .help(modeHint)
                }
            }
        }
        .padding(.horizontal, ui.pad).padding(.vertical, ui.vh(5, 9))
    }

    private var stageLabel: String {
        switch s.stage {
        case .asr: return "正在识别"
        case .llm: return "正在翻译"
        case .tts: return "正在播报"
        default: return s.connected ? "本地推理 · 已就绪" : "未连接"
        }
    }

    private func modeControl(showIcons: Bool) -> some View {
        HStack(spacing: 3) {
            modeSegment("自动互译", key: "auto", icon: "arrow.left.arrow.right", showIcon: showIcons) {
                s.autoBilingual = true; if s.mode == "agent" { s.mode = "interpreter" }; s.turns.removeAll()
            }
            modeSegment("同声传译", key: "interpreter", icon: "waveform", showIcon: showIcons) {
                s.autoBilingual = false; s.mode = "interpreter"; s.turns.removeAll()
            }
            modeSegment("对话互译", key: "agent", icon: "bubble.left.and.bubble.right", showIcon: showIcons) {
                s.autoBilingual = false; s.mode = "agent"; s.turns.removeAll()
            }
        }
        .padding(3)
        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Palette.panel.opacity(0.8))
            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).stroke(Palette.hair, lineWidth: 1)))
        .help(modeHint)
    }

    private var modeHint: String {
        switch currentModeKey {
        case "auto":
            let a = L10n.languageName(s.autoLangA), b = L10n.languageName(s.autoLangB)
            return "自动判断每句话是\(a)还是\(b)：说\(a) → 翻译成\(b)；说\(b) → 翻译成\(a)。"
        case "agent": return "对话互译：按所选语言方向进行对话式翻译。"
        default: return "同声传译：按所选语言方向，把源语言翻译成目标语言。"
        }
    }

    private func modeSegment(_ title: String, key: String, icon: String, showIcon: Bool, action: @escaping () -> Void) -> some View {
        let on = currentModeKey == key
        let tint: Color = key == "auto" ? Palette.spring : (key == "agent" ? Palette.weft : Palette.warp)
        return HStack(spacing: 5) {
            if showIcon {
                Image(systemName: icon).font(.system(size: ui.v(10, 12), weight: .semibold))
            }
            Text(title).font(.system(size: ui.v(12, 14), weight: on ? .semibold : .medium))
                .lineLimit(1)
        }
        .fixedSize(horizontal: true, vertical: false)
        .foregroundStyle(on ? Palette.ink : Color.secondary)
        .frame(width: showIcon ? ui.vw(100, 124) : ui.vw(80, 100), height: ui.v(25, 32))
        .background(
            RoundedRectangle(cornerRadius: 7, style: .continuous)
                .fill(on ? LinearGradient(colors: [tint, tint.opacity(0.8)], startPoint: .top, endPoint: .bottom)
                         : LinearGradient(colors: [Color.clear, Color.clear], startPoint: .top, endPoint: .bottom))
        )
        .glow(on ? tint : .clear, radius: 8, opacity: on ? 0.35 : 0)
        .contentShape(Rectangle())
        .tappable { if !on { action() } }
        .animation(.easeOut(duration: 0.15), value: on)
    }

    // MARK: transcript — one card per turn: source line, translation line, timing ribbon

    private var mainWidth: CGFloat {
        (!ui.narrow && showSettings) ? ui.width - ui.sidebarWidth - 1 : ui.width
    }

    private var transcript: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Text("对话记录").font(.system(size: ui.font(13), weight: .semibold)).foregroundStyle(.secondary)
                    .lineLimit(1)
                if !s.turns.isEmpty {
                    Text("\(s.turns.count) 句").font(.system(size: ui.font(11), design: .monospaced)).foregroundStyle(.tertiary)
                        .lineLimit(1)
                }
                Spacer()
                HStack(spacing: 12) {
                    legendDot(Palette.warp, "原文")
                    legendDot(Palette.weft, "译文")
                }
            }
            .padding(.horizontal, ui.pad + 2).padding(.top, ui.vh(6, 12)).padding(.bottom, 1)
            TranscriptAutoScroll(turns: s.turns, horizontalPadding: ui.pad,
                                 verticalPadding: ui.vh(6, 12), spacing: ui.v(8, 12)) {
                if s.turns.isEmpty { emptyState.padding(.top, ui.vh(12, 40)) }
                ForEach(s.turns) { t in
                    TurnCard(turn: t,
                             src: s.effectiveMode == "auto" ? s.autoLangA : s.srcLang,
                             tgt: s.effectiveMode == "auto" ? s.autoLangB : s.tgtLang,
                             auto: s.effectiveMode == "auto")
                        .id(t.id)
                }
            }
        }
    }

    private func legendDot(_ c: Color, _ t: String) -> some View {
        HStack(spacing: 5) {
            Circle().fill(c).frame(width: 6, height: 6)
            Text(t).font(.system(size: ui.font(11))).foregroundStyle(.tertiary).lineLimit(1)
        }
        .fixedSize()
    }

    private var emptyState: some View {
        VStack(spacing: ui.vh(6, 12)) {
            Logo(size: ui.v(32, 56)).opacity(0.9)
            Text(s.usesToggle ? "点击「开始互译」开始持续聆听，或在设置里播放无需麦克风的示例介绍。" : "按住下方按钮说话，或在设置里播放无需麦克风的示例介绍。")
                .font(.system(size: ui.v(12, 14))).foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
            Text("说话时会自动分句，每一句都在本机完成识别、翻译和播报。")
                .font(.system(size: ui.font(12))).foregroundStyle(.tertiary)
                .multilineTextAlignment(.center).frame(maxWidth: 460)
        }
        .frame(maxWidth: .infinity)
    }

    // MARK: talk dock — push-to-talk in the centre, typed input underneath

    private var talkDock: some View {
        let available = max(0, mainWidth - ui.pad * 2)
        let sideMin: CGFloat = 124
        let gap: CGFloat = ui.vw(8, 14)
        let desired = ui.vw(200, 330)
        // Keep both side columns equal so the talk button stays centred.
        let buttonWidth = max(170, min(desired, available - 2 * sideMin - 2 * gap))
        let sideWidth = max(0, (available - buttonWidth - 2 * gap) / 2)

        return VStack(spacing: ui.vh(6, 10)) {
            HStack(spacing: gap) {
                HStack(spacing: 6) {
                    Pill(text: "清空").tappable { s.turns.removeAll() }
                    Pill(text: "打断", tint: Palette.weft).tappable { s.interrupt() }
                    if s.usesToggle && sideWidth >= 176 {
                        Pill(text: "记录", tint: Palette.warp).tappable { s.openRecordsFolder() }
                            .help("在访达中打开 ~/Documents/VoxWeft记录")
                    }
                }
                .frame(width: sideWidth, alignment: .leading)

                if s.usesToggle {
                    ListenToggle(listening: s.continuous, enabled: s.connected && s.srcCanListen,
                                 width: buttonWidth, height: ui.vh(38, 52)) {
                        s.toggleContinuous()
                    }
                } else {
                    HoldToTalk(recording: s.recording, enabled: s.connected && s.srcCanListen,
                               down: s.pttDown, up: s.pttUp,
                               width: buttonWidth, height: ui.vh(38, 52))
                }

                ZStack(alignment: .trailing) {
                    Color.clear.frame(height: 1)
                    if sideWidth >= 132 {
                        VStack(alignment: .leading, spacing: ui.vh(4, 7)) {
                            Level(label: "输入", value: s.micLevel, tint: Palette.warp)
                            Level(label: "输出", value: s.speakerLevel, tint: Palette.weft)
                        }
                        .frame(width: min(sideWidth, 160))
                    }
                }
                .frame(width: sideWidth, alignment: .trailing)
            }
            if s.usesToggle, !s.savedRecordNote.isEmpty, !s.continuous {
                HStack(spacing: 8) {
                    Image(systemName: "checkmark.circle").font(.system(size: ui.font(11)))
                    Text(s.savedRecordNote).font(.system(size: ui.font(11))).lineLimit(1).truncationMode(.middle)
                    Text("在访达中显示").font(.system(size: ui.font(11), weight: .semibold)).underline()
                        .tappable { s.revealSavedRecord() }
                }
                .foregroundStyle(Palette.weft)
            }
            if s.usesToggle {
                Text(s.continuous ? "正在持续聆听，停顿后自动翻译 · 建议使用耳机，避免外放被再次收进去" : "点击开始后持续聆听，再点一次停止 · 建议使用耳机")
                    .font(.system(size: ui.font(11)))
                    .foregroundStyle(s.continuous ? Color.red.opacity(0.85) : Color.secondary.opacity(0.8))
                    .lineLimit(1).minimumScaleFactor(0.7)
            }
            HStack(spacing: 8) {
                Image(systemName: "keyboard").font(.system(size: ui.font(12))).foregroundStyle(.tertiary)
                TextField("输入文字翻译（回车发送）", text: $s.typedText)
                    .textFieldStyle(.plain).font(.system(size: ui.font(13)))
                    .disabled(!s.connected)
                    .onSubmit { s.sendText() }
                Pill(text: "翻译", tint: Palette.weft, filled: true).tappable { s.sendText() }
            }
            .padding(.horizontal, 10).padding(.vertical, ui.vh(4, 7))
            .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(Palette.panel.opacity(0.7))
                .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).stroke(Palette.hair, lineWidth: 1)))
            .frame(maxWidth: ui.vw(560, 760))
        }
        .padding(.horizontal, ui.pad).padding(.vertical, ui.vh(7, 13))
        .frame(maxWidth: .infinity)
        .background(Palette.panel.opacity(0.35))
    }

    // MARK: settings panel (collapsible)

    private var settingsPanel: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: ui.v(8, 12)) {
                HStack {
                    Text("设置").font(.system(size: ui.font(15), weight: .semibold))
                    Spacer()
                    Image(systemName: "sidebar.right").font(.system(size: ui.font(13))).foregroundStyle(.tertiary)
                        .tappable { closeSettings() }
                        .help("收起设置")
                }
                .padding(.bottom, 2)

                if s.effectiveMode != "auto" {
                    settingsCard("语言") {
                        HStack(spacing: 8) {
                            LanguagePicker(selection: $s.srcLang, role: .source)
                            Image(systemName: "arrow.right").foregroundStyle(Palette.weft).font(.system(size: ui.font(12), weight: .semibold))
                            LanguagePicker(selection: $s.tgtLang, role: .target)
                        }
                        capabilityNotes
                        if !s.routes.isEmpty {
                            Text(routeSummary).font(.system(size: ui.font(11), design: .monospaced))
                                .foregroundStyle(.tertiary).fixedSize(horizontal: false, vertical: true)
                        }
                    }
                } else {
                    settingsCard("语言") {
                        HStack(alignment: .bottom, spacing: 6) {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("语言A").font(.system(size: ui.font(11), weight: .semibold)).foregroundStyle(Palette.warp)
                                LanguagePicker(selection: $s.autoLangA, role: .pair, speechOnly: true, flexibleWidth: 84...150)
                            }
                            .frame(maxWidth: .infinity)
                            Image(systemName: "arrow.left.arrow.right")
                                .font(.system(size: ui.font(12), weight: .semibold))
                                .foregroundStyle(Palette.weft)
                                .frame(width: 28, height: 28)
                                .background(Circle().fill(Palette.card).overlay(Circle().stroke(Palette.hair, lineWidth: 1)))
                                .tappable { s.swapAutoPair() }
                                .help("交换语言A和语言B")
                                .padding(.bottom, 1)
                            VStack(alignment: .leading, spacing: 4) {
                                Text("语言B").font(.system(size: ui.font(11), weight: .semibold)).foregroundStyle(Palette.weft)
                                LanguagePicker(selection: $s.autoLangB, role: .pair, speechOnly: true, flexibleWidth: 84...150)
                            }
                            .frame(maxWidth: .infinity)
                        }
                        Text("自动判断每句话属于哪种语言，并翻译成另一种。")
                            .font(.system(size: ui.font(11))).foregroundStyle(.tertiary)
                            .fixedSize(horizontal: false, vertical: true)
                        autoPairNotes
                        if !s.routes.isEmpty {
                            Text(routeSummary).font(.system(size: ui.font(11), design: .monospaced))
                                .foregroundStyle(.tertiary).fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }

                settingsCard("语速") {
                    HStack(spacing: 8) {
                        Pill(text: "－").tappable { s.nudgeTTSSpeed(-Session.ttsSpeedStep) }
                        Slider(value: $s.ttsSpeed,
                               in: Session.ttsSpeedMin...Session.ttsSpeedMax,
                               step: Session.ttsSpeedStep)
                            .tint(Palette.weft)
                        Pill(text: "＋").tappable { s.nudgeTTSSpeed(Session.ttsSpeedStep) }
                        Text(String(format: "%.2f×", s.ttsSpeed))
                            .font(.system(size: ui.font(13), weight: .semibold, design: .monospaced))
                            .foregroundStyle(Palette.weft)
                            .frame(width: 50, alignment: .trailing)
                    }
                    HStack {
                        Text("慢 0.60×").font(.system(size: ui.font(10))).foregroundStyle(.tertiary)
                        Spacer()
                        Text("默认 0.85×").font(.system(size: ui.font(10))).foregroundStyle(.tertiary)
                            .tappable { s.ttsSpeed = Session.ttsSpeedDefault }
                            .help("点一下恢复默认 0.85×")
                        Spacer()
                        Text("快 1.20×").font(.system(size: ui.font(10))).foregroundStyle(.tertiary)
                    }
                    Text("调整翻译朗读的快慢，音调不变；从下一句开始生效，重启后保留。")
                        .font(.system(size: ui.font(11))).foregroundStyle(.tertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                settingsCard("音色") {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 6) {
                            ForEach(Session.VoiceMode.allCases) { mode in
                                voicePill(mode)
                            }
                        }
                        LazyVGrid(columns: [GridItem(.flexible(), alignment: .leading), GridItem(.flexible(), alignment: .leading)], spacing: 6) {
                            ForEach(Session.VoiceMode.allCases) { mode in
                                voicePill(mode)
                            }
                        }
                    }
                    if s.voiceMode == .custom {
                        Text(s.customVoiceImported ? "已导入：my_voice.wav" : "未导入录音（建议 5–10 秒安静清晰干声）")
                            .font(.system(size: ui.font(11))).foregroundStyle(s.customVoiceImported ? Color.secondary : Color.orange)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    HStack(spacing: 8) {
                        Pill(text: s.voiceImporting ? "正在导入…" : "导入录音…", tint: Palette.warp)
                            .tappable { if !s.voiceImporting { s.importCustomVoice() } }
                        if !s.voiceImportStatus.isEmpty && s.voiceMode != .custom {
                            Text(s.voiceImportStatus).font(.system(size: ui.font(11))).foregroundStyle(.secondary)
                                .lineLimit(2)
                        }
                    }
                    if s.voiceMode == .custom && !s.voiceImportStatus.isEmpty
                        && s.voiceImportStatus != "已导入：my_voice.wav" {
                        Text(s.voiceImportStatus).font(.system(size: ui.font(11))).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Text("切换后从下一句开始生效，重启后保留。")
                        .font(.system(size: ui.font(11))).foregroundStyle(.tertiary)
                }

                settingsCard("音量") {
                    Level(label: "输入", value: s.micLevel, tint: Palette.warp)
                    Level(label: "输出", value: s.speakerLevel, tint: Palette.weft)
                }

                settingsCard("免麦演示") {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 8) {
                            Pill(text: "▶︎  播放示例介绍 · \(L10n.languageName(s.srcLang))", tint: Palette.weft, filled: true)
                                .tappable { s.playIntro() }
                            Pill(text: "■  停止").tappable { s.stopIntro(); s.interrupt() }
                        }
                        VStack(alignment: .leading, spacing: 6) {
                            Pill(text: "▶︎  播放示例介绍 · \(L10n.languageName(s.srcLang))", tint: Palette.weft, filled: true, truncatable: true)
                                .tappable { s.playIntro() }
                            Pill(text: "■  停止").tappable { s.stopIntro(); s.interrupt() }
                        }
                    }
                    Text("每一句先用源语言朗读，再翻译成目标语言播报。")
                        .font(.system(size: ui.font(11))).foregroundStyle(.tertiary).fixedSize(horizontal: false, vertical: true)
                }

                settingsCard("录音记录") {
                    HStack(spacing: 8) {
                        Pill(text: s.autoSaveRecords ? "自动保存录音和记录：开" : "自动保存录音和记录：关",
                             tint: Palette.weft, filled: s.autoSaveRecords, truncatable: true)
                            .tappable { s.autoSaveRecords.toggle() }
                    }
                    HStack(spacing: 8) {
                        Pill(text: "记录", tint: Palette.warp).tappable { s.openRecordsFolder() }
                        Text("打开 ~/Documents/VoxWeft记录")
                            .font(.system(size: ui.font(11))).foregroundStyle(.tertiary)
                            .lineLimit(1).truncationMode(.middle)
                    }
                    Text("自动互译时，从「开始互译」到「停止」保存原声录音、译文朗读和双语记录。")
                        .font(.system(size: ui.font(11))).foregroundStyle(.tertiary)
                        .fixedSize(horizontal: false, vertical: true)
                    if !s.savedRecordNote.isEmpty {
                        Text(s.savedRecordNote + " · 在访达中显示")
                            .font(.system(size: ui.font(11))).foregroundStyle(Palette.weft)
                            .lineLimit(1).truncationMode(.middle)
                            .tappable { s.revealSavedRecord() }
                    }
                }

                settingsCard("服务器") {
                    TextField("ws://host:3100/ws/voice/v2", text: $s.serverURL)
                        .textFieldStyle(.roundedBorder).font(.system(size: ui.font(11), design: .monospaced))
                        .disabled(s.connected)
                    Text(s.connected ? "已连接时不可修改，先点右上角「断开」。" : "本机默认地址无需修改。")
                        .font(.system(size: ui.font(11))).foregroundStyle(.tertiary)
                }

                if !s.audioNote.isEmpty {
                    Label(s.audioNote, systemImage: "speaker.slash").font(.system(size: ui.font(11))).foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.horizontal, 4)
                }
                if !s.lastError.isEmpty {
                    Label(s.lastError, systemImage: "exclamationmark.triangle").font(.system(size: ui.font(11))).foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.horizontal, 4)
                }
            }
            .padding(ui.space(16))
        }
        .background(Palette.panel.opacity(0.45))
    }

    private func voicePill(_ mode: Session.VoiceMode) -> some View {
        Pill(text: mode.label, tint: Palette.weft, filled: s.voiceMode == mode)
            .tappable { s.voiceMode = mode }
    }

    private func settingsCard<C: View>(_ title: String, @ViewBuilder _ content: () -> C) -> some View {
        VStack(alignment: .leading, spacing: ui.v(6, 9)) {
            Text(title).font(.system(size: ui.font(12), weight: .semibold)).foregroundStyle(.secondary)
            content()
        }
        .padding(ui.space(12))
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Palette.card))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Palette.hair, lineWidth: 1))
    }

    @ViewBuilder
    private var autoPairNotes: some View {
        let langs = [s.autoLangA, s.autoLangB]
        VStack(alignment: .leading, spacing: 6) {
            ForEach(langs, id: \.self) { code in
                switch Languages.info(code)?.tts ?? .none {
                case .none:
                    Label("「\(L10n.languageName(code))」暂无可靠的朗读，翻译成\(L10n.languageName(code))时只显示译文。",
                          systemImage: "text.bubble")
                        .font(.system(size: ui.font(11))).foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                case .experimental:
                    Label("「\(L10n.languageName(code))」的朗读是实验性的，发音可能不准。",
                          systemImage: "exclamationmark.bubble")
                        .font(.system(size: ui.font(11))).foregroundStyle(.yellow)
                        .fixedSize(horizontal: false, vertical: true)
                case .full:
                    EmptyView()
                }
            }
        }
    }

    /// What the chosen pair can and cannot do, in plain words.
    @ViewBuilder
    private var capabilityNotes: some View {
        VStack(alignment: .leading, spacing: 6) {
            if !s.srcCanListen {
                Label("「\(L10n.languageName(s.srcLang))」暂不支持语音识别，请用下方文字框输入。",
                      systemImage: "keyboard")
                    .font(.system(size: ui.font(11))).foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }
            switch s.tgtSpeech {
            case .none:
                Label("「\(L10n.languageName(s.tgtLang))」暂无可靠的朗读，只显示译文。",
                      systemImage: "text.bubble")
                    .font(.system(size: ui.font(11))).foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            case .experimental:
                Label("「\(L10n.languageName(s.tgtLang))」的朗读是实验性的，发音可能不准。",
                      systemImage: "exclamationmark.bubble")
                    .font(.system(size: ui.font(11))).foregroundStyle(.yellow)
                    .fixedSize(horizontal: false, vertical: true)
            case .full:
                EmptyView()
            }
        }
    }

    /// "ASR=qwen3asr MT=llm" → readable one-liner
    private var routeSummary: String {
        var parts: [String] = []
        if s.routes.contains("ASR=none") { parts.append("识别 不可用") } else if s.routes.contains("ASR=whisper") { parts.append("识别 Whisper") } else if s.routes.contains("ASR=") { parts.append("识别 Qwen3") }
        if s.routes.contains("MT=llm") { parts.append("翻译 大模型 · 直出") } else if s.routes.contains("MT=nllb") { parts.append("翻译 专用模型") }
        if s.routes.contains("TTS=none") { parts.append("朗读 无") } else if s.routes.contains("TTS=exp") { parts.append("朗读 实验") }
        return parts.joined(separator: "   ")
    }
}

// MARK: - turn card

struct TurnCard: View {
    @Environment(\.ui) private var ui
    let turn: Session.Turn
    let src: String
    let tgt: String
    var auto = false

    /// In auto mode the direction changes per sentence, so read it off the script.
    private func isHan(_ t: String) -> Bool? {
        var han = false, latin = false
        for u in t.unicodeScalars {
            if (0x4E00...0x9FFF).contains(u.value) || (0x3400...0x4DBF).contains(u.value) { han = true }
            else if CharacterSet.letters.contains(u) && u.isASCII { latin = true }
        }
        if han { return true }
        if latin { return false }
        return nil
    }

    private var srcTag: String {
        if auto, let v = turn.srcLang { return L10n.languageName(v) }
        if auto, let h = isHan(turn.src) { return h ? L10n.languageName(src) : L10n.languageName(tgt) }
        return L10n.languageName(src)
    }
    private var tgtTag: String {
        if auto, let v = turn.tgtLang { return L10n.languageName(v) }
        if auto {
            if let h = isHan(turn.src) { return h ? L10n.languageName(tgt) : L10n.languageName(src) }
        }
        return L10n.languageName(tgt)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: ui.v(5, 9)) {
            line(role: "原文", tag: srcTag, text: turn.src.isEmpty ? "…" : turn.src, tint: Palette.warp, big: false)
            Rectangle().fill(Palette.hair).frame(height: 1).padding(.leading, labelWidth + labelGap)
            line(role: "译文", tag: tgtTag, text: turn.out.isEmpty ? " " : turn.out, tint: Palette.weft, big: true)
            if hasTiming { ribbon }
        }
        .padding(.horizontal, ui.vw(10, 16)).padding(.vertical, ui.vh(8, 13))
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Palette.card))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Palette.hair, lineWidth: 1))
    }

    private var labelWidth: CGFloat { ui.vw(72, 92) }
    private var labelGap: CGFloat { ui.vw(8, 12) }
    private var hasTiming: Bool {
        turn.asrMs != nil || turn.mtMs != nil || turn.firstAudioMs != nil || turn.textOnly
    }

    private func line(role: String, tag: String, text: String, tint: Color, big: Bool) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: labelGap) {
            HStack(spacing: 5) {
                Text(role)
                    .font(.system(size: ui.v(10, 12), weight: .bold))
                    .lineLimit(1).fixedSize()
                    .foregroundStyle(Palette.ink)
                    .padding(.horizontal, ui.v(4, 6)).padding(.vertical, 2)
                    .background(RoundedRectangle(cornerRadius: 5, style: .continuous).fill(tint.opacity(0.85)))
                Text(tag)
                    .font(.system(size: ui.v(10, 11), weight: .medium))
                    .lineLimit(1).minimumScaleFactor(0.7)
                    .foregroundStyle(tint)
            }
            .frame(width: labelWidth, alignment: .leading)
            Text(text)
                .font(.system(size: big ? ui.v(16, 21) : ui.v(13, 16), weight: big ? .medium : .regular))
                .lineSpacing(big ? ui.v(1, 3) : ui.v(1, 2))
                .foregroundStyle(big ? .primary : .secondary)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var ribbon: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 6) { timingPills; Spacer(minLength: 0) }
                .padding(.leading, labelWidth + labelGap)
            HStack(spacing: 6) { timingPills; Spacer(minLength: 0) }
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    if let a = turn.asrMs { Pill(text: "识别 \(a)", mono: true) }
                    if let m = turn.mtMs { Pill(text: "翻译 \(m)", mono: true) }
                }
                HStack(spacing: 6) {
                    if let f = turn.firstAudioMs {
                        Pill(text: "首包音频 \(f) ms", tint: Palette.spring, filled: true, mono: true)
                    }
                    if turn.textOnly { Pill(text: "仅文字 · 未朗读", tint: .orange, filled: true) }
                }
            }
        }
    }

    @ViewBuilder
    private var timingPills: some View {
        if let a = turn.asrMs { Pill(text: "识别 \(a)", mono: true) }
        if let m = turn.mtMs { Pill(text: "翻译 \(m)", mono: true) }
        if let f = turn.firstAudioMs {
            Pill(text: "首包音频 \(f) ms", tint: Palette.spring, filled: true, mono: true)
                .help("从语音合成收到文本时开始计时")
        }
        if turn.textOnly { Pill(text: "仅文字 · 未朗读", tint: .orange, filled: true) }
    }
}


/// 自动互译的连续聆听开关：点一下开始，一直听，再点一下停止。
struct ListenToggle: View {
    let listening: Bool
    let enabled: Bool
    var width: CGFloat = 260
    var height: CGFloat = 44
    let action: () -> Void
    @Environment(\.ui) private var ui
    @State private var pulse = false

    var body: some View {
        HStack(spacing: ui.v(6, 9)) {
            Image(systemName: listening ? "stop.fill" : "play.fill")
                .font(.system(size: ui.v(12, 15), weight: .semibold))
            Text(listening ? "停止" : "开始互译")
                .font(.system(size: ui.v(13, 16), weight: .semibold))
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            if listening {
                Circle().fill(Color.white).frame(width: 7, height: 7)
                    .opacity(pulse ? 1 : 0.25)
            }
        }
        .foregroundStyle(listening ? Color.white : Palette.ink)
        .frame(width: width, height: height)
        .contentShape(Rectangle())
        .background(
            RoundedRectangle(cornerRadius: ui.v(10, 15), style: .continuous)
                .fill(listening
                      ? LinearGradient(colors: [Color(red: 0.95, green: 0.22, blue: 0.28), Color(red: 0.80, green: 0.12, blue: 0.30)], startPoint: .leading, endPoint: .trailing)
                      : (enabled
                         ? LinearGradient(colors: [Palette.weft, Palette.warp], startPoint: .leading, endPoint: .trailing)
                         : LinearGradient(colors: [Color.gray.opacity(0.4), Color.gray.opacity(0.4)], startPoint: .leading, endPoint: .trailing)))
        )
        .overlay(
            RoundedRectangle(cornerRadius: ui.v(10, 15), style: .continuous)
                .stroke(listening ? Color.red.opacity(pulse ? 0.9 : 0.25) : Color.clear, lineWidth: 3)
                .scaleEffect(listening && pulse ? 1.04 : 1.0)
        )
        .glow(enabled ? (listening ? Color.red : Palette.weft) : .clear,
              radius: listening ? (pulse ? 22 : 10) : 14, opacity: listening ? 0.7 : 0.45)
        .animation(.easeInOut(duration: 0.8), value: pulse)
        .onAppear { pulse = true }
        .animation(listening ? .easeInOut(duration: 0.8).repeatForever(autoreverses: true) : .default, value: pulse)
        .tappable { if enabled || listening { action() } }
        .help(listening ? "停止持续聆听" : "开始持续聆听")
    }
}

// MARK: - controls

struct HoldToTalk: View {
    let recording: Bool
    let enabled: Bool
    let down: () -> Void
    let up: () -> Void
    var width: CGFloat = 260
    var height: CGFloat = 44
    @Environment(\.ui) private var ui

    var body: some View {
        HStack(spacing: ui.v(6, 9)) {
            Image(systemName: recording ? "waveform" : "mic.fill").font(.system(size: ui.v(13, 16), weight: .semibold))
            Text(recording ? "正在听 — 松开后翻译" : "按住说话")
                .font(.system(size: ui.v(13, 16), weight: .semibold))
                .lineLimit(1)
                .minimumScaleFactor(0.75)
        }
        .foregroundStyle(Palette.ink)
        .frame(width: width, height: height)
        .contentShape(Rectangle())
        .background(
            RoundedRectangle(cornerRadius: ui.v(10, 15), style: .continuous)
                .fill(recording
                      ? LinearGradient(colors: [Palette.spring, Palette.weft], startPoint: .leading, endPoint: .trailing)
                      : (enabled
                         ? LinearGradient(colors: [Palette.weft, Palette.warp], startPoint: .leading, endPoint: .trailing)
                         : LinearGradient(colors: [Color.gray.opacity(0.4), Color.gray.opacity(0.4)], startPoint: .leading, endPoint: .trailing)))
        )
        .glow(enabled ? (recording ? Palette.spring : Palette.weft) : .clear,
              radius: recording ? 22 : 14, opacity: recording ? 0.75 : 0.45)
        .scaleEffect(recording ? 1.02 : 1.0)
        .animation(.easeOut(duration: 0.15), value: recording)
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { _ in if !recording && enabled { down() } }
                .onEnded { _ in up() }
        )
    }
}

private struct Level: View {
    let label: String
    let value: Float
    let tint: Color
    @Environment(\.ui) private var ui
    var body: some View {
        HStack(spacing: ui.v(5, 8)) {
            Text(label).font(.system(size: ui.font(10))).foregroundStyle(.tertiary)
                .lineLimit(1).fixedSize()
                .frame(width: 26, alignment: .leading)
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Capsule().fill(Palette.hair)
                    Capsule().fill(tint).frame(width: g.size.width * CGFloat(min(1, value * 6)))
                        .glow(tint, radius: 6, opacity: 0.6)
                        .animation(.linear(duration: 0.05), value: value)
                }
            }
            .frame(height: ui.v(4, 6))
        }
    }
}
