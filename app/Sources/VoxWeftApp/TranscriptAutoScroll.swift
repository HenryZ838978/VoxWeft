import SwiftUI
import AppKit

/// 对话记录自动跟随最新内容；所有模式共用。
struct TranscriptAutoScroll<Content: View>: View {
    let turns: [Session.Turn]
    let horizontalPadding: CGFloat
    let verticalPadding: CGFloat
    let spacing: CGFloat
    let content: Content

    @State private var following = true
    @State private var tracker = TranscriptScrollTracker()

    init(turns: [Session.Turn], horizontalPadding: CGFloat, verticalPadding: CGFloat,
         spacing: CGFloat, @ViewBuilder content: () -> Content) {
        self.turns = turns
        self.horizontalPadding = horizontalPadding
        self.verticalPadding = verticalPadding
        self.spacing = spacing
        self.content = content()
    }

    private struct Item: Equatable {
        let id: UUID
        let src: String
        let out: String
        let hasTiming: Bool
    }
    private var signature: [Item] {
        turns.map {
            Item(id: $0.id, src: $0.src, out: $0.out,
                 hasTiming: $0.asrMs != nil || $0.mtMs != nil || $0.firstAudioMs != nil || $0.textOnly)
        }
    }

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: spacing) {
                    content
                }
                .padding(.horizontal, horizontalPadding)
                .padding(.vertical, verticalPadding)
                .background(TranscriptScrollProbe(tracker: tracker, onChange: { value in
                    if following != value { following = value }
                }, onLayout: {
                    scheduleScroll(proxy, animated: false)
                }))
            }
            .overlay(alignment: .bottomTrailing) {
                if !following && !turns.isEmpty {
                    Text("↓ 最新")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(Palette.weft)
                        .padding(.horizontal, 12).padding(.vertical, 6)
                        .background(Capsule().fill(Color(red: 0.035, green: 0.12, blue: 0.11)))
                        .overlay(Capsule().stroke(Palette.weft.opacity(0.5), lineWidth: 1))
                        .shadow(color: .black.opacity(0.35), radius: 6, y: 2)
                        .tappable {
                            tracker.resume()
                            following = true
                            scheduleScroll(proxy, animated: true)
                        }
                        .help("回到最新的对话，并恢复自动滚动")
                        .padding(.trailing, 18).padding(.bottom, 10)
                        .transition(.opacity)
                }
            }
            .onChange(of: signature) { _, newValue in
                if newValue.isEmpty {
                    tracker.latestID = nil
                    tracker.generation += 1
                    tracker.resume()
                    following = true
                    return
                }
                tracker.latestID = newValue.last?.id
                scheduleScroll(proxy, animated: true)
            }
        }
    }

    private func scheduleScroll(_ proxy: ScrollViewProxy, animated: Bool) {
        if let id = turns.last?.id { tracker.latestID = id }
        guard tracker.following, tracker.latestID != nil else { return }
        tracker.generation += 1
        let generation = tracker.generation
        // Wait for SwiftUI to lay out the new or expanded text.
        DispatchQueue.main.async {
            guard generation == tracker.generation, tracker.following,
                  let id = tracker.latestID else { return }
            if animated {
                withAnimation(.easeOut(duration: 0.25)) {
                    proxy.scrollTo(id, anchor: .bottom)
                }
            } else {
                proxy.scrollTo(id, anchor: .bottom)
            }
            // Lazy layout can refine estimated row heights after the first scroll.
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.32) {
                guard generation == tracker.generation, tracker.following else { return }
                tracker.revealBottomIfNeeded()
            }
        }
    }
}

@MainActor
final class TranscriptScrollTracker {
    var following = true
    var latestID: UUID?
    var generation = 0
    weak var scrollView: NSScrollView?
    var userUntil: TimeInterval = 0
    var lastOffset: CGFloat?
    var changed: ((Bool) -> Void)?
    var layoutChanged: (() -> Void)?

    private let pauseThreshold: CGFloat = 40
    private let resumeThreshold: CGFloat = 16

    func resume() {
        following = true
        userUntil = 0
        updateLastOffset()
    }

    private func setFollowing(_ value: Bool) {
        guard following != value else { return }
        following = value
        if !value { generation += 1 }
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.changed?(self.following)
        }
    }

    private func metrics() -> (offset: CGFloat, distance: CGFloat, maxOffset: CGFloat)? {
        guard let sv = scrollView, let doc = sv.documentView else { return nil }
        let clip = sv.contentView
        let visible = clip.bounds
        let docHeight = doc.bounds.height
        let height = visible.height
        let offset: CGFloat
        let distance: CGFloat
        if doc.isFlipped {
            offset = visible.minY - doc.bounds.minY
            distance = doc.bounds.maxY - visible.maxY
        } else {
            offset = doc.bounds.maxY - visible.maxY
            distance = visible.minY - doc.bounds.minY
        }
        return (offset, docHeight <= height ? 0 : distance, max(0, docHeight - height))
    }

    func updateLastOffset() {
        lastOffset = metrics()?.offset
    }

    func boundsChanged() {
        guard let m = metrics() else { return }
        let previous = lastOffset
        lastOffset = m.offset

        let userActive = ProcessInfo.processInfo.systemUptime < userUntil
        if userActive, let previous {
            if m.offset < previous - 0.5 && m.distance > pauseThreshold {
                setFollowing(false)
            } else if !following && m.distance <= resumeThreshold {
                setFollowing(true)
            }
        } else if !following {
            // Scrolling elsewhere (for example using the scroll bar) may also reach the bottom.
            if m.distance <= resumeThreshold, let previous, m.offset > previous + 0.5 {
                setFollowing(true)
            } else if m.maxOffset <= 1 {
                setFollowing(true)
            }
        }
    }

    func markUser() {
        userUntil = ProcessInfo.processInfo.systemUptime + 0.8
    }

    func revealBottomIfNeeded() {
        guard following, let sv = scrollView, let m = metrics(),
              let doc = sv.documentView else { return }
        // Include the small bottom padding below the last card.
        guard m.maxOffset > 0, m.distance > 1 else { return }
        let clip = sv.contentView
        var origin = clip.bounds.origin
        if doc.isFlipped {
            origin.y = doc.bounds.maxY - clip.bounds.height
        } else {
            origin.y = doc.bounds.minY
        }
        clip.scroll(to: origin)
        sv.reflectScrolledClipView(clip)
    }

    func contains(_ event: NSEvent) -> Bool {
        guard let sv = scrollView, let window = sv.window else { return false }
        let p: NSPoint
        if let ew = event.window {
            guard ew === window else { return false }
            p = sv.convert(event.locationInWindow, from: nil)
        } else {
            let wp = window.convertPoint(fromScreen: NSEvent.mouseLocation)
            p = sv.convert(wp, from: nil)
        }
        return sv.bounds.contains(p)
    }

    func isScroller(_ event: NSEvent) -> Bool {
        guard let sv = scrollView, event.window === sv.window,
              let scroller = sv.verticalScroller, !scroller.isHidden else { return false }
        let p = scroller.convert(event.locationInWindow, from: nil)
        return scroller.bounds.contains(p)
    }
}

private struct TranscriptScrollProbe: NSViewRepresentable {
    let tracker: TranscriptScrollTracker
    let onChange: (Bool) -> Void
    let onLayout: () -> Void

    func makeNSView(context: Context) -> ProbeView {
        let v = ProbeView()
        v.tracker = tracker
        tracker.changed = onChange
        return v
    }

    func updateNSView(_ nsView: ProbeView, context: Context) {
        nsView.tracker = tracker
        tracker.changed = onChange
        tracker.layoutChanged = onLayout
        DispatchQueue.main.async { [weak nsView] in nsView?.attach() }
    }

    static func dismantleNSView(_ nsView: ProbeView, coordinator: ()) {
        nsView.detach()
    }

    final class ProbeView: NSView {
        var tracker: TranscriptScrollTracker?
        private weak var attached: NSScrollView?
        private var observers: [NSObjectProtocol] = []
        private var monitor: Any?
        private var draggingScroller = false
        private var lastClipSize: NSSize = .zero

        override func hitTest(_ point: NSPoint) -> NSView? { nil }

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            if window == nil {
                detach()
            } else {
                attach()
            }
        }

        override func viewDidMoveToSuperview() {
            super.viewDidMoveToSuperview()
            if window != nil { attach() }
        }

        func attach() {
            guard let sv = enclosingScrollView else { return }
            tracker?.scrollView = sv
            if attached === sv { return }
            detach()
            attached = sv
            tracker?.scrollView = sv
            lastClipSize = sv.contentView.bounds.size
            tracker?.updateLastOffset()
            let clip = sv.contentView
            clip.postsBoundsChangedNotifications = true
            let nc = NotificationCenter.default
            observers.append(nc.addObserver(forName: NSView.boundsDidChangeNotification,
                                            object: clip, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self, let tracker = self.tracker else { return }
                    tracker.boundsChanged()
                    if let sv = self.attached {
                        let size = sv.contentView.bounds.size
                        if size != self.lastClipSize {
                            self.lastClipSize = size
                            if tracker.following && tracker.latestID != nil {
                                tracker.layoutChanged?()
                            }
                        }
                    }
                }
            })
            observers.append(nc.addObserver(forName: NSScrollView.willStartLiveScrollNotification,
                                            object: sv, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.tracker?.markUser() }
            })
            observers.append(nc.addObserver(forName: NSScrollView.didLiveScrollNotification,
                                            object: sv, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self, let tracker = self.tracker else { return }
                    tracker.markUser()
                }
            })
            monitor = NSEvent.addLocalMonitorForEvents(
                matching: [.scrollWheel, .leftMouseDown, .leftMouseDragged, .leftMouseUp, .keyDown]
            ) { [weak self] event in
                MainActor.assumeIsolated {
                    guard let self, let tracker = self.tracker else { return }
                    switch event.type {
                    case .scrollWheel:
                        if tracker.contains(event) { tracker.markUser() }
                    case .leftMouseDown:
                        if tracker.isScroller(event) {
                            self.draggingScroller = true
                            tracker.markUser()
                        }
                    case .leftMouseDragged:
                        if self.draggingScroller { tracker.markUser() }
                    case .leftMouseUp:
                        if self.draggingScroller {
                            self.draggingScroller = false
                            tracker.markUser()
                        }
                    case .keyDown:
                        // Page Up / Page Down / Home / End, but not while typing.
                        if event.window === self.attached?.window,
                           !(event.window?.firstResponder is NSText),
                           [116, 121, 115, 119].contains(event.keyCode) {
                            tracker.markUser()
                        }
                    default: break
                    }
                }
                return event
            }
        }

        func detach() {
            for o in observers { NotificationCenter.default.removeObserver(o) }
            observers.removeAll()
            if let monitor { NSEvent.removeMonitor(monitor) }
            monitor = nil
            attached = nil
        }
    }
}
