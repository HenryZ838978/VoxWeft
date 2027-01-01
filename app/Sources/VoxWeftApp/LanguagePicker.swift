import SwiftUI

enum PickerRole { case source, target, pair }

/// A searchable language chooser (102 Hy-MT3 languages). No SwiftUI Button:
/// taps go through gestures (see App.swift note).
struct LanguagePicker: View {
    @Binding var selection: String
    let role: PickerRole
    /// 自动互译语言对：只列出支持语音识别的语言。
    var speechOnly = false
    /// nil 使用固定宽度 124；否则在给定范围内伸缩。
    var flexibleWidth: ClosedRange<CGFloat>? = nil
    @State private var open = false
    @State private var query = ""

    var body: some View {
        HStack(spacing: 6) {
            Text(Languages.name(selection))
                .font(.system(size: 13, weight: .medium)).lineLimit(1)
            Spacer(minLength: 0)
            Image(systemName: "chevron.up.chevron.down").font(.system(size: 9)).foregroundStyle(.secondary)
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .frame(minWidth: flexibleWidth?.lowerBound, maxWidth: flexibleWidth == nil ? 124 : flexibleWidth?.upperBound)
        .frame(width: flexibleWidth == nil ? 124 : nil)
        .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Palette.card))
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Palette.hair, lineWidth: 1))
        .tappable { open.toggle() }
        .popover(isPresented: $open, arrowEdge: .bottom) { chooser }
    }

    // MARK: data

    private struct Section: Identifiable {
        let title: String
        let items: [LangInfo]
        var id: String { title }
    }

    private func usable(_ l: LangInfo) -> Bool {
        role == .target ? l.tts != .none : l.asr
    }

    private func matches(_ l: LangInfo, _ q: String) -> Bool {
        let s = q.lowercased().trimmingCharacters(in: .whitespaces)
        if s.isEmpty { return true }
        return l.zh.lowercased().contains(s) || l.en.lowercased().contains(s)
            || l.code.lowercased().contains(s)
            || (Languages.pinyin[l.code] ?? "").contains(s.replacingOccurrences(of: " ", with: ""))
    }

    private func byPinyin(_ a: LangInfo, _ b: LangInfo) -> Bool {
        (Languages.pinyin[a.code] ?? a.zh) < (Languages.pinyin[b.code] ?? b.zh)
    }

    private var sections: [Section] {
        let q = query.trimmingCharacters(in: .whitespaces)
        if !q.isEmpty {
            let hit = Languages.all.filter { matches($0, q) && (!speechOnly || $0.asr) }.sorted(by: byPinyin)
            return hit.isEmpty ? [] : [Section(title: "搜索结果", items: hit)]
        }
        let common = Languages.commonCodes.compactMap { Languages.info($0) }.filter { !speechOnly || $0.asr }
        let rest = Languages.all.filter { !Languages.commonCodes.contains($0.code) && (!speechOnly || $0.asr) }
        let good = rest.filter(usable).sorted(by: byPinyin)
        let textOnly = rest.filter { !usable($0) }.sorted(by: byPinyin)
        var out = [Section(title: "常用", items: common)]
        out.append(Section(title: role == .source ? "更多语言 · 可语音识别" : "更多语言 · 可朗读", items: good))
        out.append(Section(title: role == .source ? "仅文字输入（暂不支持语音识别）" : "仅显示译文（不朗读）", items: textOnly))
        return out.filter { !$0.items.isEmpty }
    }

    // MARK: popover

    private var chooser: some View {
        VStack(spacing: 0) {
            TextField("搜索：中文名 / 英文名 / 拼音 / 代码", text: $query)
                .textFieldStyle(.roundedBorder).padding(10)
            Divider()
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(sections) { sec in
                        Text(sec.title)
                            .font(.system(size: 10, weight: .semibold)).kerning(0.6)
                            .foregroundStyle(.tertiary)
                            .padding(.horizontal, 14).padding(.top, 12).padding(.bottom, 4)
                        ForEach(sec.items) { l in row(l) }
                    }
                    if sections.isEmpty {
                        Text("没有匹配的语言").font(.system(size: 12)).foregroundStyle(.secondary)
                            .padding(20)
                    }
                }
            }
        }
        .frame(width: 340, height: 460)
    }

    private func row(_ l: LangInfo) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "checkmark").font(.system(size: 10, weight: .bold))
                .foregroundStyle(Palette.weft).opacity(l.code == selection ? 1 : 0).frame(width: 12)
            Text(l.zh).font(.system(size: 13))
            Text(l.en).font(.system(size: 11)).foregroundStyle(.tertiary).lineLimit(1)
            Spacer(minLength: 4)
            badge(l)
        }
        .padding(.horizontal, 14).padding(.vertical, 6)
        .background(l.code == selection ? Palette.weft.opacity(0.10) : Color.clear)
        .contentShape(Rectangle())
        .onTapGesture {
            selection = l.code
            query = ""
            open = false
        }
    }

    @ViewBuilder
    private func badge(_ l: LangInfo) -> some View {
        switch role {
        case .source:
            if l.asr { tag("可识别", Palette.warp) } else { tag("仅文字", .orange) }
        case .pair:
            switch l.tts {
            case .full: tag("可识别 · 可朗读", Palette.weft)
            case .experimental: tag("可识别 · 朗读实验", .yellow)
            case .none: tag("可识别 · 译文仅文字", .orange)
            }
        case .target:
            switch l.tts {
            case .full: tag("可朗读", Palette.weft)
            case .experimental: tag("朗读·实验", .yellow)
            case .none: tag("仅文字", .orange)
            }
        }
    }

    private func tag(_ text: String, _ tint: Color) -> some View {
        Text(text).font(.system(size: 10, weight: .medium))
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(Capsule().fill(tint.opacity(0.15)))
            .foregroundStyle(tint)
    }
}
