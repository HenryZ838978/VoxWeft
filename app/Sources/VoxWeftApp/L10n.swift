import Foundation

/// User-visible Simplified Chinese strings. Protocol values (language codes,
/// mode identifiers, WebSocket message types) stay in English.
enum L10n {
    /// Display name for a Hy-MT3 language code (full table in LanguageTable.swift).
    static func languageName(_ code: String) -> String { Languages.name(code) }

    /// Turn a helper-script / backend log line into a short Chinese status.
    static func progress(_ raw: String) -> String {
        var s = raw.replacingOccurrences(of: "\u{001B}", with: "")
        if let r = s.range(of: "] ") { s = String(s[r.upperBound...]) }
        s = s.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.hasPrefix("ERROR: ") { s = String(s.dropFirst(7)) }

        let exact: [String: String] = [
            "ready": "已就绪",
            "LM Studio server already on 127.0.0.1:1234": "LM Studio 服务已在运行",
            "starting LM Studio server on port 1234": "正在启动 LM Studio 服务",
            "LM Studio server is up": "LM Studio 服务已启动",
            "hy-mt3 already loaded": "hy-mt3 已加载",
            "loading hy-mt3 (this may take 10-30 seconds)": "正在加载 hy-mt3（可能需要 10–30 秒）",
            "hy-mt3 loaded": "hy-mt3 已加载",
            "starting interpreter": "正在启动传译服务",
            "interpreter already running": "传译服务已在运行",
            "interpreter is ready": "传译服务已就绪",
            "backend script failed": "后端脚本失败",
            "backend timed out": "后端启动超时",
        ]
        if let hit = exact[s] { return hit }

        if s.contains("LM Studio CLI not found") { return "未找到 LM Studio 命令行工具" }
        if s.contains("LM Studio server did not start") { return "LM Studio 服务未能启动" }
        if s.contains("failed to load") { return "模型加载失败" }
        if s.contains("is not in lms ps after load") { return "加载后未找到模型" }
        if s.contains("interpreter failed to become ready") { return "传译服务未能就绪" }
        if s.contains("did not start") { return "未能启动" }
        if s.hasPrefix("missing ") { return "找不到脚本：\(s.dropFirst(8))" }
        if s.count > 80 { s = String(s.prefix(80)) + "…" }
        return s
    }
}
