"""Hy-MT3's 102 languages — the single source of truth for VoxWeft.

Codes, English names and Chinese names are copied verbatim from the Hy-MT3
model card ("Supported Languages"). Everything else here is *capability*
metadata measured or taken from the upstream model cards:

  * ASR  — Qwen3-ASR-1.7B ships 30 languages; `ASR_LABEL` maps a Hy-MT3 code
           to the exact label Qwen3-ASR expects (yue→Cantonese, tl→Filipino…).
           Languages without a label have NO speech recognition (text input
           only) because Whisper is not installed.
  * TTS  — VoxCPM2 officially covers 30 languages + 9 Chinese dialects
           (Cantonese among them). Those are "full". Romanian / Persian /
           Hungarian were re-transcribed by Qwen3-ASR after synthesis
           (sim 0.85-0.96) and are offered as "experimental"; everything else
           is text-only unless VOXWEFT_TTS_BEST_EFFORT=1.

Internal codes: the 18 languages the runtime already knew keep their
FLORES-200 codes (zho_Hans, lao_Laoo, …) so nothing downstream changes; every
other language uses its Hy-MT3 code unchanged (yue, sw, ckb, kk-Cyrl, …).
Traditional Chinese (zh-TR) is the new internal code zho_Hant.
"""
from __future__ import annotations

import os

# (hy-mt3 code, English name, Chinese name) — 102 rows, model-card order.
HYMT3_LANGUAGES = [
    ('zh', 'Chinese', '中文'),
    ('it', 'Italian', '意大利语'),
    ('km', 'Khmer', '高棉语'),
    ('en', 'English', '英语'),
    ('de', 'German', '德语'),
    ('my', 'Burmese', '缅甸语'),
    ('fr', 'French', '法语'),
    ('vi', 'Vietnamese', '越南语'),
    ('fa', 'Persian', '波斯语'),
    ('pt', 'Portuguese', '葡萄牙语'),
    ('ms', 'Malay', '马来语'),
    ('gu', 'Gujarati', '古吉拉特语'),
    ('es', 'Spanish', '西班牙语'),
    ('id', 'Indonesian', '印尼语'),
    ('ur', 'Urdu', '乌尔都语'),
    ('ja', 'Japanese', '日语'),
    ('tl', 'Filipino', '菲律宾语'),
    ('te', 'Telugu', '泰卢固语'),
    ('tr', 'Turkish', '土耳其语'),
    ('hi', 'Hindi', '印地语'),
    ('mr', 'Marathi', '马拉地语'),
    ('ru', 'Russian', '俄语'),
    ('zh-TR', 'Traditional Chinese', '繁体中文'),
    ('he', 'Hebrew', '希伯来语'),
    ('ar', 'Arabic', '阿拉伯语'),
    ('pl', 'Polish', '波兰语'),
    ('bn', 'Bengali', '孟加拉语'),
    ('ko', 'Korean', '韩语'),
    ('cs', 'Czech', '捷克语'),
    ('ta', 'Tamil', '泰米尔语'),
    ('th', 'Thai', '泰语'),
    ('nl', 'Dutch', '荷兰语'),
    ('uk', 'Ukrainian', '乌克兰语'),
    ('bo', 'Tibetan', '藏语'),
    ('mn', 'Traditional Mongolian', '传统蒙古语'),
    ('yue', 'Cantonese', '粤语'),
    ('kk', 'Arabic Kazakh', '阿拉伯字母哈萨克语'),
    ('ug', 'Uyghur', '维吾尔语'),
    ('el', 'Greek', '希腊语'),
    ('cy', 'Welsh', '威尔士语'),
    ('si', 'Sinhala', '僧伽罗语'),
    ('ro', 'Romanian', '罗马尼亚语'),
    ('ca', 'Catalan', '加泰罗尼亚语'),
    ('pa', 'Punjabi', '旁遮普语'),
    ('hu', 'Hungarian', '匈牙利语'),
    ('gl', 'Galician', '加利西亚语'),
    ('sd', 'Sindhi', '信德语'),
    ('bg', 'Bulgarian', '保加利亚语'),
    ('eu', 'Basque', '巴斯克语'),
    ('as', 'Assamese', '阿萨姆语'),
    ('sr', 'Serbian', '塞尔维亚语'),
    ('af', 'Afrikaans', '南非荷兰语'),
    ('or', 'Odia', '奥里亚语'),
    ('hr', 'Croatian', '克罗地亚语'),
    ('lb', 'Luxembourgish', '卢森堡语'),
    ('kn', 'Kannada', '卡纳达语'),
    ('sk', 'Slovak', '斯洛伐克语'),
    ('mt', 'Maltese', '马耳他语'),
    ('ml', 'Malayalam', '马拉雅拉姆语'),
    ('sl', 'Slovenian', '斯洛文尼亚语'),
    ('eo', 'Esperanto', '世界语'),
    ('sa', 'Sanskrit', '梵语'),
    ('sq', 'Albanian', '阿尔巴尼亚语'),
    ('yi', 'Yiddish', '意第绪语'),
    ('lo', 'Lao', '老挝语'),
    ('mk', 'Macedonian', '马其顿语'),
    ('hy', 'Armenian', '亚美尼亚语'),
    ('jv', 'Javanese', '爪哇语'),
    ('be', 'Belarusian', '白俄罗斯语'),
    ('ka', 'Georgian', '格鲁吉亚语'),
    ('su', 'Sundanese', '巽他语'),
    ('lt', 'Lithuanian', '立陶宛语'),
    ('az', 'Azerbaijani', '阿塞拜疆语'),
    ('ceb', 'Cebuano', '宿务语'),
    ('lv', 'Latvian', '拉脱维亚语'),
    ('uz', 'Uzbek', '乌兹别克语'),
    ('war', 'Waray', '瓦瑞语'),
    ('et', 'Estonian', '爱沙尼亚语'),
    ('ky', 'Kyrgyz', '吉尔吉斯语'),
    ('sw', 'Swahili', '斯瓦希里语'),
    ('fi', 'Finnish', '芬兰语'),
    ('tk', 'Turkmen', '土库曼语'),
    ('am', 'Amharic', '阿姆哈拉语'),
    ('sv', 'Swedish', '瑞典语'),
    ('tg', 'Tajik', '塔吉克语'),
    ('so', 'Somali', '索马里语'),
    ('da', 'Danish', '丹麦语'),
    ('tt', 'Tatar', '鞑靼语'),
    ('mg', 'Malagasy', '马达加斯加语'),
    ('nb', 'Norwegian', '挪威语'),
    ('ba', 'Bashkir', '巴什基尔语'),
    ('ht', 'Haitian Creole', '海地克里奥尔语'),
    ('nn', 'Norwegian Nynorsk', '新挪威语'),
    ('ku', 'Kurdish', '库尔德语'),
    ('kk-Cyrl', 'Cyrillic Kazakh', '西里尔哈萨克语'),
    ('is', 'Icelandic', '冰岛语'),
    ('ckb', 'Central Kurdish', '中库尔德语'),
    ('mn-Cyrl', 'Cyrillic Mongolian', '西里尔蒙古语'),
    ('ga', 'Irish', '爱尔兰语'),
    ('ps', 'Pashto', '普什图语'),
    ('gd', 'Scottish Gaelic', '苏格兰盖尔语'),
    ('ne', 'Nepali', '尼泊尔语'),
]

# Hy-MT3 code → legacy FLORES-200 internal code (only the ones that had one).
_LEGACY_INTERNAL = {
    "zh": "zho_Hans", "zh-TR": "zho_Hant", "lo": "lao_Laoo", "th": "tha_Thai",
    "km": "khm_Khmr", "my": "mya_Mymr", "vi": "vie_Latn", "en": "eng_Latn",
    "id": "ind_Latn", "ms": "zsm_Latn", "de": "deu_Latn", "fr": "fra_Latn",
    "es": "spa_Latn", "it": "ita_Latn", "pt": "por_Latn", "ru": "rus_Cyrl",
    "ja": "jpn_Jpan", "ko": "kor_Hang", "ar": "arb_Arab",
}

# Qwen3-ASR `support_languages` label per Hy-MT3 code (30 languages;
# Traditional Chinese is recognised as Chinese).
ASR_LABEL = {
    "zh": "Chinese", "zh-TR": "Chinese", "en": "English", "yue": "Cantonese",
    "ar": "Arabic", "de": "German", "fr": "French", "es": "Spanish",
    "pt": "Portuguese", "id": "Indonesian", "it": "Italian", "ko": "Korean",
    "ru": "Russian", "th": "Thai", "vi": "Vietnamese", "ja": "Japanese",
    "tr": "Turkish", "hi": "Hindi", "ms": "Malay", "nl": "Dutch",
    "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish",
    "cs": "Czech", "tl": "Filipino", "fa": "Persian", "el": "Greek",
    "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}

# VoxCPM2 official: 30 languages + Cantonese dialect (+ Traditional Chinese
# is the same Chinese model reading traditional characters).
TTS_FULL = {
    "zh", "zh-TR", "yue", "en", "fr", "de", "it", "pt", "es", "ja", "ko",
    "ru", "ar", "th", "vi", "ms", "id", "tl", "tr", "hi", "pl", "nl", "el",
    "he", "da", "sv", "nb", "fi", "km", "my", "lo", "sw",
}
# Measured by synthesise → Qwen3-ASR re-transcription (similarity ≥ 0.85).
TTS_EXPERIMENTAL = {"ro", "fa", "hu"}

# Languages offered first in the app, in this order.
COMMON_ORDER = [
    "zh", "en", "yue", "zh-TR", "ja", "ko", "fr", "de", "es", "pt", "ru",
    "it", "ar", "th", "vi", "id", "ms", "hi", "tr",
]

# Extra spellings people / clients use → Hy-MT3 code.
EXTRA_ALIASES = {
    "zh-hans": "zh", "zh-cn": "zh", "cn": "zh", "mandarin": "zh", "chinese": "zh",
    "cmn": "zh", "putonghua": "zh", "普通话": "zh", "汉语": "zh",
    "zh-hant": "zh-TR", "zh-tw": "zh-TR", "zh-hk-trad": "zh-TR",
    "traditional chinese": "zh-TR", "繁体": "zh-TR", "繁體中文": "zh-TR",
    "canton": "yue", "cantonese": "yue", "粤语": "yue", "廣東話": "yue", "广东话": "yue",
    "no": "nb", "nor": "nb", "norwegian": "nb", "fil": "tl", "filipino": "tl",
    "tagalog": "tl", "菲律宾语": "tl", "iw": "he", "jw": "jv", "in": "id",
    "burmese": "my", "myanmar": "my", "laotian": "lo", "laos": "lo", "khmer": "km",
}


def internal_code(hy_code: str) -> str:
    return _LEGACY_INTERNAL.get(hy_code, hy_code)


def _build():
    by_code, by_internal, aliases = {}, {}, {}
    for code, en, zh in HYMT3_LANGUAGES:
        info = {"code": code, "en": en, "zh": zh, "internal": internal_code(code),
                "asr": ASR_LABEL.get(code),
                "tts": "full" if code in TTS_FULL
                       else "experimental" if code in TTS_EXPERIMENTAL else "none"}
        by_code[code] = info
        by_internal[info["internal"]] = info
        for key in (code, info["internal"], en, zh):
            aliases[key.lower()] = info["internal"]
    for key, code in EXTRA_ALIASES.items():
        aliases[key.lower()] = internal_code(code)
    return by_code, by_internal, aliases


BY_CODE, BY_INTERNAL, ALIASES = _build()
assert len(HYMT3_LANGUAGES) == 102 and len(BY_CODE) == 102


def best_effort_tts() -> bool:
    return os.environ.get("VOXWEFT_TTS_BEST_EFFORT", "").lower() in ("1", "true", "yes")


def tts_level(internal: str) -> str:
    """'full' | 'experimental' | 'none' for an internal (normalised) code."""
    info = BY_INTERNAL.get(internal)
    level = info["tts"] if info else "none"
    if level == "none" and best_effort_tts():
        return "experimental"
    return level


def asr_label(internal: str):
    info = BY_INTERNAL.get(internal)
    return info["asr"] if info else None


def counts() -> dict:
    both = asr_only = tts_only = text_only = 0
    for info in BY_CODE.values():
        a, t = info["asr"] is not None, info["tts"] != "none"
        both += a and t
        asr_only += a and not t
        tts_only += t and not a
        text_only += (not a) and (not t)
    return {"total": len(BY_CODE), "speech_both_ways": both, "listen_only": asr_only,
            "speak_only": tts_only, "text_only": text_only}


if __name__ == "__main__":
    print(counts())
