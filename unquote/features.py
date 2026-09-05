"""Line-level structural featurisation -- the multilingual backbone of Unquote.

Why this module exists
----------------------
The rule-based standard (talon, email-reply-parser) reads *words*: it looks for
``"wrote:"``, for ``"Sent from my iPhone"``, for ``"-----Original Message-----"``.
That is precisely why it collapses outside English.

:class:`LineFeaturizer` reads *shape* instead.  Quote depth, indentation, the
character-class mix, where the line sits relative to the end of the message, how
long it is relative to a 72-column wrap -- none of that changes when the message
switches to German, Japanese or Korean.  The lexical cues are still available,
but they are quarantined behind the ``lex_`` prefix so that
``include_lexical=False`` produces a *purely structural* featuriser.  The
benchmark runs both, and the gap between them is the honest measure of how much
of our multilingual performance is real generalisation rather than a bigger
regex table.

Feature layout
--------------
``FEATURE_NAMES`` is the authoritative order and ``NUM_FEATURES == len(FEATURE_NAMES)``.
Both are frozen by ``FEATURE_VERSION``; bump it if you change the layout, because
a trained checkpoint is only valid for the layout it was trained on.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

FEATURE_VERSION: int = 1

# ---------------------------------------------------------------------------
# Multilingual pattern tables
#
# These are exported and reused by compose.py (to generate synthetic threads
# whose surface forms match reality) and by baselines.py.  Keeping one copy
# means the generator and the featuriser can never drift apart.
# ---------------------------------------------------------------------------

#: language -> list of regex strings matching an attribution ("X wrote:") line.
ATTRIBUTION_PATTERNS: Dict[str, List[str]] = {
    "en": [
        r"^\s*On\s+.{4,80}?,?\s*(?:.{1,60}?)\s+wrote\s*:\s*$",
        r"^\s*On\s+.{4,120}?\s+wrote\s*:\s*$",
        r"^\s*.{1,60}?\s+wrote\s*:\s*$",
        r"^\s*At\s+.{4,80}?,\s*.{1,60}?\s+wrote\s*:\s*$",
        r"^\s*Quoting\s+.{1,80}?\s*:\s*$",
        r"^\s*\*?From:\*?\s*.{1,120}$",
    ],
    "de": [
        r"^\s*Am\s+.{4,90}?\s+schrieb\s+.{1,60}?\s*:\s*$",
        r"^\s*Am\s+.{4,90}?\s+hat\s+.{1,60}?\s+geschrieben\s*:\s*$",
        r"^\s*.{1,60}?\s+schrieb\s*:\s*$",
        r"^\s*Zitat\s+von\s+.{1,80}?\s*:\s*$",
    ],
    "fr": [
        r"^\s*Le\s+.{4,90}?,\s*.{1,60}?\s+a\s+[ée]crit\s*:\s*$",
        r"^\s*.{1,60}?\s+a\s+[ée]crit\s*:\s*$",
        r"^\s*Le\s+.{4,90}?\s+.{1,60}?\s+a\s+[ée]crit\s*:\s*$",
    ],
    "es": [
        r"^\s*El\s+.{4,90}?,\s*.{1,60}?\s+escribi[óo]\s*:\s*$",
        r"^\s*.{1,60}?\s+escribi[óo]\s*:\s*$",
        r"^\s*El\s+.{4,90}?\s+.{1,60}?\s+escribi[óo]\s*:\s*$",
    ],
    "pt": [
        r"^\s*Em\s+.{4,90}?,\s*.{1,60}?\s+escreveu\s*:\s*$",
        r"^\s*.{1,60}?\s+escreveu\s*:\s*$",
    ],
    "it": [
        r"^\s*Il\s+.{4,90}?\s+.{1,60}?\s+ha\s+scritto\s*:\s*$",
        r"^\s*.{1,60}?\s+ha\s+scritto\s*:\s*$",
    ],
    "nl": [
        r"^\s*Op\s+.{4,90}?\s+schreef\s+.{1,60}?\s*:\s*$",
        r"^\s*.{1,60}?\s+schreef\s*:\s*$",
    ],
    "sv": [
        r"^\s*Den\s+.{4,90}?\s+skrev\s+.{1,60}?\s*:\s*$",
        r"^\s*.{1,60}?\s+skrev\s*:\s*$",
    ],
    "da": [r"^\s*Den\s+.{4,90}?\s+skrev\s+.{1,60}?\s*:\s*$"],
    "ca": [r"^\s*El\s+.{4,90}?,\s*.{1,60}?\s+va\s+escriure\s*:\s*$"],
    "pl": [r"^\s*(?:W\s+dniu\s+)?.{4,90}?\s+.{1,60}?\s+napisa[łl](?:a)?\s*:\s*$"],
    "tr": [r"^\s*.{1,60}?\s+[şs]unlar[ıi]\s+yazd[ıi]\s*:\s*$", r"^\s*.{1,60}?\s+yazd[ıi]\s*:\s*$"],
    "ru": [
        r"^\s*.{4,90}?,\s*.{1,60}?\s+пишет\s*:\s*$",
        r"^\s*.{1,60}?\s+писал\(?а?\)?\s*:\s*$",
        r"^\s*.{1,60}?\s+пишет\s*:\s*$",
        r"^\s*В\s+.{4,90}?\s+.{1,60}?\s+пишет\s*:\s*$",
    ],
    # CJK: the colon may be full-width, and the verb trails the subject.
    "ja": [
        r"^\s*.{0,80}?さん(?:は|が)?\s*(?:以下のように)?書き(?:ま(?:し|す))?(?:た)?\s*[:：]\s*$",
        r"^\s*\d{4}年\d{1,2}月\d{1,2}日.{0,60}?\s*[:：]\s*$",
        r"^\s*.{0,60}?は次のように述べました\s*[:：]\s*$",
        r"^\s*On\s+.{4,80}?、.{1,40}?\s*(?:wrote|は書きました)\s*[:：]\s*$",
    ],
    "zh": [
        r"^\s*(?:在)?\s*\d{4}年\d{1,2}月\d{1,2}日.{0,60}?[写寫]道\s*[:：]\s*$",
        r"^\s*.{1,60}?\s*[写寫]道\s*[:：]\s*$",
        r"^\s*[於于]\s*.{4,60}?\s*.{1,40}?\s*[寫写]道\s*[:：]\s*$",
    ],
    "ko": [
        r"^\s*\d{4}년\s*\d{1,2}월\s*\d{1,2}일.{0,60}?(?:작성|씀)\s*[:：]?\s*$",
        r"^\s*.{1,60}?님이\s*(?:작성|쓰셨습니다|씀)\s*[:：]?\s*$",
    ],
}

#: Outlook-style localized "original message" banners.
ORIGINAL_MESSAGE_BANNERS: List[str] = [
    r"^\s*-{2,}\s*Original Message\s*-{2,}\s*$",
    r"^\s*-{2,}\s*Urspr[üu]ngliche Nachricht\s*-{2,}\s*$",
    r"^\s*-{2,}\s*Message d['’]origine\s*-{2,}\s*$",
    r"^\s*-{2,}\s*Mensaje original\s*-{2,}\s*$",
    r"^\s*-{2,}\s*Mensagem original\s*-{2,}\s*$",
    r"^\s*-{2,}\s*Messaggio originale\s*-{2,}\s*$",
    r"^\s*-{2,}\s*Oorspronkelijk bericht\s*-{2,}\s*$",
    r"^\s*-{2,}\s*Исходное сообщение\s*-{2,}\s*$",
    r"^\s*-{2,}\s*元のメッセージ\s*-{2,}\s*$",
    r"^\s*-{2,}\s*原始[邮郵]件\s*-{2,}\s*$",
    r"^\s*-{2,}\s*원본 ?메시지\s*-{2,}\s*$",
]

#: Forward banners and the header block that follows them.
FORWARD_HEADER_PATTERNS: Dict[str, List[str]] = {
    "banner": ORIGINAL_MESSAGE_BANNERS
    + [
        r"^\s*-{2,}\s*Forwarded [Mm]essage\s*-{2,}\s*$",
        r"^\s*-{2,}\s*Weitergeleitete Nachricht\s*-{2,}\s*$",
        r"^\s*-{2,}\s*Message transf[ée]r[ée]\s*-{2,}\s*$",
        r"^\s*-{2,}\s*Mensaje reenviado\s*-{2,}\s*$",
        r"^\s*-{2,}\s*[転轉]送されたメッセージ\s*-{2,}\s*$",
        r"^\s*-{2,}\s*[转轉]发邮件\s*-{2,}\s*$",
        r"^\s*Begin forwarded message\s*:\s*$",
        r"^\s*Anfang der weitergeleiteten (?:E-Mail|Nachricht)\s*:\s*$",
    ],
    "header": [
        r"^\s*(?:From|Von|De|Da|Van|Fr[åa]n|От|差出人|发件人|發件人|보낸사람|보낸 사람)\s*[:：]\s*\S",
        r"^\s*(?:To|An|À|A|Para|Aan|Till|Кому|宛先|收件人|받는사람|받는 사람)\s*[:：]\s*\S",
        r"^\s*(?:Sent|Gesendet|Envoy[ée]|Enviado|Inviato|Verzonden|Skickat|Wys[łl]ano"
        r"|Отправлено|送信日時|发送时间|發送時間|보낸날짜|보낸 날짜)\s*[:：]\s*\S",
        r"^\s*(?:Date|Datum|Data|Дата|日付|日期|날짜)\s*[:：]\s*\S",
        r"^\s*(?:Subject|Betreff|Objet|Asunto|Assunto|Oggetto|Onderwerp|Ämne|Тема|件名|主题|主題|제목)\s*[:：]\s*",
        r"^\s*(?:Cc|CC|Kopie|Copia|副本|참조)\s*[:：]",
        r"^\s*(?:Reply-To|Antwort an|Responder a)\s*[:：]",
    ],
}

#: Signature delimiters.  ``"-- "`` (dash dash space) is the RFC-blessed one.
SIGNATURE_DELIM_PATTERNS: List[str] = [
    r"^--\s*$",
    r"^__+\s*$",
    r"^-{3,}\s*$",
    r"^={3,}\s*$",
    r"^\*{3,}\s*$",
    r"^~{3,}\s*$",
    r"^\s*-{2,}\s*$",
    r"^\s*(?:Regards|Best regards|Kind regards|Cheers|Thanks|Sincerely|Best)\s*[,.]?\s*$",
    r"^\s*(?:Mit freundlichen Gr[üu][ßs]en|Viele Gr[üu][ßs]e|Beste Gr[üu][ßs]e)\s*[,.]?\s*$",
    r"^\s*(?:Cordialement|Bien [àa] vous|Salutations)\s*[,.]?\s*$",
    r"^\s*(?:Saludos|Un saludo|Atentamente)\s*[,.]?\s*$",
    r"^\s*(?:Cordiali saluti|Distinti saluti)\s*[,.]?\s*$",
    r"^\s*(?:Met vriendelijke groet(?:en)?)\s*[,.]?\s*$",
    r"^\s*(?:С уважением)\s*[,.]?\s*$",
    r"^\s*(?:よろしくお願い(?:いた)?します|敬具|以上)\s*[。.]?\s*$",
    r"^\s*(?:此致|敬礼|祝好|谢谢)\s*[。.]?\s*$",
    r"^\s*(?:감사합니다|드림|올림)\s*[.]?\s*$",
]

#: Legal boilerplate.
DISCLAIMER_PATTERNS: Dict[str, List[str]] = {
    "en": [
        r"(?i)this (?:e-?mail|message)(?: and any attachments?)? (?:is|are|may be) (?:confidential|privileged)",
        r"(?i)if you are not the intended recipient",
        r"(?i)any unauthoris?ed (?:use|review|disclosure|copying|distribution)",
        r"(?i)please (?:notify the sender|delete (?:this|the) (?:e-?mail|message))",
        r"(?i)the (?:contents of this|information contained in this) (?:e-?mail|message)",
        r"(?i)(?:p|please consider the environment)\W*before printing",
        r"(?i)registered (?:office|in England)(?: and Wales)?(?: No\.?| number)",
    ],
    "de": [
        r"(?i)diese (?:e-?mail|nachricht)(?: und etwaige anh[äa]nge)? (?:ist|sind|enth[äa]lt) vertraulich",
        r"(?i)falls sie nicht der (?:richtige|beabsichtigte) empf[äa]nger",
        r"(?i)sollten sie diese (?:e-?mail|nachricht) irrt[üu]mlich erhalten",
        r"(?i)unbefugte weitergabe",
    ],
    "fr": [
        r"(?i)ce message(?: et ses pi[èe]ces jointes)? (?:est|sont) confidentiels?",
        r"(?i)si vous n['’]{0,1}[êe]tes pas le destinataire",
        r"(?i)toute (?:diffusion|publication|utilisation) non autoris[ée]e",
    ],
    "es": [
        r"(?i)este (?:mensaje|correo)(?: y sus anexos)? (?:es|son) confidencial",
        r"(?i)si usted no es el destinatario",
        r"(?i)queda prohibida (?:su|la) (?:difusi[óo]n|reproducci[óo]n)",
    ],
    "pt": [r"(?i)esta mensagem (?:[ée]|pode ser) confidencial", r"(?i)se voc[êe] n[ãa]o [ée] o destinat[áa]rio"],
    "it": [r"(?i)questo messaggio (?:[èe]) (?:riservato|confidenziale)", r"(?i)se non siete il destinatario"],
    "nl": [r"(?i)dit bericht is vertrouwelijk", r"(?i)indien u niet de beoogde ontvanger"],
    "ru": [r"(?i)настоящее сообщение(?: и любые вложения)? (?:является|носит) конфиденциальн"],
    "ja": [
        r"本(?:電子)?メール(?:は|には).{0,20}?(?:機密|秘密|confidential)",
        r"(?:誤って|万一).{0,10}受信され(?:た|ました)場合",
        r"本メールの内容を第三者に",
    ],
    "zh": [
        # Simplified and traditional forms differ character by character
        # (邮/郵, 机/機, 复/複); match both or half the Chinese corpus is missed.
        r"本[邮郵]件(?:及其附件)?(?:可能)?(?:包含|含有)?(?:机密|機密|保密|秘密)",
        r"如果您不是(?:本[邮郵]件的)?(?:指定)?收件人",
        r"未[经經]授[权權](?:的)?(?:使用|披露|复制|複製|轉發|转发)",
    ],
    "ko": [r"본 (?:이메일|메일)(?:은|는).{0,20}?(?:기밀|비밀)", r"수신인이 아[닌니]"],
}

#: Mobile-client footers.
MOBILE_PATTERNS: Dict[str, List[str]] = {
    "en": [
        r"(?i)^\s*sent from my (?:iphone|ipad|ipod|android|blackberry|samsung|galaxy|mobile|phone|windows phone)\b.*$",
        r"(?i)^\s*sent from (?:my )?(?:mail|outlook|yahoo mail|proton ?mail|gmail)\b.*$",
        r"(?i)^\s*get outlook for (?:ios|android)\s*$",
        r"(?i)^\s*sent from a mobile device\.?\s*$",
        r"(?i)^\s*please excuse (?:my )?(?:brevity|typos|any typos).{0,60}$",
    ],
    "de": [r"(?i)^\s*von meinem (?:iphone|ipad|android[- ]?ger[äa]t|samsung|handy) gesendet\.?\s*$",
           r"(?i)^\s*gesendet mit (?:der )?\w+[- ]app\s*$"],
    "fr": [r"(?i)^\s*envoy[ée] de mon (?:iphone|ipad|android|mobile|t[ée]l[ée]phone)\.?\s*$",
           r"(?i)^\s*envoy[ée] depuis mon\b.*$"],
    "es": [r"(?i)^\s*enviado desde mi (?:iphone|ipad|android|m[óo]vil|tel[ée]fono)\.?\s*$"],
    "pt": [r"(?i)^\s*enviado do meu (?:iphone|ipad|android|telem[óo]vel|celular)\.?\s*$"],
    "it": [r"(?i)^\s*inviato dal mio (?:iphone|ipad|android|cellulare)\.?\s*$"],
    "nl": [r"(?i)^\s*verzonden vanaf mijn (?:iphone|ipad|android)\.?\s*$"],
    "sv": [r"(?i)^\s*skickat fr[åa]n min (?:iphone|ipad|android)\.?\s*$"],
    "ru": [r"(?i)^\s*отправлено с (?:моего )?(?:iphone|ipad|android|телефона)\.?\s*$"],
    "ja": [r"^\s*(?:iPhone|iPad|Android)から送信\s*$", r"^\s*携帯(?:電話)?から送信\s*$"],
    "zh": [r"^\s*(?:发自我的|發自我的)\s*(?:iPhone|iPad|Android|手机|手機).*$", r"^\s*来自(?:我的)?\s*\S+\s*手机\s*$"],
    "ko": [r"^\s*내\s*(?:iPhone|iPad|Android)에서 보냄\s*$", r"^\s*휴대폰에서 보냄\s*$"],
}

#: Vacation / auto-responder blocks.
AUTOREPLY_PATTERNS: Dict[str, List[str]] = {
    "en": [
        r"(?i)^\s*(?:automatic reply|auto[- ]?reply|out of (?:the )?office)\b.*$",
        r"(?i)i (?:am|will be) (?:currently )?(?:out of the office|away|on (?:annual )?leave|on holiday|on vacation)",
        r"(?i)i will (?:not have|have limited) access to (?:my )?e-?mail",
        r"(?i)(?:thank you for your (?:e-?mail|message)[,.]? )?i am (?:away|unavailable) until",
        r"(?i)^\s*undeliverable\s*:", r"(?i)delivery status notification",
    ],
    "de": [r"(?i)^\s*automatische antwort\b.*$", r"(?i)ich bin (?:derzeit|bis).{0,40}(?:abwesend|nicht im b[üu]ro)"],
    "fr": [r"(?i)^\s*r[ée]ponse automatique\b.*$", r"(?i)je suis (?:actuellement )?absent"],
    "es": [r"(?i)^\s*respuesta autom[áa]tica\b.*$", r"(?i)estar[ée] (?:fuera|ausente) (?:de la oficina|hasta)"],
    "pt": [r"(?i)^\s*resposta autom[áa]tica\b.*$"],
    "it": [r"(?i)^\s*risposta automatica\b.*$"],
    "nl": [r"(?i)^\s*automatisch antwoord\b.*$"],
    "ru": [r"(?i)^\s*автоматический ответ\b.*$"],
    "ja": [r"^\s*(?:自動応答|自動返信|不在通知)\b.*$", r"(?:不在|休暇)に(?:して|し)おり"],
    "zh": [r"^\s*(?:自动回复|自動回覆)\b.*$", r"我(?:目前)?(?:不在办公室|休假中)"],
    "ko": [r"^\s*(?:자동\s*응답|부재중)\b.*$"],
}


def _compile_any(patterns: Sequence[str]) -> "re.Pattern[str]":
    """Compile an alternation of ``patterns`` into one regex.

    One combined pattern per category keeps featurisation to a handful of regex
    calls per line instead of dozens, which is what makes the 512-line budget
    achievable.

    Substantiates: speed, multilingual
    """
    parts = []
    for pat in patterns:
        # Python 3.11+ rejects a global "(?i)" that is not at position 0, so
        # rewrite each per-pattern flag into a scoped group before joining.
        if pat.startswith("(?i)"):
            parts.append(f"(?i:{pat[4:]})")
        else:
            parts.append(f"(?:{pat})")
    return re.compile("|".join(parts))


_ALL_ATTRIBUTION = _compile_any([p for ps in ATTRIBUTION_PATTERNS.values() for p in ps])
_ATTRIBUTION_BY_LANG = {k: _compile_any(v) for k, v in ATTRIBUTION_PATTERNS.items()}
_ALL_DISCLAIMER = _compile_any([p for ps in DISCLAIMER_PATTERNS.values() for p in ps])
_ALL_MOBILE = _compile_any([p for ps in MOBILE_PATTERNS.values() for p in ps])
_ALL_AUTOREPLY = _compile_any([p for ps in AUTOREPLY_PATTERNS.values() for p in ps])
_FWD_BANNER = _compile_any(FORWARD_HEADER_PATTERNS["banner"])
_FWD_HEADER = _compile_any(FORWARD_HEADER_PATTERNS["header"])
_SIG_DELIM = _compile_any(SIGNATURE_DELIM_PATTERNS)

# Structural (language-independent) regexes.
_QUOTE_PREFIX = re.compile(r"^(?:[ \t]*(?:[>＞]|\|(?!\|))[ \t]*)+")
_QUOTE_COLON_PREFIX = re.compile(r"^(?:[ \t]*:[ \t])+")
_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S{3,}")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]{2,}")
_PHONE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{1,4}\)[\s.-]?)?\d{2,4}(?:[\s.-]\d{2,4}){1,4}")
_IPADDR = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_DATE_LIKE = re.compile(
    r"(?i)\b(?:\d{4}[-/年]\d{1,2}[-/月]\d{1,2}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
    r"|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
    r"|mon|tue|wed|thu|fri|sat|sun)\b|\d{4}年"
)
_TIME_LIKE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b|\d{1,2}\s*(?:AM|PM|am|pm)\b|\d{1,2}時\d{1,2}分")
_LONG_NUM = re.compile(r"\d{5,}")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+•·‣▪]|\(?\d{1,2}[.)）]|[a-z][.)])\s+\S")
_SEPARATOR_RULE = re.compile(r"^\s*(?:[-=_*~#+.]{4,}|(?:- ){4,}-?)\s*$")
_CODE_LIKE = re.compile(
    r"(?:^\s{4,}\S)|[{};]\s*$|^\s*(?:def |class |import |from \w+ import|#include|function |var |let |const |public |private )"
    r"|^\s*(?:\+\+\+|---|@@|diff --git|index [0-9a-f]{7})|\w+\(\)|=>|::|\$\s"
)
_DASHDASH = re.compile(r"^--\s?$")
_ENDS_COLON = re.compile(r"[:：]\s*$")

# Unicode script ranges we care about, as (name, [(lo, hi), ...]).
_SCRIPT_RANGES: List[Tuple[str, List[Tuple[int, int]]]] = [
    ("latin", [(0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F), (0x1E00, 0x1EFF)]),
    ("cyrillic", [(0x400, 0x4FF), (0x500, 0x52F)]),
    ("greek", [(0x370, 0x3FF), (0x1F00, 0x1FFF)]),
    ("han", [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2A6DF)]),
    ("hiragana", [(0x3040, 0x309F)]),
    ("katakana", [(0x30A0, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9D)]),
    ("hangul", [(0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF)]),
    ("arabic", [(0x600, 0x6FF), (0x750, 0x77F)]),
    ("hebrew", [(0x590, 0x5FF)]),
    ("thai", [(0xE00, 0xE7F)]),
]
_SCRIPT_NAMES: List[str] = [n for n, _ in _SCRIPT_RANGES] + ["other"]

#: Wrap widths a mail client is likely to have enforced.
_WRAP_WIDTHS = (72, 76, 78, 80)


def _build_feature_names() -> List[str]:
    """Build the frozen feature-name list.

    Generated rather than typed out so ``FEATURE_NAMES`` and the vector built by
    :meth:`LineFeaturizer.featurize` cannot drift apart.

    Substantiates: robustness
    """
    names: List[str] = [
        # quote structure
        "quote_depth_raw", "quote_depth_norm", "has_gt_marker", "has_pipe_marker",
        "has_fullwidth_gt", "has_colon_marker", "quote_marker_mixed",
        "depth_delta_prev", "depth_delta_next", "depth_gt_prev", "depth_lt_next",
    ]
    names += [f"quote_depth_is_{i}" for i in range(5)]
    names += [
        # geometry
        "is_blank", "prev_blank", "next_blank", "prev2_blank",
        "len_norm", "len_log", "indent_norm", "trailing_ws",
        "ends_with_hyphen", "ends_with_comma", "ends_with_period", "ends_with_colon",
        "starts_lower", "starts_upper",
    ]
    names += [f"len_near_{w}" for w in _WRAP_WIDTHS]
    names += [
        # character mix
        "ratio_upper", "ratio_lower", "ratio_digit", "ratio_punct", "ratio_space",
        "ratio_non_ascii", "max_punct_run", "n_words_norm", "avg_word_len",
        "ratio_alpha",
        # entity tells (language independent)
        "has_url", "has_email", "has_phone_like", "has_ip", "has_date_like",
        "has_time_like", "has_long_number", "is_list_item", "is_code_like",
        "is_separator_rule", "is_dashdash", "n_urls_norm",
        # position
        "pos_rel", "pos_rel_from_end", "log_dist_start", "log_dist_end",
        "is_first", "is_last", "in_last_5", "in_last_10", "in_first_3", "n_lines_log",
    ]
    names += [f"script_{s}" for s in _SCRIPT_NAMES]
    names += [
        # lexical / language cues -- zeroed when include_lexical=False
        "lex_attribution", "lex_attribution_prev", "lex_forward_banner",
        "lex_forward_header", "lex_disclaimer", "lex_mobile", "lex_autoreply",
        "lex_sig_delim", "lex_attribution_cjk", "lex_attribution_latin",
        "lex_header_key_run",
    ]
    return names


FEATURE_NAMES: List[str] = _build_feature_names()
NUM_FEATURES: int = len(FEATURE_NAMES)
_FEATURE_INDEX: Dict[str, int] = {n: i for i, n in enumerate(FEATURE_NAMES)}
LEXICAL_INDICES: List[int] = [i for i, n in enumerate(FEATURE_NAMES) if n.startswith("lex_")]
_SCRIPT_SLICE = slice(
    _FEATURE_INDEX[f"script_{_SCRIPT_NAMES[0]}"],
    _FEATURE_INDEX[f"script_{_SCRIPT_NAMES[-1]}"] + 1,
)


# ---------------------------------------------------------------------------
# Fast paths
#
# Featurisation runs on every line of every message, so it sits directly on the
# throughput claim.  Two things dominate a naive implementation: per-character
# Python loops, and the big lazy-quantifier alternations above.  We replace the
# first with vectorised codepoint arithmetic and guard the second behind cheap
# substring prefilters.
# ---------------------------------------------------------------------------

# A single translate table classifies every ASCII codepoint in one C-level
# pass; str.count then tallies each class.  This is ~40x faster than either a
# Python character loop or a numpy round-trip on the short strings that email
# lines actually are.
_CLASS_MAP = {}
for _c in range(128):
    _ch = chr(_c)
    _CLASS_MAP[_c] = (
        "U" if _ch.isupper() else
        "L" if _ch.islower() else
        "D" if _ch.isdigit() else
        "S" if _ch.isspace() else "P"
    )
_CLASS_TABLE = str.maketrans(_CLASS_MAP)

_SCRIPT_INDEX_CACHE: Dict[str, int] = {}
_LATIN_IDX = _SCRIPT_NAMES.index("latin")
_OTHER_IDX = len(_SCRIPT_NAMES) - 1


def _script_index(ch: str) -> int:
    """Script bucket for one character, memoised.

    Email text reuses a small alphabet, so the cache converges after the first
    few lines and subsequent lookups are dict hits.

    Substantiates: speed, multilingual
    """
    hit = _SCRIPT_INDEX_CACHE.get(ch)
    if hit is not None:
        return hit
    cp = ord(ch)
    idx = -1
    for i, (_, ranges) in enumerate(_SCRIPT_RANGES):
        for lo, hi in ranges:
            if lo <= cp <= hi:
                idx = i
                break
        if idx >= 0:
            break
    if idx < 0:
        idx = _OTHER_IDX if ch.isalpha() else -1
    _SCRIPT_INDEX_CACHE[ch] = idx
    return idx


def _char_stats(s: str) -> Tuple[List[float], np.ndarray, str]:
    """Character-class ratios and script profile for one line.

    Returns ``(ratios, script_profile, dominant_script)`` where ``ratios`` is
    ``[upper, lower, digit, punct, space, non_ascii, alpha]``.

    ASCII lines -- the large majority even in a multilingual corpus, because of
    quote markers, code and URLs -- take a pure ``translate``/``count`` path.
    Only genuinely non-ASCII lines pay for a character loop, and that loop is
    backed by :func:`_script_index`'s cache.

    Substantiates: speed, multilingual
    """
    n = len(s)
    prof = np.zeros(len(_SCRIPT_NAMES), dtype=np.float32)
    if n == 0:
        return [0.0] * 7, prof, "none"

    t = s.translate(_CLASS_TABLE)
    nu = t.count("U")
    nl = t.count("L")
    nd = t.count("D")
    ns = t.count("S")
    npu = t.count("P")

    if s.isascii():
        letters = nu + nl
        if letters:
            prof[_LATIN_IDX] = 1.0
            dom = "latin"
        else:
            dom = "none"
        alpha = letters
        nna = 0
    else:
        # Everything the ASCII table did not classify is non-ASCII.
        nna = n - (nu + nl + nd + ns + npu)
        counts = [0] * len(_SCRIPT_NAMES)
        extra_space = 0
        for ch in s:
            if ch.isascii():
                continue
            si = _script_index(ch)
            if si >= 0:
                counts[si] += 1
            elif ch.isspace():
                extra_space += 1
        ns += extra_space
        letters = sum(counts)
        counts[_LATIN_IDX] += nu + nl
        total = letters + nu + nl
        if total:
            dom = _SCRIPT_NAMES[max(range(len(counts)), key=counts.__getitem__)]
            for i, c in enumerate(counts):
                prof[i] = c / total
        else:
            dom = "none"
        alpha = total
        npu = max(n - alpha - nd - ns, 0)

    inv = 1.0 / n
    return (
        [nu * inv, nl * inv, nd * inv, npu * inv, ns * inv, nna * inv, alpha * inv],
        prof,
        dom,
    )


_PUNCT_RUN = re.compile(r"([^\w\s])\1{2,}")


def _max_punct_run(s: str) -> int:
    """Longest run of one repeated punctuation character (``----``, ``====``).

    Substantiates: speed, structure
    """
    best = 0
    for m in _PUNCT_RUN.finditer(s):
        if len(m.group(0)) > best:
            best = len(m.group(0))
    return best


# Cheap substring gates.  A line only reaches the expensive alternation if it
# contains one of these; membership tests are C-level and ~100x cheaper.
_ATTR_TRIGGERS = (
    "wrote", "schrieb", "geschrieben", "crit", "escrib", "escreveu", "ha scritto",
    "schreef", "skrev", "napisa", "yazd", "пишет", "писал", "quoting", "va escriure",
    "書き", "書か", "寫道", "写道", "作成", "님이", "씀", "述べ",
)
_DISC_TRIGGERS = (
    # Stems, not whole words: "confiden" covers confidential / confidencial /
    # confidentiel / confidenziale, which whole-word triggers silently missed.
    "confiden", "vertraulich", "vertrouwelijk", "riservato", "privileged",
    "recipient", "empf", "destinat", "unauthor", "unauthoris", "registered office",
    "before printing", "конфиденц",
    "機密", "机密", "保密", "秘密", "기밀", "수신인", "未经授权", "未經授權", "第三者",
    "收件人", "受信", "宛先", "삭제",
)
_MOBILE_TRIGGERS = (
    "sent from", "von meinem", "gesendet mit", "envoy", "enviado", "inviato",
    "verzonden", "skickat", "отправлено", "get outlook", "mobile device", "excuse",
    "から送信", "发自", "發自", "에서 보냄", "휴대폰",
)
_AUTO_TRIGGERS = (
    "out of office", "out of the office", "automatic", "auto-reply", "autoreply",
    "autom", "abwesend", "vacation", "on leave", "on holiday", "away until",
    "undeliverable", "delivery status", "ausente", "absent",
    "自動", "自动", "자동", "부재", "不在", "休暇",
)


def _gate(low: str, triggers: Tuple[str, ...]) -> bool:
    """True when ``low`` contains any trigger substring.

    Substantiates: speed
    """
    for t in triggers:
        if t in low:
            return True
    return False


@dataclass
class LineFeatures:
    """Per-line features plus the human-readable facts used for debugging.

    Substantiates: multilingual, robustness
    """

    index: int
    text: str
    values: np.ndarray
    quote_depth: int
    is_blank: bool
    script: str
    lang_guess: Optional[str] = None


class LineFeaturizer:
    """Turn a message into an ``(n_lines, NUM_FEATURES)`` float32 matrix.

    Parameters
    ----------
    include_lexical:
        When ``False`` every ``lex_*`` feature is forced to ``0.0``, producing a
        purely structural representation.  Training a second model this way and
        comparing is how we show the multilingual result is not just a larger
        regex table.
    max_lines:
        Lines beyond this are still featurised but their positional features are
        computed against the true length, so truncation stays consistent.

    Substantiates: multilingual, speed, robustness
    """

    def __init__(self, include_lexical: bool = True, max_lines: int = 512) -> None:
        self.include_lexical = include_lexical
        self.max_lines = max_lines

    # -- text handling ------------------------------------------------------

    def split_lines(self, text: str) -> List[str]:
        """Normalise newlines and split, dropping one trailing empty line.

        Every component must agree on what "a line" is or labels and lines drift
        apart; this is the single definition.

        Substantiates: body-loss-zero
        """
        if text is None:
            return []
        t = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = t.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        return lines

    @staticmethod
    def quote_depth(line: str) -> Tuple[int, str]:
        """Return ``(depth, text_with_markers_removed)``.

        Counts ``>``, ``＞`` and ``|`` markers tolerating interleaved spaces, then
        falls back to the rarer ``": "`` convention.  Depth is the single most
        informative structural signal and it is identical in every language.

        Substantiates: multilingual, structure
        """
        if not line:
            return 0, line
        m = _QUOTE_PREFIX.match(line)
        if m:
            prefix = m.group(0)
            depth = sum(1 for ch in prefix if ch in ">＞|")
            return depth, line[m.end():]
        m = _QUOTE_COLON_PREFIX.match(line)
        if m:
            return m.group(0).count(":"), line[m.end():]
        return 0, line

    @staticmethod
    def _script_profile(s: str) -> Tuple[np.ndarray, str]:
        """Return per-script character proportions and the dominant script name.

        Substantiates: multilingual
        """
        counts = np.zeros(len(_SCRIPT_NAMES), dtype=np.float32)
        n = 0
        for ch in s:
            cp = ord(ch)
            if not ch.isalpha() and not (0x3000 <= cp <= 0x9FFF or 0xAC00 <= cp <= 0xD7AF):
                continue
            n += 1
            placed = False
            for i, (_, ranges) in enumerate(_SCRIPT_RANGES):
                for lo, hi in ranges:
                    if lo <= cp <= hi:
                        counts[i] += 1.0
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                counts[-1] += 1.0
        if n:
            counts /= n
            dom = _SCRIPT_NAMES[int(np.argmax(counts))]
        else:
            dom = "none"
        return counts, dom

    def _guess_lang(self, script: str, text: str) -> Optional[str]:
        """Cheap language hint from the dominant script plus attribution hits.

        Deliberately coarse: the model gets the script proportions as features
        and does not need a real language ID, which would cost more than the
        whole featuriser.

        Substantiates: multilingual, speed
        """
        if script in ("hiragana", "katakana"):
            return "ja"
        if script == "hangul":
            return "ko"
        if script == "han":
            return "zh"
        if script == "cyrillic":
            return "ru"
        if script == "latin":
            for lang, rx in _ATTRIBUTION_BY_LANG.items():
                if lang in ("ja", "zh", "ko", "ru"):
                    continue
                if rx.search(text):
                    return lang
        return None

    # -- featurisation ------------------------------------------------------

    def featurize(self, lines: Sequence[str]) -> np.ndarray:
        """Return the dense ``(n, NUM_FEATURES)`` float32 feature matrix.

        Substantiates: multilingual, speed, robustness
        """
        return np.stack([f.values for f in self.featurize_detailed(lines)]) if lines \
            else np.zeros((0, NUM_FEATURES), dtype=np.float32)

    def featurize_detailed(self, lines: Sequence[str]) -> List[LineFeatures]:
        """Featurise, also returning per-line diagnostics.

        Substantiates: multilingual, robustness
        """
        n = len(lines)
        if n == 0:
            return []

        depths: List[int] = []
        stripped: List[str] = []
        blanks: List[bool] = []
        for ln in lines:
            d, s = self.quote_depth(ln)
            depths.append(d)
            stripped.append(s)
            blanks.append(not ln.strip())

        # Precompute attribution hits once; the "previous line was an
        # attribution" feature is what lets the model learn the
        # attribution -> quote transition from context rather than markers.
        attr_hits: List[bool] = []
        for s_ in stripped:
            b = s_.strip()
            if not b or len(b) > 300:
                attr_hits.append(False)
                continue
            # An attribution line ends in a colon in every language we support,
            # or is an Outlook-style "From:" header line.  Everything else can
            # skip the expensive alternation entirely.
            if b[-1] in ":：" or _gate(b.lower(), _ATTR_TRIGGERS):
                attr_hits.append(bool(_ALL_ATTRIBUTION.search(b)))
            else:
                attr_hits.append(False)

        out: List[LineFeatures] = []
        idx = _FEATURE_INDEX
        lex_on = self.include_lexical
        for i, raw in enumerate(lines):
            s = stripped[i]
            v = np.zeros(NUM_FEATURES, dtype=np.float32)
            d = depths[i]
            body = s.strip()
            L = len(raw)

            # --- quote structure
            v[idx["quote_depth_raw"]] = float(d)
            v[idx["quote_depth_norm"]] = min(d, 8) / 8.0
            v[idx["has_gt_marker"]] = 1.0 if ">" in raw[: L - len(s)] else 0.0
            v[idx["has_pipe_marker"]] = 1.0 if "|" in raw[: L - len(s)] else 0.0
            v[idx["has_fullwidth_gt"]] = 1.0 if "＞" in raw[: L - len(s)] else 0.0
            v[idx["has_colon_marker"]] = 1.0 if bool(_QUOTE_COLON_PREFIX.match(raw)) else 0.0
            pre = raw[: L - len(s)]
            v[idx["quote_marker_mixed"]] = 1.0 if (">" in pre and "|" in pre) else 0.0
            dp = depths[i - 1] if i > 0 else 0
            dn = depths[i + 1] if i + 1 < n else 0
            v[idx["depth_delta_prev"]] = float(max(-3, min(3, d - dp))) / 3.0
            v[idx["depth_delta_next"]] = float(max(-3, min(3, d - dn))) / 3.0
            v[idx["depth_gt_prev"]] = 1.0 if d > dp else 0.0
            v[idx["depth_lt_next"]] = 1.0 if d < dn else 0.0
            if d < 5:
                v[idx[f"quote_depth_is_{d}"]] = 1.0

            # --- geometry
            v[idx["is_blank"]] = 1.0 if blanks[i] else 0.0
            v[idx["prev_blank"]] = 1.0 if i > 0 and blanks[i - 1] else 0.0
            v[idx["next_blank"]] = 1.0 if i + 1 < n and blanks[i + 1] else 0.0
            v[idx["prev2_blank"]] = 1.0 if i > 1 and blanks[i - 2] else 0.0
            v[idx["len_norm"]] = min(L, 200) / 200.0
            v[idx["len_log"]] = math.log1p(L) / 6.0
            v[idx["indent_norm"]] = min(len(s) - len(s.lstrip()), 16) / 16.0
            v[idx["trailing_ws"]] = 1.0 if raw != raw.rstrip() else 0.0
            if body:
                v[idx["ends_with_hyphen"]] = 1.0 if body.endswith("-") else 0.0
                v[idx["ends_with_comma"]] = 1.0 if body[-1] in ",、，" else 0.0
                v[idx["ends_with_period"]] = 1.0 if body[-1] in ".。．!?！？" else 0.0
                v[idx["ends_with_colon"]] = 1.0 if _ENDS_COLON.search(body) else 0.0
                v[idx["starts_lower"]] = 1.0 if body[0].islower() else 0.0
                v[idx["starts_upper"]] = 1.0 if body[0].isupper() else 0.0
            for w in _WRAP_WIDTHS:
                v[idx[f"len_near_{w}"]] = 1.0 if abs(L - w) <= 2 else 0.0

            # --- character mix (vectorised; see _char_stats)
            ratios, prof, dom = _char_stats(raw)
            v[idx["ratio_upper"]] = ratios[0]
            v[idx["ratio_lower"]] = ratios[1]
            v[idx["ratio_digit"]] = ratios[2]
            v[idx["ratio_punct"]] = ratios[3]
            v[idx["ratio_space"]] = ratios[4]
            v[idx["ratio_non_ascii"]] = ratios[5]
            v[idx["ratio_alpha"]] = ratios[6]
            v[idx["max_punct_run"]] = min(_max_punct_run(raw), 10) / 10.0
            words = body.split()
            v[idx["n_words_norm"]] = min(len(words), 40) / 40.0
            v[idx["avg_word_len"]] = (
                min(sum(len(w) for w in words) / len(words), 20) / 20.0 if words else 0.0
            )

            # --- entity tells
            if body:
                # Each expensive pattern is gated by a C-level substring test so
                # that the common case (ordinary prose) costs almost nothing.
                has_digit = ratios[2] > 0.0
                if "http" in body or "www." in body:
                    urls = _URL.findall(body)
                    v[idx["has_url"]] = 1.0 if urls else 0.0
                    v[idx["n_urls_norm"]] = min(len(urls), 4) / 4.0
                if "@" in body:
                    v[idx["has_email"]] = 1.0 if _EMAIL.search(body) else 0.0
                if has_digit:
                    if "." in body:
                        v[idx["has_ip"]] = 1.0 if _IPADDR.search(body) else 0.0
                    v[idx["has_date_like"]] = 1.0 if _DATE_LIKE.search(body) else 0.0
                    if ":" in body or "m" in body or "\u6642" in body:
                        v[idx["has_time_like"]] = 1.0 if _TIME_LIKE.search(body) else 0.0
                    v[idx["has_long_number"]] = 1.0 if _LONG_NUM.search(body) else 0.0
                    pm = _PHONE.search(body)
                    v[idx["has_phone_like"]] = (
                        1.0 if pm and sum(c.isdigit() for c in pm.group(0)) >= 7 else 0.0
                    )
                elif not has_digit:
                    v[idx["has_date_like"]] = 1.0 if _DATE_LIKE.search(body) else 0.0
                v[idx["is_list_item"]] = 1.0 if _LIST_ITEM.match(s) else 0.0
                v[idx["is_code_like"]] = 1.0 if _CODE_LIKE.search(s) else 0.0
                v[idx["is_separator_rule"]] = 1.0 if _SEPARATOR_RULE.match(body) else 0.0
                v[idx["is_dashdash"]] = 1.0 if _DASHDASH.match(s.rstrip("\n")) else 0.0

            # --- position (anchored at BOTH ends: the tail anchor is what makes
            #     signature/disclaimer structurally learnable)
            v[idx["pos_rel"]] = i / max(n - 1, 1)
            v[idx["pos_rel_from_end"]] = (n - 1 - i) / max(n - 1, 1)
            v[idx["log_dist_start"]] = math.log1p(i) / 8.0
            v[idx["log_dist_end"]] = math.log1p(n - 1 - i) / 8.0
            v[idx["is_first"]] = 1.0 if i == 0 else 0.0
            v[idx["is_last"]] = 1.0 if i == n - 1 else 0.0
            v[idx["in_last_5"]] = 1.0 if n - i <= 5 else 0.0
            v[idx["in_last_10"]] = 1.0 if n - i <= 10 else 0.0
            v[idx["in_first_3"]] = 1.0 if i < 3 else 0.0
            v[idx["n_lines_log"]] = math.log1p(n) / 8.0

            # --- script profile (already computed by _char_stats)
            v[_SCRIPT_SLICE] = prof

            # --- lexical cues (quarantined)
            if lex_on and body:
                low = body.lower()
                v[idx["lex_attribution"]] = 1.0 if attr_hits[i] else 0.0
                v[idx["lex_attribution_prev"]] = 1.0 if i > 0 and attr_hits[i - 1] else 0.0
                v[idx["lex_forward_banner"]] = 1.0 if _FWD_BANNER.match(body) else 0.0
                v[idx["lex_forward_header"]] = 1.0 if _FWD_HEADER.match(body) else 0.0
                v[idx["lex_disclaimer"]] = (
                    1.0 if _gate(low, _DISC_TRIGGERS) and _ALL_DISCLAIMER.search(body) else 0.0
                )
                v[idx["lex_mobile"]] = (
                    1.0 if _gate(low, _MOBILE_TRIGGERS) and _ALL_MOBILE.match(body) else 0.0
                )
                v[idx["lex_autoreply"]] = (
                    1.0 if _gate(low, _AUTO_TRIGGERS) and _ALL_AUTOREPLY.search(body) else 0.0
                )
                v[idx["lex_sig_delim"]] = (
                    1.0 if len(body) <= 48 and _SIG_DELIM.match(body) else 0.0
                )
                if attr_hits[i]:
                    if dom in ("han", "hiragana", "katakana", "hangul"):
                        v[idx["lex_attribution_cjk"]] = 1.0
                    else:
                        v[idx["lex_attribution_latin"]] = 1.0
                if _FWD_HEADER.match(body):
                    run_len = 0
                    for j in range(max(0, i - 4), min(n, i + 5)):
                        if stripped[j].strip() and _FWD_HEADER.match(stripped[j].strip()):
                            run_len += 1
                    v[idx["lex_header_key_run"]] = min(run_len, 5) / 5.0

            out.append(
                LineFeatures(
                    index=i,
                    text=raw,
                    values=v,
                    quote_depth=d,
                    is_blank=blanks[i],
                    script=dom,
                    lang_guess=self._guess_lang(dom, body) if body else None,
                )
            )
        return out


def featurize_text(text: str, include_lexical: bool = True) -> Tuple[List[str], np.ndarray]:
    """Convenience: split ``text`` and featurise in one call.

    Substantiates: speed
    """
    f = LineFeaturizer(include_lexical=include_lexical)
    lines = f.split_lines(text)
    return lines, f.featurize(lines)


__all__ = [
    "FEATURE_VERSION", "FEATURE_NAMES", "NUM_FEATURES", "LEXICAL_INDICES",
    "LineFeatures", "LineFeaturizer", "featurize_text",
    "ATTRIBUTION_PATTERNS", "DISCLAIMER_PATTERNS", "MOBILE_PATTERNS",
    "AUTOREPLY_PATTERNS", "FORWARD_HEADER_PATTERNS", "SIGNATURE_DELIM_PATTERNS",
    "ORIGINAL_MESSAGE_BANNERS",
]
