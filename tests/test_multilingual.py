"""Attribution, footer and disclaimer detection must work outside English.

Substantiated claim: multilingual.  This is the test that would fail for a
rule-based tool tuned on English, which is the whole premise of the project.
"""

from __future__ import annotations

import pytest

from unquote.features import FEATURE_NAMES, LEXICAL_INDICES, LineFeaturizer

_F = LineFeaturizer()
_IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


def _fires(feature: str, line: str) -> bool:
    return bool(_F.featurize([line])[0][_IDX[feature]] > 0)


ATTRIBUTIONS = [
    ("en", "On Mon, Jan 1, 2024 at 10:00 AM Alice Smith <a@example.com> wrote:"),
    ("de", "Am 01.01.2024 um 10:00 schrieb Max Muster:"),
    ("fr", "Le 1 janvier 2024 à 10:00, Jean Dupont a écrit :"),
    ("es", "El 1 de enero de 2024, Ana Ruiz escribió:"),
    ("pt", "Em 1 de janeiro de 2024, Joao Silva escreveu:"),
    ("it", "Il giorno lun 1 gen 2024 alle ore 10:00 Marco Rossi ha scritto:"),
    ("nl", "Op 1 januari 2024 schreef Jan Jansen:"),
    ("sv", "Den 1 januari 2024 skrev Erik Nilsson:"),
    ("ru", "1 января 2024 г., Иван Петров пишет:"),
    ("ja", "2024年1月1日(月) 10:00 田中太郎さんは書きました:"),
    ("zh-hans", "在 2024年1月1日, 王小明 写道:"),
    ("zh-hant", "於 2024年1月1日 週一, 陳大文 寫道："),
    ("ko", "2024년 1월 1일 (월) 오전 10:00, 김철수님이 작성:"),
    ("pl", "W dniu 1 stycznia 2024, Jan Kowalski napisał:"),
    ("tr", "1 Ocak 2024 tarihinde Ahmet Yilmaz yazdi:"),
]

BANNERS = [
    ("en", "-----Original Message-----"),
    ("de", "-----Ursprüngliche Nachricht-----"),
    ("fr", "-----Message d'origine-----"),
    ("es", "-----Mensaje original-----"),
    ("ja", "-----元のメッセージ-----"),
    ("zh", "-----原始邮件-----"),
]

MOBILE = [
    ("en", "Sent from my iPhone"),
    ("de", "Von meinem iPhone gesendet"),
    ("fr", "Envoyé de mon iPhone"),
    ("es", "Enviado desde mi iPhone"),
    ("ja", "iPhoneから送信"),
    ("zh", "发自我的 iPhone"),
    ("ko", "내 iPhone에서 보냄"),
    ("en-outlook", "Get Outlook for Android"),
]

DISCLAIMERS = [
    ("en", "This email and any attachments are confidential."),
    ("de", "Diese E-Mail ist vertraulich."),
    ("fr", "Si vous n'êtes pas le destinataire, merci de nous prévenir."),
    ("es", "Este mensaje es confidencial."),
    ("it", "Questo messaggio è riservato."),
    ("ja", "本メールは機密情報を含みます。"),
    ("zh-hans", "本邮件包含机密信息。"),
    ("zh-hant", "本郵件包含機密資訊。"),
    ("ko", "본 이메일은 기밀입니다."),
]

AUTOREPLIES = [
    ("en", "Automatic reply: Out of office"),
    ("de", "Automatische Antwort"),
    ("fr", "Réponse automatique"),
    ("es", "Respuesta automática"),
    ("ja", "自動応答: 不在にしております"),
    ("zh", "自动回复"),
    ("ko", "자동 응답"),
]


@pytest.mark.parametrize("lang,line", ATTRIBUTIONS, ids=[l for l, _ in ATTRIBUTIONS])
def test_attribution_detected(lang, line):
    assert _fires("lex_attribution", line)


@pytest.mark.parametrize("lang,line", BANNERS, ids=[l for l, _ in BANNERS])
def test_original_message_banner_detected(lang, line):
    assert _fires("lex_forward_banner", line)


@pytest.mark.parametrize("lang,line", MOBILE, ids=[l for l, _ in MOBILE])
def test_mobile_footer_detected(lang, line):
    assert _fires("lex_mobile", line)


@pytest.mark.parametrize("lang,line", DISCLAIMERS, ids=[l for l, _ in DISCLAIMERS])
def test_disclaimer_detected(lang, line):
    assert _fires("lex_disclaimer", line)


@pytest.mark.parametrize("lang,line", AUTOREPLIES, ids=[l for l, _ in AUTOREPLIES])
def test_autoreply_detected(lang, line):
    assert _fires("lex_autoreply", line)


def test_no_english_bias_in_coverage():
    """Every non-English attribution must be caught, not merely most of them."""
    missed = [lang for lang, line in ATTRIBUTIONS
              if lang != "en" and not _fires("lex_attribution", line)]
    assert missed == [], f"attribution missed for: {missed}"


@pytest.mark.parametrize("script_line", [
    "こちらでは再現しませんでした。",
    "저는 재현하지 못했습니다.",
    "我这边无法复现。",
    "Я не смог воспроизвести.",
])
def test_structural_features_survive_without_lexical_cues(script_line):
    """With lexical features off, non-Latin text must still produce usable,
    finite, non-degenerate structural features."""
    import numpy as np
    f = LineFeaturizer(include_lexical=False)
    v = f.featurize(["> " + script_line, script_line])
    assert np.isfinite(v).all()
    assert (v[:, LEXICAL_INDICES] == 0).all()
    # quote depth must still distinguish the two lines
    depth_idx = FEATURE_NAMES.index("quote_depth_raw")
    assert v[0, depth_idx] == 1.0 and v[1, depth_idx] == 0.0


def test_quote_depth_is_language_independent():
    for text in ["hello", "こんにちは", "안녕하세요", "你好", "Привет"]:
        assert LineFeaturizer.quote_depth("> " + text)[0] == 1
        assert LineFeaturizer.quote_depth(">> " + text)[0] == 2
        assert LineFeaturizer.quote_depth("> > " + text)[0] == 2
        assert LineFeaturizer.quote_depth("| " + text)[0] == 1
        assert LineFeaturizer.quote_depth(text)[0] == 0
