"""Shared fixtures.  Tests must run with no trained weights and no network."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unquote.labels import Zone  # noqa: E402
from unquote.types import LabeledEmail  # noqa: E402


@pytest.fixture
def german_thread() -> LabeledEmail:
    """A German Thunderbird reply: body, attribution, nested quote, signature."""
    lines = [
        "Hallo zusammen,",
        "",
        "danke fuer den Patch. Ich habe ihn auf dem Release-Branch getestet und",
        "der Fehler tritt nur unter hoher Last auf.",
        "",
        "Am 01.01.2024 um 10:00 schrieb Max Muster:",
        "> Ich habe das Problem reproduziert.",
        "> Der Stacktrace zeigt auf die Socket-Timeout-Aenderung.",
        ">> Das war schon vorher so.",
        "",
        "-- ",
        "Erika Beispiel",
        "+49 555 0134",
    ]
    labels = [
        Zone.BODY, Zone.BODY, Zone.BODY, Zone.BODY, Zone.BODY,
        Zone.ATTRIBUTION, Zone.QUOTE, Zone.QUOTE, Zone.QUOTE, Zone.QUOTE,
        Zone.SIGNATURE, Zone.SIGNATURE, Zone.SIGNATURE,
    ]
    return LabeledEmail(lines=lines, labels=labels,
                        meta={"language": "de", "client": "thunderbird", "source": "synthetic"})


@pytest.fixture
def japanese_inline_reply() -> LabeledEmail:
    """A Japanese inline reply: BODY appears *after* QUOTE, which is the case
    marker-based tools get wrong."""
    lines = [
        "田中です。コメントします。",
        "",
        "2024年1月1日(月) 10:00 山田花子さんは書きました:",
        "> ビルドが失敗します。",
        "こちらでは再現しませんでした。",
        "> ログを添付します。",
        "ありがとうございます。確認します。",
        "",
        "iPhoneから送信",
    ]
    labels = [
        Zone.BODY, Zone.BODY, Zone.ATTRIBUTION, Zone.QUOTE, Zone.BODY,
        Zone.QUOTE, Zone.BODY, Zone.BODY, Zone.MOBILE_FOOTER,
    ]
    return LabeledEmail(lines=lines, labels=labels,
                        meta={"language": "ja", "client": "mobile_ios", "source": "synthetic"})
