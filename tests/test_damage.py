"""Damage layers must batter the surface without ever losing body text.

Substantiated claims: robustness, body-loss-zero.
"""

from __future__ import annotations

import random
import re

import pytest

from unquote.damage import DAMAGE_LAYERS, apply_damage, assert_body_preserved
from unquote.labels import Zone
from unquote.types import LabeledEmail

EXPECTED_LAYERS = {
    "hard_wrap_72", "quote_marker_loss", "quote_marker_multiplication",
    "html_to_text", "mojibake", "blank_line_noise", "link_expansion",
    "table_collapse", "trailing_whitespace", "unicode_lookalike",
}


def test_all_required_layers_present():
    assert EXPECTED_LAYERS <= set(DAMAGE_LAYERS)


@pytest.mark.parametrize("layer", sorted(EXPECTED_LAYERS))
def test_layer_preserves_line_label_alignment(layer, german_thread):
    for seed in range(20):
        out = DAMAGE_LAYERS[layer](german_thread, random.Random(seed))
        assert len(out.lines) == len(out.labels), f"{layer} desynced lines and labels"


@pytest.mark.parametrize("layer", sorted(EXPECTED_LAYERS))
def test_layer_never_loses_body_text(layer, german_thread):
    for seed in range(20):
        out = DAMAGE_LAYERS[layer](german_thread, random.Random(seed))
        assert_body_preserved(german_thread, out)


def test_apply_damage_is_body_safe_over_many_seeds(german_thread, japanese_inline_reply):
    for base in (german_thread, japanese_inline_reply):
        for seed in range(250):
            out = apply_damage(base, random.Random(seed), p=0.6)
            assert len(out.lines) == len(out.labels)
            assert_body_preserved(base, out)


def test_apply_damage_records_what_it_did(german_thread):
    out = apply_damage(german_thread, random.Random(3), layers=["hard_wrap_72"], p=1.0)
    assert "hard_wrap_72" in out.meta.get("damage", [])


def test_hard_wrap_actually_destroys_quote_markers():
    """The point of hard_wrap_72: continuation lines lose their '>' but keep
    the QUOTE label.  If this stops happening, the model is being trained on an
    unrealistically easy corpus."""
    long_quote = "> " + ("Ich habe das Problem reproduziert und es tritt ausschliesslich "
                         "unter hoher Last auf, der Stacktrace zeigt stets auf denselben Aufruf. ") * 2
    email = LabeledEmail(lines=["Kurzer Kommentar.", long_quote],
                         labels=[Zone.BODY, Zone.QUOTE], meta={"language": "de"})
    lost = total = 0
    for seed in range(100):
        out = DAMAGE_LAYERS["hard_wrap_72"](email, random.Random(seed))
        for text, label in zip(out.lines, out.labels):
            if label == Zone.QUOTE and text.strip():
                total += 1
                if not text.lstrip().startswith((">", "|")):
                    lost += 1
    assert total > 0
    assert lost / total > 0.25, "hard wrapping is not destroying quote markers"


def test_damage_does_not_delete_body_lines_outright(german_thread):
    n_body = sum(1 for l in german_thread.labels if l == Zone.BODY)
    for seed in range(100):
        out = apply_damage(german_thread, random.Random(seed), p=1.0)
        assert sum(1 for l in out.labels if l == Zone.BODY) >= n_body - 0, \
            "a damage layer deleted a body line"
