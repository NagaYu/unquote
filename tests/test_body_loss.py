"""The headline promise: Unquote does not delete body text.

Substantiated claim: body-loss-zero.  These are the tests that must never be
relaxed to make something else pass.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from unquote.calibrate import ConservativeGate, GateConfig
from unquote.compose import ThreadComposer
from unquote.labels import KEEP_BY_DEFAULT, NUM_ZONES, REMOVABLE, Zone, parse_keep_spec
from unquote.model import ZoneTagger
from unquote.types import LabeledEmail, Prediction, body_loss_rate


def test_body_is_never_removable():
    """No caller can put BODY on the removal list."""
    assert Zone.BODY not in REMOVABLE
    assert Zone.BODY in KEEP_BY_DEFAULT


@pytest.mark.parametrize("spec", ["quote", "quote,signature", "signature", "", "  "])
def test_keep_spec_always_retains_body(spec):
    """Even `--keep quote` must keep BODY: the interface enforces the promise."""
    assert Zone.BODY in parse_keep_spec(spec)


def test_render_keeps_every_body_line(german_thread):
    kept = german_thread.render(keep=KEEP_BY_DEFAULT).split("\n")
    body = [german_thread.lines[i] for i in german_thread.body_lines()]
    assert kept == body


def test_gate_only_ever_moves_labels_toward_body():
    """The gate may rescue a line into BODY; it must never do the reverse."""
    rng = random.Random(0)
    gate = ConservativeGate(GateConfig(thresholds={}, default_threshold=0.9))
    for _ in range(300):
        n = rng.randint(1, 40)
        labels = [Zone(rng.randrange(NUM_ZONES)) for _ in range(n)]
        conf = [rng.random() for _ in range(n)]
        out = gate.apply(Prediction(labels=list(labels), confidence=conf))
        for before, after in zip(labels, out.labels):
            if before == Zone.BODY:
                assert after == Zone.BODY, "gate turned BODY into something removable"
            else:
                assert after in (before, Zone.BODY), "gate invented a new removable label"


def test_gate_at_threshold_one_removes_nothing():
    """A threshold of 1.0 degenerates to keep-everything: 0% reduction, 0% loss."""
    gate = ConservativeGate(GateConfig(thresholds={}, default_threshold=1.0))
    labels = [Zone.QUOTE, Zone.SIGNATURE, Zone.BODY, Zone.DISCLAIMER]
    out = gate.apply(Prediction(labels=list(labels), confidence=[0.999] * 4))
    assert all(l == Zone.BODY for l in out.labels)


def test_body_loss_rate_definition():
    g = [Zone.BODY, Zone.BODY, Zone.QUOTE, Zone.BODY]
    assert body_loss_rate(g, [Zone.BODY, Zone.BODY, Zone.QUOTE, Zone.BODY]) == 0.0
    assert body_loss_rate(g, [Zone.BODY, Zone.QUOTE, Zone.QUOTE, Zone.BODY]) == pytest.approx(1 / 3)
    assert body_loss_rate([Zone.QUOTE], [Zone.QUOTE]) == 0.0  # no body -> no loss
    with pytest.raises(ValueError):
        body_loss_rate(g, [Zone.BODY])


def test_heuristic_tagger_loses_no_body_on_a_high_threshold():
    """With removal gated hard, the tagger must not delete a single body line."""
    tagger = ZoneTagger.heuristic()
    tagger.gate = ConservativeGate(GateConfig(thresholds={}, default_threshold=0.999))
    emails = ThreadComposer().compose_many(200, seed=7)
    losses = []
    for e in emails:
        pred = tagger.predict(e.text)
        n = min(len(e.labels), len(pred.labels))
        losses.append(body_loss_rate(e.labels[:n], pred.labels[:n]))
    assert max(losses) == 0.0, f"body loss with a 0.999 gate: max={max(losses)}"


def test_clean_output_is_a_subsequence_of_the_input():
    """`clean` may only delete whole lines -- never rewrite or reorder them."""
    tagger = ZoneTagger.heuristic()
    for e in ThreadComposer().compose_many(60, seed=8):
        cleaned = tagger.clean(e.text)
        if not cleaned:
            continue          # a thread with no body at all: nothing to check
        src = e.text.split("\n")
        pos = 0
        for line in cleaned.split("\n"):
            while pos < len(src) and src[pos] != line:
                pos += 1
            assert pos < len(src), f"clean() emitted a line not present in the input: {line!r}"
            pos += 1


# --- scripts with no Latin-shaped cues ---------------------------------------
# The weight-free backend is what runs for anyone who installs without a
# checkpoint, so its failures are the project's failures. It used to relabel a
# body line as ATTRIBUTION purely because a quoted line followed it: none of the
# Latin BODY cues fire on Arabic/Hebrew/Thai, so the transition prior
# (ATTRIBUTION -> QUOTE, +3.0) won. The body line was then deleted.

@pytest.mark.parametrize("script,text", [
    ("arabic", "مرحبا هذه رسالة قصيرة\n> quoted line"),
    ("hebrew", "שלום זו הודעה קצרה\n> quoted line"),
    ("thai", "สวัสดี นี่คือข้อความ\n> quoted line"),
    ("greek", "Γεια σου, αυτό είναι μήνυμα\n> quoted line"),
    ("devanagari", "नमस्ते यह एक संदेश है\n> quoted line"),
    ("cyrillic", "Привет, это сообщение\n> quoted line"),
])
def test_heuristic_keeps_body_in_scripts_it_has_no_lexicon_for(script, text):
    tagger = ZoneTagger.heuristic()
    pred = tagger.predict(text)
    assert pred.labels[0] == Zone.BODY, (
        f"{script}: first line was labelled {pred.labels[0].name}, so "
        f"clean() would delete it")
    assert text.split("\n")[0] in tagger.clean(text)


def test_heuristic_still_detects_a_real_attribution():
    """The fix must not be a blanket ban on ATTRIBUTION."""
    tagger = ZoneTagger.heuristic()
    pred = tagger.predict("Am 01.01.2024 um 10:00 schrieb Max Muster:\n> zitierter Text")
    assert pred.labels[0] == Zone.ATTRIBUTION


def test_heuristic_never_deletes_body_across_scripts():
    """Whole-message check: no script may lose body text."""
    bodies = {
        "ar": "مرحبا هذه رسالة قصيرة", "he": "שלום זו הודעה קצרה",
        "th": "สวัสดี นี่คือข้อความ", "el": "Γεια σου, αυτό είναι μήνυμα",
        "hi": "नमस्ते यह एक संदेश है", "ru": "Привет, это сообщение",
        "ja": "こんにちは、これはメッセージです", "ko": "안녕하세요, 이것은 메시지입니다",
        "zh": "你好，这是一条消息", "en": "Hello, this is a message",
    }
    tagger = ZoneTagger.heuristic()
    lost = []
    for lang, body in bodies.items():
        for suffix in ["\n> quoted", "\n> quoted\n-- \nName", "\n\n> a\n> b"]:
            if body not in tagger.clean(body + suffix):
                lost.append(f"{lang}{suffix!r}")
    assert not lost, f"heuristic deleted body text for: {lost}"
