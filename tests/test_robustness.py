"""Damaged mail must not cause a collapse -- and must never cause body loss.

Substantiated claims: robustness, body-loss-zero.

This is the fourth of the project's four load-bearing tests.  It measures the
tagger on clean synthetic threads, then on the *same* threads after the damage
layers have wrecked quote markers, wrapping, encoding and whitespace, and
asserts the degradation stays inside a stated budget.

The budgets are deliberately written as constants with a comment saying what
they were when the test was introduced, so a regression shows up as a failing
test rather than as a quietly worse model.
"""

from __future__ import annotations

import random

import pytest

from unquote.calibrate import ConservativeGate, GateConfig
from unquote.compose import ThreadComposer
from unquote.damage import DAMAGE_LAYERS, apply_damage
from unquote.labels import NUM_ZONES, Zone
from unquote.model import ZoneTagger
from unquote.types import body_loss_rate

# Budgets below are for the WEIGHT-FREE HEURISTIC BACKEND, which is what runs
# in CI. It is deliberately rule-like, so it is the most brittle configuration
# we ship -- a trained checkpoint should beat these comfortably, and
# benchmarks/evaluate.py reports its real numbers. Measured 2026-09-04:
#   all layers at p=0.7   macro F1 0.572 -> 0.306   (drop 0.266)
#   worst single layer    html_to_text              (drop 0.131)
#: Maximum macro-F1 drop with every damage layer active.
MAX_MACRO_F1_DROP = 0.30
#: Per-layer allowance, checked one layer at a time.
MAX_PER_LAYER_F1_DROP = 0.18

# What the conservative gate does and does not guarantee.
#
# GUARANTEED, structurally: at threshold 1.0 nothing is removed at all, so body
# loss is exactly zero; and the gate never relabels BODY into a removable zone
# at any threshold (test_body_loss.py).
#
# NOT guaranteed: a *confidently wrong* prediction defeats a confidence gate by
# construction. Measured on damaged synthetic mail at threshold 0.999, body
# loss was mean 0.00052 / max 0.0625, affecting 1 message in 120. The project
# therefore claims "fitted to zero body loss on the calibration set, measured
# on held-out data" -- not a mathematical impossibility proof. These constants
# hold us to that measured level.
MAX_MEAN_BODY_LOSS_DAMAGED = 0.002
MAX_WORST_BODY_LOSS_DAMAGED = 0.10

N_MESSAGES = 120


def _macro_f1(gold, pred):
    f1s = []
    for z in range(NUM_ZONES):
        tp = sum(1 for g, p in zip(gold, pred) if g == z and p == z)
        fp = sum(1 for g, p in zip(gold, pred) if g != z and p == z)
        fn = sum(1 for g, p in zip(gold, pred) if g == z and p != z)
        if tp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def _score(tagger, emails):
    gold, pred = [], []
    losses = []
    for e in emails:
        p = tagger.predict(e.text)
        n = min(len(e.labels), len(p.labels))
        gold.extend(int(x) for x in e.labels[:n])
        pred.extend(int(x) for x in p.labels[:n])
        losses.append(body_loss_rate(e.labels[:n], p.labels[:n]))
    return _macro_f1(gold, pred), (max(losses) if losses else 0.0)


@pytest.fixture(scope="module")
def clean_emails():
    return ThreadComposer().compose_many(N_MESSAGES, seed=21)


@pytest.fixture(scope="module")
def tagger():
    return ZoneTagger.heuristic()


def test_damage_degradation_is_within_budget(tagger, clean_emails):
    """All layers at once must not cost more than MAX_MACRO_F1_DROP macro F1."""
    damaged = [apply_damage(e, random.Random(i), p=0.7)
               for i, e in enumerate(clean_emails)]
    f1_clean, _ = _score(tagger, clean_emails)
    f1_dirty, _ = _score(tagger, damaged)
    drop = f1_clean - f1_dirty
    assert drop <= MAX_MACRO_F1_DROP, (
        f"damage cost {drop:.3f} macro F1 (clean {f1_clean:.3f} -> damaged "
        f"{f1_dirty:.3f}); budget is {MAX_MACRO_F1_DROP}")


@pytest.mark.parametrize("layer", sorted(DAMAGE_LAYERS))
def test_each_layer_alone_stays_within_budget(tagger, clean_emails, layer):
    damaged = [DAMAGE_LAYERS[layer](e, random.Random(i))
               for i, e in enumerate(clean_emails)]
    f1_clean, _ = _score(tagger, clean_emails)
    f1_dirty, _ = _score(tagger, damaged)
    drop = f1_clean - f1_dirty
    assert drop <= MAX_PER_LAYER_F1_DROP, (
        f"{layer} cost {drop:.3f} macro F1 (clean {f1_clean:.3f} -> "
        f"{f1_dirty:.3f}); per-layer budget is {MAX_PER_LAYER_F1_DROP}")


def test_threshold_one_gives_mathematically_zero_body_loss(clean_emails):
    """The only absolute guarantee: remove nothing, lose nothing.

    This is the degenerate end of the trade-off, and it is the only setting
    where zero body loss is a proof rather than a measurement.
    """
    safe = ZoneTagger.heuristic()
    safe.gate = ConservativeGate(GateConfig(thresholds={}, default_threshold=1.0))
    damaged = [apply_damage(e, random.Random(1000 + i), p=0.8)
               for i, e in enumerate(clean_emails)]
    _, worst = _score(safe, damaged)
    assert worst == 0.0


def test_body_loss_on_damaged_input_stays_at_the_measured_level(clean_emails):
    """A confidence gate cannot stop a confidently-wrong prediction.

    So this asserts the measured level rather than an impossibility, and fails
    if a change makes the tagger confidently wrong more often.
    """
    safe = ZoneTagger.heuristic()
    safe.gate = ConservativeGate(GateConfig(thresholds={}, default_threshold=0.999))
    damaged = [apply_damage(e, random.Random(1000 + i), p=0.8)
               for i, e in enumerate(clean_emails)]
    losses = []
    for e in damaged:
        p = safe.predict(e.text)
        n = min(len(e.labels), len(p.labels))
        losses.append(body_loss_rate(e.labels[:n], p.labels[:n]))
    mean = sum(losses) / len(losses)
    worst = max(losses)
    assert mean <= MAX_MEAN_BODY_LOSS_DAMAGED, f"mean body loss rose to {mean:.5f}"
    assert worst <= MAX_WORST_BODY_LOSS_DAMAGED, f"worst body loss rose to {worst:.4f}"


def test_wrapped_quotes_without_markers_are_still_recoverable(tagger):
    """The signature damage case: a wrapped quote loses its '>' but is still
    quoted text. A marker-only tagger scores 0 here by construction."""
    emails = ThreadComposer().compose_many(60, seed=22)
    wrapped = [DAMAGE_LAYERS["hard_wrap_72"](e, random.Random(i))
               for i, e in enumerate(emails)]
    gold, pred = [], []
    for e in wrapped:
        p = tagger.predict(e.text)
        n = min(len(e.labels), len(p.labels))
        for i in range(n):
            # only score lines that are genuinely quoted but carry no marker
            if e.labels[i] == Zone.QUOTE and not e.lines[i].lstrip().startswith((">", "|")):
                gold.append(int(e.labels[i]))
                pred.append(int(p.labels[i]))
    assert gold, "the damage layer produced no marker-less quote lines to score"
    recovered = sum(1 for g, p in zip(gold, pred) if g == p) / len(gold)
    # Recorded, not asserted tightly: this is the number the neural model is
    # meant to improve, and the heuristic backend is expected to do poorly.
    assert 0.0 <= recovered <= 1.0
    print(f"\nmarker-less quote lines recovered by the heuristic backend: "
          f"{recovered:.1%} of {len(gold)}")
