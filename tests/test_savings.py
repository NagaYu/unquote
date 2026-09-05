"""Token and cost accounting must be honest about being an estimate.

Substantiated claim: token-reduction.
"""

from __future__ import annotations

import pytest

from unquote.savings import (
    CHARS_PER_TOKEN, HEURISTIC_MEAN_ABS_ERROR, MODEL_PRICES, PRICE_SOURCES,
    PRICES_AS_OF, TokenSavingsReporter, calibration_report, count_tokens,
)


def test_prices_carry_an_as_of_date_and_a_source():
    assert PRICES_AS_OF
    assert PRICE_SOURCES
    for family in ("claude-*", "gpt-*", "gemini-*"):
        assert family in PRICE_SOURCES
        assert "http" in PRICE_SOURCES[family] or "pricing" in PRICE_SOURCES[family]


def test_unknown_model_refuses_rather_than_inventing_a_price():
    with pytest.raises(ValueError, match="no verified price"):
        TokenSavingsReporter(model="definitely-not-a-real-model")
    # ...unless the caller supplies one explicitly.
    r = TokenSavingsReporter(model="definitely-not-a-real-model", price_per_mtok_usd=1.0)
    assert r.price == 1.0


def test_cjk_is_not_priced_like_english():
    """chars/4 would understate CJK by ~3x; the estimator must not do that."""
    latin = "the quick brown fox jumps over the lazy dog"
    cjk = "这是一个测试我们要对中文文本进行分词处理"
    assert CHARS_PER_TOKEN["cjk"] < CHARS_PER_TOKEN["latin"]
    per_char_latin = count_tokens(latin) / len(latin)
    per_char_cjk = count_tokens(cjk) / len(cjk)
    assert per_char_cjk > 1.8 * per_char_latin


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_inputs(text):
    assert count_tokens(text) == 0


def test_a_newline_costs_a_token():
    """tiktoken charges 1 token for "\n"; the estimate must not treat it as free,
    or quoted blocks (which are mostly short lines) look cheaper than they are."""
    assert count_tokens("\n") >= 1


def test_reduction_and_cost_are_consistent():
    r = TokenSavingsReporter(model="claude-sonnet-5")
    rep = r.report("a\n" * 100, "a\n" * 10)
    assert rep.removed_tokens == rep.original_tokens - rep.kept_tokens
    assert 0.0 < rep.reduction_rate < 1.0
    assert rep.cost_saved_usd == pytest.approx(
        rep.cost_original_usd - rep.cost_kept_usd, rel=1e-9)


def test_report_states_its_limitations():
    r = TokenSavingsReporter()
    text = r.format_report(r.report("x " * 500, "x " * 50))
    assert "Input tokens only" in text
    assert "caching" in text
    assert "estimate" in text


def test_calibration_is_measured_not_asserted():
    """The error band must come from a live measurement when possible."""
    out = calibration_report()
    assert "tiktoken" in out
    if "unavailable" not in out:
        assert "mean absolute error" in out
    assert 0.0 < HEURISTIC_MEAN_ABS_ERROR < 0.30


def test_unknown_tokenizer_is_rejected():
    with pytest.raises(ValueError, match="unknown tokenizer"):
        count_tokens("hi", "magic")
