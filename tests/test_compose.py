"""The synthetic generator is the ground truth; it has to be trustworthy.

Substantiated claims: multilingual, structure.
"""

from __future__ import annotations

import random
from collections import Counter

import pytest

from unquote.compose import (
    ATTRIBUTION_TEMPLATES, DEFAULT_CLIENTS, DEFAULT_LANGUAGES, ThreadComposer,
    describe_distribution,
)
from unquote.features import FEATURE_NAMES, LineFeaturizer
from unquote.labels import Zone

_F = LineFeaturizer()
_ATTR = FEATURE_NAMES.index("lex_attribution")
_BANNER = FEATURE_NAMES.index("lex_forward_banner")
_HEADER = FEATURE_NAMES.index("lex_forward_header")


def test_generation_is_deterministic():
    a = ThreadComposer().compose_many(120, seed=3)
    b = ThreadComposer().compose_many(120, seed=3)
    assert [e.text for e in a] == [e.text for e in b]
    assert [e.labels for e in a] == [e.labels for e in b]


def test_every_language_and_client_has_templates():
    for lang in DEFAULT_LANGUAGES:
        assert lang in ATTRIBUTION_TEMPLATES, f"no attribution templates for {lang}"
        for client in DEFAULT_CLIENTS:
            assert ATTRIBUTION_TEMPLATES[lang].get(client), \
                f"no {client} template for {lang}"


def test_corpus_covers_every_zone_and_language():
    dist = describe_distribution(ThreadComposer().compose_many(500, seed=4))
    assert set(dist["language"]) == set(DEFAULT_LANGUAGES)
    assert set(dist["client"]) == set(DEFAULT_CLIENTS)
    for z in Zone:
        assert dist["zone_lines"][z.name] > 0, f"no {z.name} lines generated"


def test_lines_and_labels_stay_aligned():
    for e in ThreadComposer().compose_many(300, seed=5):
        assert len(e.lines) == len(e.labels)
        assert e.lines, "composer produced an empty message"


def test_generated_attributions_are_detectable():
    """A template the featuriser cannot see is a silently corrupt corpus.

    This closed the loop that found three real pattern bugs: a Korean banner
    written as a character class, a missing bare-Russian form, and a missing
    Italian "Sent:" header key.
    """
    hits = Counter()
    total = Counter()
    for e in ThreadComposer().compose_many(400, seed=6):
        v = _F.featurize(e.lines)
        lang = e.meta["language"]
        for i, (text, lab) in enumerate(zip(e.lines, e.labels)):
            if lab == Zone.ATTRIBUTION and text.strip():
                total[lang] += 1
                if v[i][_ATTR] > 0 or v[i][_BANNER] > 0 or v[i][_HEADER] > 0:
                    hits[lang] += 1
    assert sum(total.values()) > 0
    rate = sum(hits.values()) / sum(total.values())
    worst = min((hits[l] / total[l], l) for l in total if total[l] >= 10)
    assert rate >= 0.97, f"only {rate:.1%} of generated attributions are detectable"
    assert worst[0] >= 0.85, f"language {worst[1]!r} detects only {worst[0]:.1%}"


def test_inline_replies_put_body_after_quote():
    """The layout rule-based tools break on must actually occur in the corpus."""
    found = 0
    for e in ThreadComposer().compose_many(600, seed=7):
        seen_quote = False
        for lab in e.labels:
            if lab == Zone.QUOTE:
                seen_quote = True
            elif lab == Zone.BODY and seen_quote:
                found += 1
                break
    assert found >= 30, f"only {found}/600 threads have BODY after QUOTE"


def test_quoted_signatures_are_labelled_quote_not_signature():
    """Convention: everything inside a quote collapses to QUOTE."""
    for e in ThreadComposer().compose_many(400, seed=8):
        for text, lab in zip(e.lines, e.labels):
            if text.lstrip().startswith((">", "|")) and text.strip() not in (">", "|"):
                assert lab in (Zone.QUOTE, Zone.ATTRIBUTION, Zone.FORWARD_HEADER), \
                    f"quoted line labelled {lab.name}: {text!r}"


def test_no_real_contact_details_are_generated():
    """Every identity must be synthetic: reserved domains and the 555 range."""
    import re
    email_re = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
    for e in ThreadComposer().compose_many(400, seed=9):
        for line in e.lines:
            for addr in email_re.findall(line):
                assert addr.endswith(("example.com", "example.org", "example.net")), \
                    f"non-reserved address generated: {addr}"
            # Only flag tokens that read as phone numbers, not dates: an
            # international prefix, or an explicit Tel/Phone label.
            for m in re.findall(r"(?:(?:\+\d{1,3}[ .-]?)|(?i:tel|phone|mobile)[:.]?\s*)"
                                r"[\d][\d\s().-]{5,}", line):
                digits = re.sub(r"\D", "", m)
                if len(digits) >= 8:
                    assert "555" in m, f"phone-shaped token outside the 555 range: {m!r}"
