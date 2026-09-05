"""The structural guarantee: a signature never precedes body text.

Substantiated claim: structure.  These tests fail if the constrained decoder is
ever reduced to a soft preference.
"""

from __future__ import annotations

import numpy as np
import pytest

from unquote.decode import (
    constrained_viterbi,
    default_transitions,
    enforce_structure,
    posterior_marginals,
)
from unquote.labels import NUM_ZONES, SIGNATURE_TAIL_ZONES, Zone, transition_mask


def _first_trailer(labels):
    return next((i for i, l in enumerate(labels) if Zone(l) in SIGNATURE_TAIL_ZONES), None)


def _body_after_trailer(labels):
    ft = _first_trailer(labels)
    if ft is None:
        return []
    return [i for i, l in enumerate(labels) if i > ft and Zone(l) == Zone.BODY]


@pytest.mark.parametrize("trailer", sorted(SIGNATURE_TAIL_ZONES))
def test_no_body_after_trailer_even_when_emissions_demand_it(trailer):
    """Overwhelming BODY evidence after a certain trailer must still be refused."""
    n = 8
    em = np.full((n, NUM_ZONES), -20.0)
    em[0:2, Zone.BODY] = 10.0
    em[2:4, int(trailer)] = 200.0     # trailer is certain
    em[4:6, Zone.BODY] = 150.0        # decoder is begged to emit BODY after it
    em[6:, Zone.QUOTE] = 10.0
    labels = constrained_viterbi(em, default_transitions(), enforce_tail=True)
    assert _first_trailer(labels) is not None, "trailer should have been emitted"
    assert _body_after_trailer(labels) == []


@pytest.mark.parametrize("trailer", sorted(SIGNATURE_TAIL_ZONES))
def test_trailer_quote_body_sneak_path_is_blocked(trailer):
    """A pairwise transition ban cannot stop TRAILER -> QUOTE -> BODY.

    Only the latched (zone, seen_trailer) state space can, so this is the test
    that distinguishes a real guarantee from a plausible-looking one.
    """
    n = 8
    em = np.full((n, NUM_ZONES), -20.0)
    em[0, Zone.BODY] = 10.0
    em[1:3, int(trailer)] = 200.0
    em[3, Zone.QUOTE] = 50.0
    em[4:6, Zone.BODY] = 150.0
    em[6:, Zone.QUOTE] = 10.0
    labels = constrained_viterbi(em, default_transitions(), enforce_tail=True)
    assert _body_after_trailer(labels) == []


def test_posterior_marginals_agree_with_the_decoder():
    """P(BODY) must be 0 exactly where BODY is structurally unreachable."""
    n = 8
    em = np.full((n, NUM_ZONES), -20.0)
    em[0:2, Zone.BODY] = 10.0
    em[2:4, Zone.SIGNATURE] = 200.0
    em[4:, Zone.QUOTE] = 10.0
    probs = posterior_marginals(em, default_transitions(), enforce_tail=True)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.isfinite(probs).all()
    assert probs[4:, Zone.BODY].max() < 1e-12


def test_enforce_structure_repairs_toward_body():
    """Repairing a foreign label sequence must never remove more text."""
    bad = [Zone.BODY, Zone.SIGNATURE, Zone.BODY, Zone.BODY]
    fixed = enforce_structure(bad)
    assert len(fixed) == len(bad)
    assert _body_after_trailer(fixed) == []
    # Repair may relabel toward BODY; it must not turn BODY into something removable.
    assert sum(1 for l in fixed if l == Zone.BODY) >= sum(1 for l in bad if l == Zone.BODY)


def test_decoder_handles_long_messages_without_recursion():
    rng = np.random.default_rng(0)
    em = rng.normal(size=(4096, NUM_ZONES))
    labels = constrained_viterbi(em, default_transitions(), enforce_tail=True)
    assert len(labels) == 4096
    assert _body_after_trailer(labels) == []


def test_empty_and_single_line_inputs():
    assert constrained_viterbi(np.zeros((0, NUM_ZONES))) == []
    assert len(constrained_viterbi(np.zeros((1, NUM_ZONES)))) == 1


# --- gold-data legality ------------------------------------------------------
# The CRF adds -1e4 to any transition the decoder forbids. If gold sequences
# contain such a transition, training is penalising the correct answer -- which
# is exactly what happened here until the composer's blank-line handling was
# fixed (2.31% of gold transitions were illegal, and the loss would not fall).

def _forbidden_in(labels):
    mask = transition_mask()
    return [(Zone(a).name, Zone(b).name)
            for a, b in zip(labels, labels[1:]) if not mask[int(a)][int(b)]]


def test_composer_never_emits_an_illegal_transition():
    from unquote.compose import ThreadComposer
    bad = []
    for e in ThreadComposer().compose_many(400, seed=11):
        bad.extend(_forbidden_in(e.labels))
    assert bad == [], f"composer emitted transitions the decoder forbids: {set(bad)}"


def test_damage_never_creates_an_illegal_transition():
    import random
    from unquote.compose import ThreadComposer
    from unquote.damage import apply_damage
    bad = []
    for i, e in enumerate(ThreadComposer().compose_many(150, seed=12)):
        bad.extend(_forbidden_in(apply_damage(e, random.Random(i), p=0.6).labels))
    assert bad == [], f"damage created transitions the decoder forbids: {set(bad)}"


def test_attribution_to_body_is_soft_not_hard():
    """Real mail contains ATTRIBUTION -> BODY (0.064% of transitions).

    Forbidding it outright would make the decoder relabel one of the two lines,
    and the cheap relabel is BODY -> QUOTE, i.e. body loss. It must therefore be
    discouraged by the transition prior, not made impossible.
    """
    assert transition_mask()[Zone.ATTRIBUTION][Zone.BODY] is True
    T = default_transitions()
    assert T[Zone.ATTRIBUTION][Zone.QUOTE] > T[Zone.ATTRIBUTION][Zone.BODY]
