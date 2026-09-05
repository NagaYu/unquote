"""Constrained sequence decoding: the layer that turns tendencies into guarantees.

A line tagger that merely *scores* zones will, on some unlucky message, emit
``SIGNATURE`` and then go back to ``BODY``.  That is not a rare cosmetic bug: it
is exactly the failure that deletes a sentence of the author's prose, because a
downstream renderer keeps only ``BODY``.  This module removes that failure mode
by construction rather than by threshold tuning.

Two mechanisms do the work:

1. **Pairwise legality.**  :func:`unquote.labels.transition_mask` and
   :func:`unquote.labels.start_mask` are always folded into the lattice as
   ``-inf`` entries, so an illegal adjacent pair or an illegal first label can
   never appear in the returned path, whatever the network scored.

2. **The ``seen_trailer`` latch.**  Pairwise bans cannot express "a signature
   only occurs on the tail side of a message" -- they cannot stop
   ``SIGNATURE -> QUOTE -> BODY``.  So the decoder runs over the *augmented*
   state space ``(zone, seen_trailer)`` with ``seen_trailer in {0, 1}``.  The
   latch flips to 1 the instant a zone in
   :data:`~unquote.labels.SIGNATURE_TAIL_ZONES` is emitted and never resets; in
   the latched half ``BODY`` carries ``-inf``.  "No body text after a
   signature/disclaimer/mobile footer" therefore has no representation in the
   search space at all.

:func:`posterior_marginals` runs forward-backward over that *same* lattice, so
the probabilities :class:`~unquote.calibrate.ConservativeGate` calibrates are
consistent with what :func:`constrained_viterbi` can actually emit: if ``BODY``
is structurally impossible at line *i*, ``P(BODY at i)`` is exactly ``0.0``,
not merely small.

Claims substantiated here
-------------------------
* **structure** -- illegal label sequences are unreachable, not unlikely.
* **body-loss-zero** -- the tail latch and :func:`enforce_structure`'s
  repair direction (always *towards* ``BODY``, never away from it) are the two
  places where structure is traded in favour of keeping the author's text.
* **speed** -- iterative max-plus / log-sum-exp dynamic programming over 16
  states, pure numpy, no recursion; a 4096-line message decodes in tens of
  milliseconds.
* **robustness** -- ``NaN``/``+inf`` inputs are sanitised, and a lattice with no
  legal path degrades to the unconstrained argmax with a logged warning instead
  of raising or returning ``NaN``.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .labels import (
    NUM_ZONES,
    SIGNATURE_TAIL_ZONES,
    Zone,
    start_mask,
    transition_mask,
)

LOGGER = logging.getLogger(__name__)

__all__ = [
    "constrained_viterbi",
    "posterior_marginals",
    "enforce_structure",
    "viterbi_score",
    "default_transitions",
    "NEG_INF",
    "MAX_SCORE",
]

#: The value used for "structurally impossible".  Kept as a module constant so
#: tests and downstream code can assert against the same object.
NEG_INF: float = float("-inf")

#: Finite ceiling that ``+inf`` emissions are clipped to.  ``+inf`` anywhere in
#: the lattice would produce ``inf - inf = nan`` inside log-sum-exp, so it is
#: replaced by a score no realistic model can reach.
MAX_SCORE: float = 1e30

# Weights used by :func:`enforce_structure`; see its docstring.
_REPAIR_KEEP: float = 0.0
_REPAIR_TO_BODY: float = -1.0
_REPAIR_TO_OTHER: float = -1.5


# ---------------------------------------------------------------------------
# Cached structural tables (cheap, but hit once per decoded message)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _legal_transitions() -> np.ndarray:
    """``(Z, Z)`` boolean: ``[a, b]`` is True when ``b`` may follow ``a``."""
    arr = np.asarray(transition_mask(), dtype=bool)
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=1)
def _legal_starts() -> np.ndarray:
    """``(Z,)`` boolean: which zones may occupy line 0."""
    arr = np.asarray(start_mask(), dtype=bool)
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=1)
def _tail_flags() -> np.ndarray:
    """``(Z,)`` boolean: which zones latch ``seen_trailer`` to 1."""
    arr = np.array([Zone(z) in SIGNATURE_TAIL_ZONES for z in range(NUM_ZONES)], dtype=bool)
    arr.setflags(write=False)
    return arr


# ---------------------------------------------------------------------------
# Numerics helpers
# ---------------------------------------------------------------------------


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    """Numerically safe log-sum-exp that maps an all ``-inf`` slice to ``-inf``.

    ``numpy``'s naive formulation yields ``nan`` for such a slice (``-inf`` minus
    ``-inf``); this variant substitutes a zero shift there and restores ``-inf``
    afterwards.
    """
    m = np.max(a, axis=axis, keepdims=True)
    finite = np.isfinite(m)
    shift = np.where(finite, m, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(np.sum(np.exp(a - shift), axis=axis, keepdims=True)) + shift
    out = np.where(finite, out, NEG_INF)
    return np.squeeze(out, axis=axis)


def _sanitize(matrix: np.ndarray, what: str) -> np.ndarray:
    """Return a float64 copy with ``NaN`` -> ``-inf`` and ``+inf`` -> :data:`MAX_SCORE`."""
    out = np.array(matrix, dtype=np.float64, copy=True)
    bad = np.isnan(out)
    if bad.any():
        LOGGER.warning("%s contained %d NaN score(s); treating them as -inf", what, int(bad.sum()))
        out[bad] = NEG_INF
    pos = np.isposinf(out)
    if pos.any():
        LOGGER.warning(
            "%s contained %d +inf score(s); clipping to %g to keep log-sum-exp finite",
            what,
            int(pos.sum()),
            MAX_SCORE,
        )
        out[pos] = MAX_SCORE
    return out


# ---------------------------------------------------------------------------
# Lattice construction
# ---------------------------------------------------------------------------


def _prepare_emissions(
    emissions: np.ndarray, blank_lines: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate/sanitise emissions and apply the blank-line neutralisation.

    Returns ``(raw, effective)`` -- ``raw`` is the sanitised input (used for the
    unconstrained-argmax fallback) and ``effective`` has every blank row replaced
    by an all-zero row.
    """
    em = np.asarray(emissions)
    if em.ndim != 2:
        raise ValueError(f"emissions must be 2-D (n, {NUM_ZONES}), got shape {em.shape}")
    if em.shape[1] != NUM_ZONES:
        raise ValueError(f"emissions must have {NUM_ZONES} columns, got {em.shape[1]}")
    raw = _sanitize(em, "emissions")
    effective = raw
    if blank_lines is not None:
        blanks = np.asarray(blank_lines)
        if blanks.shape != (raw.shape[0],):
            raise ValueError(
                f"blank_lines must have shape ({raw.shape[0]},), got {blanks.shape}"
            )
        blanks = blanks.astype(bool)
        if blanks.any():
            effective = raw.copy()
            effective[blanks, :] = 0.0
    return raw, effective


def _prepare_transitions(transitions: Optional[np.ndarray]) -> np.ndarray:
    """Return the ``(Z, Z)`` additive score matrix with illegal pairs at ``-inf``."""
    if transitions is None:
        base = np.zeros((NUM_ZONES, NUM_ZONES), dtype=np.float64)
    else:
        tr = np.asarray(transitions)
        if tr.shape != (NUM_ZONES, NUM_ZONES):
            raise ValueError(
                f"transitions must have shape ({NUM_ZONES}, {NUM_ZONES}), got {tr.shape}"
            )
        base = _sanitize(tr, "transitions")
    legal = _legal_transitions()
    out = np.where(legal, base, NEG_INF)
    return out


def _prepare_start(start_mask_: Optional[np.ndarray]) -> np.ndarray:
    """Return a ``(Z,)`` additive start score, ``-inf`` where a start is illegal.

    The contract-mandated :func:`unquote.labels.start_mask` is *always* applied.
    A caller-supplied ``start_mask_`` narrows it further:

    * a boolean array is a legality mask;
    * a float array is an additive log-prior whose non-finite entries mean
      "illegal" (so ``-inf`` works as a mask there too).

    If intersecting with the default leaves nothing legal, the caller's explicit
    intent wins and a warning is logged -- silently returning "no legal path"
    would be a worse failure than honouring an unusual override.
    """
    default = _legal_starts()
    scores = np.zeros(NUM_ZONES, dtype=np.float64)
    if start_mask_ is None:
        return np.where(default, scores, NEG_INF)

    sm = np.asarray(start_mask_)
    if sm.shape != (NUM_ZONES,):
        raise ValueError(f"start_mask_ must have shape ({NUM_ZONES},), got {sm.shape}")
    if sm.dtype == bool:
        caller_legal = sm.copy()
    elif np.issubdtype(sm.dtype, np.floating):
        clean = _sanitize(sm, "start_mask_")
        caller_legal = np.isfinite(clean)
        scores = np.where(caller_legal, clean, 0.0)
    else:  # integer / object: treat non-zero as legal
        caller_legal = sm.astype(bool)

    combined = default & caller_legal
    if not combined.any():
        LOGGER.warning(
            "start_mask_ has no overlap with labels.start_mask(); honouring the "
            "caller's mask alone so decoding still has a legal start"
        )
        combined = caller_legal
    return np.where(combined, scores, NEG_INF)


def _build_lattice(
    emissions: np.ndarray,
    transitions: Optional[np.ndarray],
    *,
    enforce_tail: bool,
    start_mask_: Optional[np.ndarray],
    blank_lines: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Assemble the augmented ``(zone, seen_trailer)`` lattice.

    State ``k`` encodes ``seen_trailer * NUM_ZONES + zone``.  With
    ``enforce_tail=False`` only the ``seen_trailer == 0`` half exists and the
    latch is not applied, leaving the plain pairwise-constrained lattice.

    A state is *valid* when it is reachable under the latch semantics
    ``s_i = s_{i-1} | is_tail(z_i)``:

    * ``(1, BODY)``   -- invalid: this is the "no body after a trailer" rule;
    * ``(0, TAIL_Z)`` -- invalid: emitting a trailer must have latched;
    * everything else is valid.
    """
    raw, eff = _prepare_emissions(emissions, blank_lines)
    n = raw.shape[0]
    z = NUM_ZONES
    base_trans = _prepare_transitions(transitions)
    start_scores = _prepare_start(start_mask_)
    tail = _tail_flags()

    s_dim = 2 if enforce_tail else 1
    k = s_dim * z

    # --- valid states -----------------------------------------------------
    valid = np.ones(k, dtype=bool)
    if enforce_tail:
        for zone in range(z):
            if tail[zone]:
                valid[0 * z + zone] = False  # a trailer always latches
            if zone == int(Zone.BODY):
                valid[1 * z + zone] = False  # BODY is -inf in the latched half

    # --- emissions --------------------------------------------------------
    e_aug = np.tile(eff, (1, s_dim)) if s_dim > 1 else eff.copy()
    e_aug[:, ~valid] = NEG_INF

    # --- transitions ------------------------------------------------------
    a = np.full((k, k), NEG_INF, dtype=np.float64)
    for s_prev in range(s_dim):
        for s_new in range(s_dim):
            rows = slice(s_prev * z, (s_prev + 1) * z)
            cols = slice(s_new * z, (s_new + 1) * z)
            if enforce_tail:
                # the latch update: s_new must equal s_prev | is_tail(z_new)
                reachable = (s_prev | tail.astype(np.int64)) == s_new
            else:
                reachable = np.ones(z, dtype=bool)
            block = np.where(reachable[None, :], base_trans, NEG_INF)
            a[rows, cols] = block
    a[~valid, :] = NEG_INF
    a[:, ~valid] = NEG_INF

    # --- start ------------------------------------------------------------
    start = np.full(k, NEG_INF, dtype=np.float64)
    for zone in range(z):
        s0 = int(tail[zone]) if enforce_tail else 0
        start[s0 * z + zone] = start_scores[zone]
    start[~valid] = NEG_INF

    return {
        "raw": raw,
        "emissions": e_aug,
        "transitions": a,
        "start": start,
        "valid": valid,
        "n": n,
        "k": k,
        "s_dim": s_dim,
    }


def _unconstrained_argmax(raw: np.ndarray) -> List[Zone]:
    """Row-wise argmax of the raw emissions -- the graceful-degradation path."""
    return [Zone(int(i)) for i in np.argmax(raw, axis=1)]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def constrained_viterbi(
    emissions: np.ndarray,
    transitions: Optional[np.ndarray] = None,
    *,
    enforce_tail: bool = True,
    start_mask_: Optional[np.ndarray] = None,
    blank_lines: Optional[np.ndarray] = None,
) -> List[Zone]:
    """Decode the highest-scoring *legal* zone sequence for one message.

    Substantiates: structure, body-loss-zero, speed, robustness

    Parameters
    ----------
    emissions:
        ``(n, NUM_ZONES)`` array of per-line log-scores.  Only differences
        within a row matter; the array need not be normalised.
    transitions:
        Optional ``(NUM_ZONES, NUM_ZONES)`` additive log-scores where
        ``[a, b]`` scores "``b`` follows ``a``".  ``None`` means zeros (no
        pairwise preference).  :func:`default_transitions` supplies a
        hand-set prior for the weight-free heuristic backend.  Whatever is
        passed, the ``-inf`` masks from :func:`unquote.labels.transition_mask`
        and :func:`unquote.labels.start_mask` are added on top; a caller
        cannot buy its way past legality with a large score.
    enforce_tail:
        When True (the default) the search runs over the augmented state space
        ``(zone, seen_trailer)``.  ``seen_trailer`` starts at 0, latches to 1
        the moment a zone in
        :data:`~unquote.labels.SIGNATURE_TAIL_ZONES` (``SIGNATURE``,
        ``DISCLAIMER``, ``MOBILE_FOOTER``) is emitted, and never resets.  In the
        latched half ``BODY`` scores ``-inf``.  A path that puts body text after
        a signature is therefore not merely improbable -- it does not exist in
        the lattice, so no emission matrix, however confident, can produce one.
        Set False only to study the unconstrained behaviour; pairwise legality
        still applies.
    start_mask_:
        Optional ``(NUM_ZONES,)`` restriction on the first line's label.  A
        boolean array is a legality mask; a float array is an additive
        log-prior whose ``-inf`` entries also mean "illegal".  It *narrows*
        :func:`unquote.labels.start_mask` rather than replacing it (see
        :func:`_prepare_start` for the degenerate-overlap case).
    blank_lines:
        Optional ``(n,)`` boolean array marking blank/whitespace-only lines.
        Every row it marks is replaced by an all-zero (uniform) emission row
        before decoding.  Because a uniform row adds the same constant to every
        zone, a blank line can never *drive* a zone change; it is decided purely
        by the surrounding transitions.  Ties in the dynamic program are broken
        in favour of staying in the current zone, so a neutralised blank line
        inherits the label of the run it sits in instead of snapping to zone 0.
        The raw emissions are left untouched for the fallback path.

    Returns
    -------
    list of :class:`~unquote.labels.Zone`, length ``n``.

    Notes
    -----
    The dynamic program is iterative (no recursion) and costs
    ``O(n * (2 * NUM_ZONES) ** 2)`` -- 16 states for the default
    ``enforce_tail=True``.  ``n = 4096`` is a few tens of milliseconds.

    If every path through the lattice is masked out -- only possible when a
    caller supplies an emission matrix that is ``-inf`` somewhere essential --
    the function logs a warning and returns the unconstrained row-wise argmax
    rather than raising or returning ``NaN``.
    """
    lat = _build_lattice(
        emissions,
        transitions,
        enforce_tail=enforce_tail,
        start_mask_=start_mask_,
        blank_lines=blank_lines,
    )
    n, k = lat["n"], lat["k"]
    if n == 0:
        return []

    e_aug: np.ndarray = lat["emissions"]
    a: np.ndarray = lat["transitions"]
    raw: np.ndarray = lat["raw"]

    delta = lat["start"] + e_aug[0]
    backptr = np.zeros((n, k), dtype=np.int16)
    self_idx = np.arange(k)

    for i in range(1, n):
        # max-plus product; -inf + -inf stays -inf and never becomes NaN
        scores = delta[:, None] + a
        best = scores.max(axis=0)
        idx = scores.argmax(axis=0)
        # Deterministic tie-break: prefer the self-loop.  For every valid state
        # the same-zone predecessor is the state itself (staying in a zone never
        # changes the latch), so the diagonal is exactly that candidate.
        diag = np.diagonal(scores)
        stay = (diag == best) & np.isfinite(diag)
        backptr[i] = np.where(stay, self_idx, idx)
        delta = best + e_aug[i]

    if not np.isfinite(delta).any():
        LOGGER.warning(
            "constrained_viterbi: no legal path through the lattice for a "
            "%d-line message; falling back to the unconstrained argmax",
            n,
        )
        return _unconstrained_argmax(raw)

    state = int(np.argmax(delta))
    path = np.empty(n, dtype=np.int64)
    for i in range(n - 1, 0, -1):
        path[i] = state
        state = int(backptr[i, state])
    path[0] = state

    zones = path % NUM_ZONES
    return [Zone(int(z)) for z in zones]


def posterior_marginals(
    emissions: np.ndarray,
    transitions: Optional[np.ndarray] = None,
    **kw: Any,
) -> np.ndarray:
    """Per-line zone probabilities from constrained forward-backward.

    Substantiates: structure, body-loss-zero, robustness

    Runs the sum-product analogue of :func:`constrained_viterbi` over the *same*
    augmented ``(zone, seen_trailer)`` lattice -- in log space with a safe
    log-sum-exp -- then marginalises ``seen_trailer`` out and exponentiates.

    Sharing the lattice is the whole point.  The
    :class:`~unquote.calibrate.ConservativeGate` calibrates thresholds on these
    numbers and then trusts the Viterbi path, so the two must agree about what
    is possible.  If ``BODY`` is structurally impossible at line *i* (a
    signature block already started), ``result[i, BODY]`` is exactly ``0.0``
    rather than a small non-zero mass that the gate would waste budget on.

    Parameters
    ----------
    emissions, transitions:
        As for :func:`constrained_viterbi`.
    **kw:
        ``enforce_tail``, ``start_mask_`` and ``blank_lines``, forwarded to the
        lattice builder with the same meaning and defaults.  Any other keyword
        raises ``TypeError`` -- silently ignoring a misspelled ``enforce_tail``
        would quietly disable the guarantee.

    Returns
    -------
    ``(n, NUM_ZONES)`` float64 array whose rows sum to 1.

    Notes
    -----
    Degenerate lattice (partition function ``-inf``, i.e. no legal path at all):
    logs a warning and returns a plain row-wise softmax of the raw emissions, so
    callers always get a valid probability matrix.
    """
    unknown = set(kw) - {"enforce_tail", "start_mask_", "blank_lines"}
    if unknown:
        raise TypeError(f"posterior_marginals() got unexpected keyword(s): {sorted(unknown)}")
    enforce_tail = bool(kw.get("enforce_tail", True))
    start_mask_ = kw.get("start_mask_")
    blank_lines = kw.get("blank_lines")

    lat = _build_lattice(
        emissions,
        transitions,
        enforce_tail=enforce_tail,
        start_mask_=start_mask_,
        blank_lines=blank_lines,
    )
    n, k = lat["n"], lat["k"]
    if n == 0:
        return np.zeros((0, NUM_ZONES), dtype=np.float64)

    e_aug: np.ndarray = lat["emissions"]
    a: np.ndarray = lat["transitions"]
    raw: np.ndarray = lat["raw"]
    s_dim: int = lat["s_dim"]

    # forward
    alpha = np.full((n, k), NEG_INF, dtype=np.float64)
    alpha[0] = lat["start"] + e_aug[0]
    for i in range(1, n):
        alpha[i] = _logsumexp(alpha[i - 1][:, None] + a, axis=0) + e_aug[i]

    log_z = float(_logsumexp(alpha[n - 1], axis=0))
    if not np.isfinite(log_z):
        LOGGER.warning(
            "posterior_marginals: no legal path through the lattice for a "
            "%d-line message; falling back to an unconstrained softmax",
            n,
        )
        shift = raw - raw.max(axis=1, keepdims=True)
        with np.errstate(invalid="ignore"):
            probs = np.exp(shift)
        total = probs.sum(axis=1, keepdims=True)
        total[total == 0.0] = 1.0
        return probs / total

    # backward
    beta = np.full((n, k), NEG_INF, dtype=np.float64)
    beta[n - 1] = np.where(lat["valid"], 0.0, NEG_INF)
    for i in range(n - 2, -1, -1):
        beta[i] = _logsumexp(a + (e_aug[i + 1] + beta[i + 1])[None, :], axis=1)

    log_post = alpha + beta - log_z
    with np.errstate(under="ignore"):
        post = np.exp(log_post)
    # marginalise seen_trailer out: state index is s * NUM_ZONES + zone
    probs = post.reshape(n, s_dim, NUM_ZONES).sum(axis=1)
    # Renormalise against float drift.  exp(-inf) == 0.0 exactly, and dividing
    # by a positive total keeps those cells at exactly 0.0.
    total = probs.sum(axis=1, keepdims=True)
    bad = ~np.isfinite(total) | (total <= 0.0)
    if bad.any():  # pragma: no cover - defensive; log_z finite implies a path
        LOGGER.warning("posterior_marginals: %d row(s) had no mass; using uniform", int(bad.sum()))
        probs[bad[:, 0]] = 1.0 / NUM_ZONES
        total = probs.sum(axis=1, keepdims=True)
    return probs / total


def viterbi_score(
    emissions: np.ndarray,
    labels: Sequence[Zone],
    transitions: Optional[np.ndarray] = None,
) -> float:
    """Score one specific label sequence under the constrained lattice.

    Substantiates: structure, robustness

    Returns the additive score (start prior + emissions + transitions) of
    ``labels``, or ``-inf`` when the sequence is illegal -- an illegal first
    label, a forbidden adjacent pair, or a ``BODY`` line after a
    ``SIGNATURE``/``DISCLAIMER``/``MOBILE_FOOTER``.  That ``-inf`` is the cheap
    way for tests and the benchmark harness to assert "this gold/baseline
    sequence violates the structure the decoder guarantees".

    The tail latch is always applied here, matching
    :func:`constrained_viterbi`'s default, and no blank-line neutralisation is
    performed: the score refers to the emissions exactly as given.

    # CONTRACT-ISSUE: the contract fixes this signature without an
    # ``enforce_tail`` switch, so an unconstrained score of the same sequence
    # cannot be requested.  Implemented as written; callers who need it can
    # score by hand from the emission matrix.
    """
    lat = _build_lattice(
        emissions,
        transitions,
        enforce_tail=True,
        start_mask_=None,
        blank_lines=None,
    )
    n = lat["n"]
    seq = [Zone(int(l)) for l in labels]
    if len(seq) != n:
        raise ValueError(f"length mismatch: emissions={n} labels={len(seq)}")
    if n == 0:
        return 0.0

    e_aug: np.ndarray = lat["emissions"]
    a: np.ndarray = lat["transitions"]
    tail = _tail_flags()

    seen = int(tail[int(seq[0])])
    state = seen * NUM_ZONES + int(seq[0])
    score = float(lat["start"][state]) + float(e_aug[0, state])
    for i in range(1, n):
        zone = int(seq[i])
        seen = seen | int(tail[zone])
        nxt = seen * NUM_ZONES + zone
        score += float(a[state, nxt]) + float(e_aug[i, nxt])
        if score == NEG_INF:
            return NEG_INF
        state = nxt
    return score


def enforce_structure(labels: Sequence[Zone]) -> List[Zone]:
    """Repair an externally produced label sequence with minimal edits.

    Substantiates: structure, body-loss-zero, robustness

    This is the last-resort pass for sequences that did **not** come out of
    :func:`constrained_viterbi` -- a baseline system's output, an ONNX
    ``argmax`` path, hand-written fixtures, a dataset being validated.  It
    returns a sequence that satisfies every constraint the decoder guarantees:
    a legal start label, no forbidden adjacent pair, and no ``BODY`` after a
    trailer zone.

    The repair direction is asymmetric on purpose:

    * a line already labelled ``BODY`` is **pinned** -- it can never be
      relabelled to something removable, because that is precisely how body text
      gets deleted;
    * when a line must change, changing it to ``BODY`` is cheaper (cost 1.0)
      than changing it to any other zone (cost 1.5).

    So the fix for ``... SIGNATURE, BODY ...`` is to demote the *signature* to
    ``BODY`` (one edit, nothing is lost), never to promote the body line into
    the signature block.  The all-``BODY`` sequence is always legal, so a repair
    always exists and the function cannot fail.

    Implementation: the minimum-cost repair is itself a constrained Viterbi
    decode, over an emission matrix built from the edit costs above, so the
    repair pass and the decoder cannot drift apart -- they are the same lattice.
    """
    seq = [Zone(int(l)) for l in labels]
    n = len(seq)
    if n == 0:
        return []

    body = int(Zone.BODY)
    em = np.full((n, NUM_ZONES), _REPAIR_TO_OTHER, dtype=np.float64)
    em[:, body] = _REPAIR_TO_BODY
    for i, zone in enumerate(seq):
        z = int(zone)
        if z == body:
            # pin: relabelling away from BODY is not an available edit
            em[i, :] = NEG_INF
            em[i, body] = _REPAIR_KEEP
        else:
            em[i, z] = _REPAIR_KEEP

    repaired = constrained_viterbi(em, None, enforce_tail=True)
    if len(repaired) != n:  # pragma: no cover - defensive
        LOGGER.warning("enforce_structure: repair returned %d labels for %d", len(repaired), n)
        return list(seq)
    changed = sum(1 for a_, b_ in zip(seq, repaired) if a_ != b_)
    if changed:
        LOGGER.debug("enforce_structure: repaired %d/%d label(s)", changed, n)
    return repaired


def default_transitions() -> np.ndarray:
    """A hand-set ``(NUM_ZONES, NUM_ZONES)`` log-prior over adjacent zones.

    Substantiates: structure, speed

    Used when no learned CRF transitions are available -- the heuristic backend,
    ONNX exports that only ship emissions, and any test that wants a decoder
    with sane defaults.  Values are additive log-scores on the same scale as the
    emissions, not normalised probabilities; only differences matter.

    The shape of the prior encodes what email threads actually look like:

    * zones are *blocky*, so every self-loop is rewarded and every switch pays a
      base penalty -- this is what makes wrapped lines and blank lines stay
      inside the run they belong to;
    * ``ATTRIBUTION -> QUOTE`` is the strongest single edge: "On ... X wrote:"
      exists to introduce quoted material;
    * ``BODY -> ATTRIBUTION`` (top posting) and ``QUOTE -> BODY`` (inline
      replying) are mildly rewarded, since both are normal reply styles;
    * entering a trailer (``BODY -> SIGNATURE``/``MOBILE_FOOTER``) is easy and
      ``SIGNATURE -> DISCLAIMER`` is common (corporate footers stack).

    Pairs that :func:`unquote.labels.transition_mask` forbids are left at their
    generic value here: legality is the mask's job, and this matrix stays a pure
    preference so it can be inspected, plotted or added to a learned matrix.
    """
    z = NUM_ZONES
    t = np.full((z, z), -2.0, dtype=np.float64)  # base cost of switching zone

    # Blockiness: staying put is the norm.
    self_loops = {
        Zone.BODY: 2.5,
        Zone.QUOTE: 2.5,
        Zone.ATTRIBUTION: 0.5,  # usually 1-2 lines, but hard-wrapping splits it
        Zone.SIGNATURE: 2.0,
        Zone.DISCLAIMER: 2.0,
        Zone.MOBILE_FOOTER: 1.0,  # "Sent from my phone" is typically one line
        Zone.AUTOREPLY: 2.5,
        Zone.FORWARD_HEADER: 1.5,
    }
    for zone, score in self_loops.items():
        t[int(zone), int(zone)] = score

    edges = {
        # attribution introduces quoted material
        (Zone.ATTRIBUTION, Zone.QUOTE): 3.0,
        (Zone.ATTRIBUTION, Zone.FORWARD_HEADER): 0.5,
        # reply styles
        (Zone.BODY, Zone.ATTRIBUTION): 1.0,  # top posting
        (Zone.BODY, Zone.QUOTE): 0.0,  # inline / bottom posting
        (Zone.QUOTE, Zone.BODY): 0.0,  # inline reply resumes
        (Zone.QUOTE, Zone.ATTRIBUTION): 0.5,  # nested thread
        (Zone.QUOTE, Zone.FORWARD_HEADER): 0.0,
        # trailers
        (Zone.BODY, Zone.SIGNATURE): 1.0,
        (Zone.BODY, Zone.MOBILE_FOOTER): 0.5,
        (Zone.BODY, Zone.DISCLAIMER): 0.0,
        (Zone.SIGNATURE, Zone.DISCLAIMER): 1.0,
        (Zone.SIGNATURE, Zone.MOBILE_FOOTER): 0.0,
        (Zone.MOBILE_FOOTER, Zone.SIGNATURE): 0.0,
        (Zone.MOBILE_FOOTER, Zone.DISCLAIMER): 0.0,
        # a trailer may still be followed by the quoted thread below it
        (Zone.SIGNATURE, Zone.ATTRIBUTION): 0.5,
        (Zone.SIGNATURE, Zone.QUOTE): 0.5,
        (Zone.DISCLAIMER, Zone.ATTRIBUTION): 0.0,
        (Zone.DISCLAIMER, Zone.QUOTE): 0.0,
        (Zone.MOBILE_FOOTER, Zone.ATTRIBUTION): 0.5,
        (Zone.MOBILE_FOOTER, Zone.QUOTE): 0.5,
        # forwarded blocks
        (Zone.FORWARD_HEADER, Zone.QUOTE): 1.5,
        (Zone.FORWARD_HEADER, Zone.BODY): 0.0,
        (Zone.FORWARD_HEADER, Zone.ATTRIBUTION): 0.0,
        # auto-replies are machine text with quoted context underneath
        (Zone.AUTOREPLY, Zone.QUOTE): 0.5,
        (Zone.AUTOREPLY, Zone.ATTRIBUTION): 0.5,
        (Zone.AUTOREPLY, Zone.SIGNATURE): 0.5,
    }
    for (a_, b_), score in edges.items():
        t[int(a_), int(b_)] = score
    return t
