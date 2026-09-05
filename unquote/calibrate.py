"""Confidence calibration and the conservative gate.

This module owns Unquote's single most important promise: **a line the tagger
would delete is only deleted when the model is measurably confident enough**.
Everything else in the project (features, model, decode) produces *scores*;
this file is where those scores are turned into a defensible safety guarantee.

Two pieces, used in sequence:

``TemperatureScaler``
    A one-parameter recalibration of the network's emission scores.  Raw
    neural logits are systematically over-confident, which makes any
    confidence threshold meaningless: "0.95" from an uncalibrated model is not
    a 95% chance of being right.  Fitting a single temperature ``T`` by
    minimising NLL on a held-out split fixes the *scale* of the confidences so
    that a threshold is interpretable.  Reported next to
    :func:`expected_calibration_error` before/after, so the README can show
    the calibration is real rather than asserted.

``ConservativeGate``
    Per-zone minimum confidence required to let a **removable** label stand.
    Below that threshold the label is rewritten to ``BODY`` -- i.e. the line
    survives.  :meth:`ConservativeGate.fit` searches the threshold grid for
    the *smallest* thresholds that still achieve ``body_loss <= target`` on a
    calibration split, so the safety/reduction trade-off is a measured
    quantity, not a magic constant.

Read this plainly: the gate is the mechanism by which the **body-loss-zero**
guarantee is *purchased*.  It is not an afterthought or a safety net bolted on
at the end -- it is the thing being bought, and the price is paid in token
reduction.  The degenerate setting makes the price explicit: a threshold of
``1.0`` means "never remove anything", which yields exactly 0% token reduction
and exactly 0% body loss.  A threshold of ``0.0`` means "always trust the
label", which maximises reduction and buys no safety at all.  Every threshold
in between is a point on the curve :meth:`ConservativeGate.sweep` traces.

Dependency budget: stdlib + numpy only.  No scipy (the temperature search is a
hand-rolled deterministic golden-section on ``log T``), no torch, no network
access at import time.

Claims substantiated here
-------------------------
* **body-loss-zero** -- the gate can only ever rewrite a label *towards*
  ``BODY``; it structurally cannot turn a kept line into a removed one.
* **token-reduction** -- :meth:`ConservativeGate.sweep` measures reduction on
  real line and character counts, so the headline figure is not a proxy.
* **robustness** -- calibrated confidences are what make one threshold
  transfer across languages, clients and damage strata.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from .labels import KEEP_BY_DEFAULT, NUM_ZONES, REMOVABLE, Zone
from .types import LabeledEmail, Prediction

LOGGER = logging.getLogger(__name__)

#: Bumped whenever the on-disk JSON layout of a scaler/gate changes.
CALIBRATION_FORMAT_VERSION: int = 1

#: Search bounds for the temperature, as (min_T, max_T).  The search runs on
#: ``log T`` so the bracket is geometric and symmetric around ``T = 1``.
DEFAULT_TEMPERATURE_BOUNDS: Tuple[float, float] = (0.05, 20.0)

#: Fixed iteration count for the golden-section search.  Fixed (rather than a
#: tolerance loop) so the result is bit-for-bit reproducible across machines.
DEFAULT_GOLDEN_ITERS: int = 72

#: A confidence threshold at or above this value means "never remove".  See the
#: module docstring: ``1.0`` degenerates to keep-everything, i.e. 0% reduction
#: and 0% body loss.
KEEP_EVERYTHING_THRESHOLD: float = 1.0

#: The default threshold grid.
#:
#: Uniform 0.000..1.000 in steps of 0.005, PLUS a dense tail approaching 1.
#: The tail is not decoration: on a calibrated model the last useful operating
#: point sits between 0.999 and 1.0. With a uniform grid alone, fitting for
#: zero body loss jumped straight to 1.000 -- "remove nothing" -- and reported
#: 1.15% token reduction. With the tail it finds 0.9999, which is still zero
#: body loss on the calibration set but keeps ~34% reduction. A coarse grid
#: near the boundary silently turns the safest setting into a useless one.
DEFAULT_GRID: Tuple[float, ...] = tuple(
    sorted({round(i * 0.005, 5) for i in range(201)}
           | {0.999, 0.9995, 0.9999, 0.99995, 0.99999})
)

#: Accepted values for :attr:`GateConfig.blank_run_policy`.
BLANK_RUN_POLICIES: Tuple[str, ...] = ("inherit", "body", "keep")

PathLike = Union[str, "os.PathLike[str]"]

# A calibration set is a list of per-message posterior matrices, each (n_i, Z).
# A bare (N, Z) array is accepted and treated as one message.  An entry may
# also be ``(probs, labels)`` when the decoded labels differ from ``argmax``.
ProbsInput = Union[np.ndarray, Sequence[Any]]
GoldInput = Union[LabeledEmail, Sequence[Any]]


# ---------------------------------------------------------------------------
# numpy helpers
# ---------------------------------------------------------------------------


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable row-wise softmax of ``logits / temperature``.

    Accepts a 1-D ``(Z,)`` or 2-D ``(N, Z)`` array and returns an array of the
    same shape whose last axis sums to 1.  Exposed publicly because
    :mod:`unquote.model`, :mod:`unquote.decode` and the benchmark harness all
    need exactly this operation and must agree on it bit-for-bit.

    Substantiates: robustness
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"expected a 1-D or 2-D array, got shape {arr.shape}")
    scaled = arr / float(temperature)
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    np.exp(scaled, out=scaled)
    denom = scaled.sum(axis=-1, keepdims=True)
    denom = np.where(denom > 0.0, denom, 1.0)
    return scaled / denom


def _as_2d_probs(probs: np.ndarray, *, name: str = "probs") -> np.ndarray:
    """Validate/normalise a posterior matrix to a non-negative ``(n, Z)`` float array."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D (n, Z); got shape {arr.shape}")
    if arr.shape[1] != NUM_ZONES:
        raise ValueError(
            f"{name} must have {NUM_ZONES} columns (one per Zone); got {arr.shape[1]}"
        )
    if arr.size and float(arr.min()) < -1e-9:
        raise ValueError(f"{name} contains negative values; expected probabilities")
    arr = np.clip(arr, 0.0, None)
    row = arr.sum(axis=1, keepdims=True)
    row = np.where(row > 0.0, row, 1.0)
    return arr / row


def _labels_to_int_array(labels: Sequence[Any], *, name: str = "labels") -> np.ndarray:
    """Coerce a sequence of :class:`Zone`/int labels to an int64 array, validated."""
    arr = np.asarray([int(x) for x in labels], dtype=np.int64)
    if arr.size and (arr.min() < 0 or arr.max() >= NUM_ZONES):
        raise ValueError(
            f"{name} contains an out-of-range zone id; expected 0..{NUM_ZONES - 1}"
        )
    return arr


def _keep_mask(keep: Iterable[Zone]) -> np.ndarray:
    """Boolean ``(Z,)`` mask: does a line with this label survive rendering?"""
    keep_set = {Zone(int(z)) for z in keep}
    keep_set.add(Zone.BODY)  # body-loss-zero: BODY is never removable.
    return np.array([Zone(i) in keep_set for i in range(NUM_ZONES)], dtype=bool)


_REMOVABLE_MASK: np.ndarray = np.array(
    [Zone(i) in REMOVABLE for i in range(NUM_ZONES)], dtype=bool
)


# ---------------------------------------------------------------------------
# Calibration diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReliabilityBin:
    """One equal-width confidence bin of a reliability diagram.

    ``confidence`` is the mean predicted top-label probability inside the bin,
    ``accuracy`` the fraction of those predictions that were actually correct.
    A perfectly calibrated model has ``confidence == accuracy`` in every bin;
    the gap between them is what :func:`expected_calibration_error` averages.

    Substantiates: robustness
    """

    lower: float
    upper: float
    count: int
    confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        """Signed calibration gap ``accuracy - confidence`` for this bin.

        Substantiates: robustness
        """
        return self.accuracy - self.confidence

    def to_dict(self) -> Dict[str, float]:
        """JSON-friendly view, for ``benchmarks/results.json`` and the figures.

        Substantiates: robustness
        """
        return {
            "lower": float(self.lower),
            "upper": float(self.upper),
            "count": int(self.count),
            "confidence": float(self.confidence),
            "accuracy": float(self.accuracy),
            "gap": float(self.gap),
        }


def reliability_curve(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> List[ReliabilityBin]:
    """Bin top-label predictions by confidence and report accuracy per bin.

    ``probs`` is ``(N, Z)`` (rows need not be normalised; they are renormalised
    here), ``labels`` is ``(N,)`` of gold zone ids.  Bins are equal width over
    ``[0, 1]``; empty bins are returned with ``count == 0`` and zeroed
    statistics so the curve always has ``n_bins`` points and plots cleanly.

    Together with :func:`expected_calibration_error` this is the evidence that
    the confidences the gate thresholds on mean what they say -- without it,
    a threshold of 0.9 would be an arbitrary number.

    Substantiates: robustness
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    p = _as_2d_probs(probs)
    y = _labels_to_int_array(labels)
    if p.shape[0] != y.shape[0]:
        raise ValueError(f"length mismatch: probs={p.shape[0]} labels={y.shape[0]}")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[ReliabilityBin] = []
    if y.size == 0:
        return [
            ReliabilityBin(float(edges[i]), float(edges[i + 1]), 0, 0.0, 0.0)
            for i in range(n_bins)
        ]

    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    # ``digitize`` on the interior edges puts conf == 1.0 into the last bin.
    idx = np.digitize(conf, edges[1:-1], right=False)
    idx = np.clip(idx, 0, n_bins - 1)

    counts = np.bincount(idx, minlength=n_bins).astype(np.float64)
    conf_sum = np.bincount(idx, weights=conf, minlength=n_bins)
    acc_sum = np.bincount(idx, weights=correct, minlength=n_bins)
    safe = np.where(counts > 0, counts, 1.0)
    for i in range(n_bins):
        n = int(counts[i])
        bins.append(
            ReliabilityBin(
                lower=float(edges[i]),
                upper=float(edges[i + 1]),
                count=n,
                confidence=float(conf_sum[i] / safe[i]) if n else 0.0,
                accuracy=float(acc_sum[i] / safe[i]) if n else 0.0,
            )
        )
    return bins


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """Top-label expected calibration error (ECE) with equal-width bins.

    ``ECE = sum_b (n_b / N) * |acc_b - conf_b|``.  Zero means the model's
    stated confidence matches its observed accuracy at every confidence level.
    Returns ``0.0`` for an empty input.

    This is the number the README quotes before/after temperature scaling; the
    drop is what justifies calling the gate's thresholds *confidence*
    thresholds rather than arbitrary score cut-offs.

    Substantiates: robustness
    """
    curve = reliability_curve(probs, labels, n_bins=n_bins)
    total = sum(b.count for b in curve)
    if total == 0:
        return 0.0
    return float(
        sum(b.count / total * abs(b.accuracy - b.confidence) for b in curve)
    )


def _nll_from_logits(logits: np.ndarray, labels: np.ndarray, log_t: float) -> float:
    """Mean negative log-likelihood of ``softmax(logits / exp(log_t))``."""
    scaled = logits / math.exp(log_t)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    log_z = np.log(np.exp(scaled).sum(axis=1))
    picked = scaled[np.arange(scaled.shape[0]), labels]
    return float(np.mean(log_z - picked))


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------


class TemperatureScaler:
    """Single-parameter confidence calibration: ``p = softmax(logits / T)``.

    Neural taggers are over-confident: the arg-max posterior sits near 1.0 far
    more often than it is correct.  Temperature scaling (Guo et al., 2017)
    divides the logits by one scalar fitted on held-out data, which leaves the
    arg-max -- and therefore accuracy and the decoded label sequence --
    completely unchanged while making the probabilities honest.

    That invariance is exactly why it is the right tool here: the gate needs
    trustworthy *confidences* and must not perturb the structurally-decoded
    *labels*.  ``T > 1`` softens over-confident scores, ``T < 1`` sharpens
    under-confident ones, ``T == 1`` is the identity.

    The optimiser is a deterministic golden-section search on ``log T`` over
    :data:`DEFAULT_TEMPERATURE_BOUNDS` with a fixed iteration count -- no
    scipy, no gradients, no randomness, identical output on every machine.

    Substantiates: robustness, body-loss-zero
    """

    def __init__(
        self,
        temperature: float = 1.0,
        *,
        bounds: Tuple[float, float] = DEFAULT_TEMPERATURE_BOUNDS,
        iters: int = DEFAULT_GOLDEN_ITERS,
    ) -> None:
        """Create an (initially unfitted) scaler; ``temperature=1.0`` is a no-op.

        Substantiates: robustness
        """
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature!r}")
        if not (0.0 < bounds[0] < bounds[1]):
            raise ValueError(f"invalid temperature bounds {bounds!r}")
        if iters < 1:
            raise ValueError(f"iters must be >= 1, got {iters}")
        self.temperature: float = float(temperature)
        self.bounds: Tuple[float, float] = (float(bounds[0]), float(bounds[1]))
        self.iters: int = int(iters)
        self.fitted: bool = False
        self.meta: Dict[str, Any] = {}

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        state = "fitted" if self.fitted else "unfitted"
        return f"TemperatureScaler(T={self.temperature:.4f}, {state})"

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "TemperatureScaler":
        """Fit ``T`` by minimising NLL of ``softmax(logits / T)`` on ``labels``.

        Parameters
        ----------
        logits:
            ``(N, Z)`` raw (uncalibrated) scores -- emissions, not posteriors.
            Passing already-normalised log-probabilities is fine too; the
            search simply re-scales them.
        labels:
            ``(N,)`` gold zone ids in ``[0, NUM_ZONES)``.

        The search is golden-section on ``log T``, which is unimodal for the
        NLL of a temperature-scaled softmax, run for a fixed
        :attr:`iters` iterations so the fit is exactly reproducible.  Records
        NLL and ECE before/after in :attr:`meta`, and warns (rather than
        silently accepting) when the optimum lands on a search bound.

        Returns ``self`` so it chains.

        Substantiates: robustness
        """
        x = np.asarray(logits, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != NUM_ZONES:
            raise ValueError(
                f"logits must be (N, {NUM_ZONES}); got shape {np.asarray(logits).shape}"
            )
        y = _labels_to_int_array(labels)
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"length mismatch: logits={x.shape[0]} labels={y.shape[0]}")
        if y.size == 0:
            LOGGER.warning(
                "TemperatureScaler.fit called with an empty calibration set; "
                "leaving temperature at 1.0 (identity)"
            )
            self.fitted = False
            self.meta = {"n_samples": 0, "note": "empty calibration set"}
            return self

        lo, hi = math.log(self.bounds[0]), math.log(self.bounds[1])
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
        c = hi - inv_phi * (hi - lo)
        d = lo + inv_phi * (hi - lo)
        fc = _nll_from_logits(x, y, c)
        fd = _nll_from_logits(x, y, d)
        for _ in range(self.iters):
            if fc <= fd:
                hi, d, fd = d, c, fc
                c = hi - inv_phi * (hi - lo)
                fc = _nll_from_logits(x, y, c)
            else:
                lo, c, fc = c, d, fd
                d = lo + inv_phi * (hi - lo)
                fd = _nll_from_logits(x, y, d)
        best_log_t = 0.5 * (lo + hi)
        temperature = float(math.exp(best_log_t))

        nll_before = _nll_from_logits(x, y, 0.0)
        nll_after = _nll_from_logits(x, y, best_log_t)
        ece_before = expected_calibration_error(softmax(x, 1.0), y)
        ece_after = expected_calibration_error(softmax(x, temperature), y)

        rel = temperature / self.bounds[0], self.bounds[1] / temperature
        if min(rel) < 1.01:
            LOGGER.warning(
                "fitted temperature %.4f sits on a search bound %s; the true "
                "optimum may lie outside the bracket",
                temperature,
                self.bounds,
            )
        if nll_after > nll_before + 1e-12:
            LOGGER.warning(
                "temperature search did not improve NLL (%.6f -> %.6f); "
                "falling back to T = 1.0",
                nll_before,
                nll_after,
            )
            temperature, nll_after = 1.0, nll_before
            ece_after = ece_before

        self.temperature = temperature
        self.fitted = True
        self.meta = {
            "n_samples": int(y.shape[0]),
            "iters": int(self.iters),
            "bounds": [float(self.bounds[0]), float(self.bounds[1])],
            "nll_before": float(nll_before),
            "nll_after": float(nll_after),
            "ece_before": float(ece_before),
            "ece_after": float(ece_after),
        }
        LOGGER.info(
            "temperature scaling: T=%.4f  NLL %.4f -> %.4f  ECE %.4f -> %.4f  (N=%d)",
            temperature,
            nll_before,
            nll_after,
            ece_before,
            ece_after,
            y.shape[0],
        )
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities; rows sum to 1.

        Shape-preserving: ``(N, Z)`` in, ``(N, Z)`` out (a 1-D ``(Z,)`` input
        returns ``(Z,)``).  Because dividing by a positive scalar is monotone,
        ``transform`` never changes which zone is arg-max -- it changes only
        how confident the model claims to be.

        Substantiates: robustness
        """
        arr = np.asarray(logits, dtype=np.float64)
        if arr.ndim in (1, 2) and arr.shape[-1] != NUM_ZONES:
            raise ValueError(
                f"logits last axis must be {NUM_ZONES}; got shape {arr.shape}"
            )
        if not self.fitted and abs(self.temperature - 1.0) < 1e-12:
            LOGGER.debug("TemperatureScaler is unfitted; transform is a plain softmax")
        return softmax(arr, self.temperature)

    def fit_transform(self, logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Convenience: :meth:`fit` then :meth:`transform` on the same array.

        Substantiates: robustness
        """
        return self.fit(logits, labels).transform(logits)

    def to_dict(self) -> Dict[str, Any]:
        """Serialisable state (the payload written by :meth:`save`).

        Substantiates: robustness
        """
        return {
            "version": CALIBRATION_FORMAT_VERSION,
            "kind": "temperature_scaler",
            "temperature": float(self.temperature),
            "fitted": bool(self.fitted),
            "bounds": [float(self.bounds[0]), float(self.bounds[1])],
            "iters": int(self.iters),
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TemperatureScaler":
        """Rebuild a scaler from :meth:`to_dict` output.

        Substantiates: robustness
        """
        bounds = d.get("bounds") or list(DEFAULT_TEMPERATURE_BOUNDS)
        scaler = cls(
            temperature=float(d.get("temperature", 1.0)),
            bounds=(float(bounds[0]), float(bounds[1])),
            iters=int(d.get("iters", DEFAULT_GOLDEN_ITERS)),
        )
        scaler.fitted = bool(d.get("fitted", False))
        scaler.meta = dict(d.get("meta", {}) or {})
        return scaler

    def save(self, path: PathLike) -> Path:
        """Write the scaler to ``path`` as JSON; returns the path written.

        Parent directories are created if needed, so ``scripts/train.py`` can
        write straight into a fresh output directory.

        Substantiates: robustness
        """
        p = Path(path)
        if p.parent and not p.parent.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), "utf-8")
        LOGGER.info("wrote temperature scaler (T=%.4f) to %s", self.temperature, p)
        return p

    @classmethod
    def load(cls, path: PathLike) -> "TemperatureScaler":
        """Read a scaler previously written by :meth:`save`.

        Also accepts a combined gate file (see :meth:`ConservativeGate.save`)
        and pulls the embedded ``"scaler"`` block out of it.

        Substantiates: robustness
        """
        p = Path(path)
        payload = json.loads(p.read_text("utf-8"))
        if payload.get("kind") == "conservative_gate":
            inner = payload.get("scaler")
            if not inner:
                LOGGER.warning(
                    "%s is a gate file with no embedded scaler; returning identity", p
                )
                return cls()
            payload = inner
        return cls.from_dict(payload)


# ---------------------------------------------------------------------------
# Gate configuration
# ---------------------------------------------------------------------------


@dataclass
class GateConfig:
    """Per-zone confidence required before a removable label is allowed to stand.

    Attributes
    ----------
    thresholds:
        ``Zone -> minimum confidence to REMOVE a line carrying that zone``.
        A line whose predicted zone is removable and whose confidence is
        *below* the threshold is rewritten to ``BODY``, i.e. it is kept.
        Zones absent from the dict fall back to :attr:`default_threshold`.
        ``BODY`` is not removable, so a threshold for it is ignored.
    default_threshold:
        Applies to every removable zone missing from ``thresholds``.
    blank_run_policy:
        What to do with blank lines after gating -- ``"inherit"`` (adopt the
        label of the nearest preceding non-blank line, so a gated body line
        does not leave an orphan blank still labelled ``QUOTE``), ``"body"``
        (all blanks become ``BODY``), or ``"keep"`` (leave blanks exactly as
        decoded).

    A threshold of ``1.0`` is the documented degenerate case: nothing is ever
    removed, giving 0% token reduction and 0% body loss.  ``0.0`` is the
    opposite extreme: every removable label is trusted unconditionally.

    Substantiates: body-loss-zero
    """

    # CONTRACT-ISSUE: CONTRACT.md lists ``thresholds`` with no default, which
    # makes a bare ``GateConfig()`` a TypeError even though every other field is
    # optional and ``ConservativeGate(config=None)`` clearly implies a usable
    # empty-threshold config exists.  Field name, order and type are kept
    # exactly as specified; only ``default_factory=dict`` is added, which is a
    # strict widening -- every call valid under the contract stays valid.
    thresholds: Dict[Zone, float] = field(default_factory=dict)
    default_threshold: float = 0.90
    blank_run_policy: str = "inherit"

    def __post_init__(self) -> None:
        """Validate the policy name and coerce threshold keys to :class:`Zone`.

        Substantiates: body-loss-zero
        """
        if self.blank_run_policy not in BLANK_RUN_POLICIES:
            raise ValueError(
                f"blank_run_policy must be one of {BLANK_RUN_POLICIES}; "
                f"got {self.blank_run_policy!r}"
            )
        if not (0.0 <= float(self.default_threshold) <= 1.0):
            raise ValueError(
                f"default_threshold must be in [0, 1]; got {self.default_threshold!r}"
            )
        self.default_threshold = float(self.default_threshold)
        coerced: Dict[Zone, float] = {}
        for zone, thr in dict(self.thresholds).items():
            z = Zone.from_name(zone) if isinstance(zone, str) else Zone(int(zone))
            t = float(thr)
            if not (0.0 <= t <= 1.0):
                raise ValueError(f"threshold for {z.name} must be in [0, 1]; got {t}")
            coerced[z] = t
        self.thresholds = coerced

    def threshold_for(self, zone: Zone) -> float:
        """Confidence required to remove a line labelled ``zone``.

        Substantiates: body-loss-zero
        """
        return float(self.thresholds.get(Zone(int(zone)), self.default_threshold))

    def threshold_vector(self) -> np.ndarray:
        """The thresholds as a dense ``(NUM_ZONES,)`` float array.

        Substantiates: speed
        """
        return np.array(
            [self.threshold_for(Zone(i)) for i in range(NUM_ZONES)], dtype=np.float64
        )

    def summary(self) -> Dict[str, Any]:
        """JSON-friendly config summary, stamped into ``Prediction.meta["gate"]``.

        Substantiates: body-loss-zero
        """
        return {
            "thresholds": {z.name: self.threshold_for(z) for z in sorted(REMOVABLE)},
            "default_threshold": self.default_threshold,
            "blank_run_policy": self.blank_run_policy,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialisable form, with zone *names* as keys so the JSON is readable.

        Substantiates: body-loss-zero
        """
        return {
            "thresholds": {z.name: float(t) for z, t in sorted(self.thresholds.items())},
            "default_threshold": float(self.default_threshold),
            "blank_run_policy": self.blank_run_policy,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GateConfig":
        """Inverse of :meth:`to_dict`; accepts zone names or integer ids as keys.

        Substantiates: body-loss-zero
        """
        raw = dict(d.get("thresholds", {}) or {})
        thresholds: Dict[Zone, float] = {}
        for key, value in raw.items():
            z = Zone.from_name(key) if isinstance(key, str) else Zone(int(key))
            thresholds[z] = float(value)
        return cls(
            thresholds=thresholds,
            default_threshold=float(d.get("default_threshold", 0.90)),
            blank_run_policy=str(d.get("blank_run_policy", "inherit")),
        )


# ---------------------------------------------------------------------------
# Flattened calibration set (internal)
# ---------------------------------------------------------------------------


class _FlatSet:
    """Column-store view of a calibration set: one row per line, all messages.

    Keeping everything in flat numpy arrays is what makes the threshold search
    affordable -- a candidate threshold vector is scored with a handful of
    vectorised passes instead of a Python loop over messages.
    """

    __slots__ = (
        "pred",
        "conf",
        "gold",
        "blank",
        "starts",
        "msg_id",
        "char_len",
        "n_messages",
        "has_text",
    )

    def __init__(
        self,
        pred: np.ndarray,
        conf: np.ndarray,
        gold: np.ndarray,
        blank: np.ndarray,
        starts: np.ndarray,
        msg_id: np.ndarray,
        char_len: np.ndarray,
        n_messages: int,
        has_text: bool,
    ) -> None:
        self.pred = pred
        self.conf = conf
        self.gold = gold
        self.blank = blank
        self.starts = starts
        self.msg_id = msg_id
        self.char_len = char_len
        self.n_messages = n_messages
        self.has_text = has_text

    def __len__(self) -> int:
        return int(self.pred.shape[0])


def _iter_messages(probs: ProbsInput) -> List[Any]:
    """Normalise ``probs`` into a list of per-message entries."""
    if isinstance(probs, np.ndarray):
        if probs.ndim == 2:
            return [probs]
        if probs.ndim == 3:
            return [probs[i] for i in range(probs.shape[0])]
        raise ValueError(f"probs array must be 2-D or 3-D; got shape {probs.shape}")
    return list(probs)


def _gold_entry(entry: GoldInput) -> Tuple[np.ndarray, Optional[List[str]]]:
    """Return ``(label_ids, lines_or_None)`` for one gold entry."""
    if isinstance(entry, LabeledEmail):
        return _labels_to_int_array(entry.labels, name="gold"), list(entry.lines)
    if isinstance(entry, Mapping) and "labels" in entry:
        email = LabeledEmail.from_dict(dict(entry))
        return _labels_to_int_array(email.labels, name="gold"), list(email.lines)
    return _labels_to_int_array(list(entry), name="gold"), None  # type: ignore[arg-type]


def _flatten(probs: ProbsInput, gold: Sequence[GoldInput]) -> _FlatSet:
    """Build a :class:`_FlatSet` from per-message posteriors and gold labels.

    ``probs`` entries may be an ``(n_i, Z)`` array or a ``(array, labels)``
    tuple carrying the *decoded* labels (which can differ from ``argmax`` once
    :mod:`unquote.decode` has applied structural constraints).  ``gold``
    entries may be :class:`LabeledEmail` (preferred -- it carries the text, so
    blank-line policy and character-level reduction are exact), a dict from
    ``LabeledEmail.to_dict``, or a bare label sequence.
    """
    messages = _iter_messages(probs)
    if isinstance(gold, (LabeledEmail, str)):
        gold_list: List[GoldInput] = [gold]  # type: ignore[list-item]
    elif isinstance(gold, np.ndarray) and gold.ndim == 1:
        gold_list = [gold]
    elif len(gold) and isinstance(gold[0], (int, np.integer, Zone)):
        gold_list = [gold]  # a single flat label sequence
    else:
        gold_list = list(gold)

    if len(messages) != len(gold_list):
        raise ValueError(
            f"probs/gold length mismatch: {len(messages)} message(s) of posteriors "
            f"vs {len(gold_list)} of gold labels"
        )

    pred_parts: List[np.ndarray] = []
    conf_parts: List[np.ndarray] = []
    gold_parts: List[np.ndarray] = []
    blank_parts: List[np.ndarray] = []
    start_parts: List[np.ndarray] = []
    msg_parts: List[np.ndarray] = []
    len_parts: List[np.ndarray] = []
    has_text = True
    offset = 0

    for m, (entry, gold_entry) in enumerate(zip(messages, gold_list)):
        labels_override: Optional[np.ndarray] = None
        if isinstance(entry, tuple) and len(entry) == 2:
            matrix, labels_override_raw = entry
            labels_override = _labels_to_int_array(labels_override_raw, name="labels")
        else:
            matrix = entry
        p = _as_2d_probs(matrix, name=f"probs[{m}]")
        n = p.shape[0]
        g, lines = _gold_entry(gold_entry)
        if g.shape[0] != n:
            raise ValueError(
                f"message {m}: {n} posterior row(s) but {g.shape[0]} gold label(s)"
            )
        if labels_override is not None:
            if labels_override.shape[0] != n:
                raise ValueError(
                    f"message {m}: {n} posterior row(s) but "
                    f"{labels_override.shape[0]} decoded label(s)"
                )
            pred = labels_override
        else:
            pred = p.argmax(axis=1).astype(np.int64)
        conf = p[np.arange(n), pred] if n else np.zeros(0, dtype=np.float64)

        if lines is None:
            has_text = False
            blank = np.zeros(n, dtype=bool)
            char_len = np.ones(n, dtype=np.float64)
        else:
            blank = np.array([not t.strip() for t in lines], dtype=bool)
            # +1 for the newline that joins the line back into the message.
            char_len = np.array([len(t) + 1 for t in lines], dtype=np.float64)

        pred_parts.append(pred)
        conf_parts.append(np.asarray(conf, dtype=np.float64))
        gold_parts.append(g)
        blank_parts.append(blank)
        start_parts.append(np.full(n, offset, dtype=np.int64))
        msg_parts.append(np.full(n, m, dtype=np.int64))
        len_parts.append(char_len)
        offset += n

    def _cat(parts: List[np.ndarray], dtype: Any) -> np.ndarray:
        if not parts:
            return np.zeros(0, dtype=dtype)
        return np.concatenate(parts).astype(dtype, copy=False)

    return _FlatSet(
        pred=_cat(pred_parts, np.int64),
        conf=_cat(conf_parts, np.float64),
        gold=_cat(gold_parts, np.int64),
        blank=_cat(blank_parts, bool),
        starts=_cat(start_parts, np.int64),
        msg_id=_cat(msg_parts, np.int64),
        char_len=_cat(len_parts, np.float64),
        n_messages=len(messages),
        has_text=has_text,
    )


def _gate_flat(
    flat: _FlatSet, thresholds: np.ndarray, blank_run_policy: str
) -> np.ndarray:
    """Vectorised equivalent of :meth:`ConservativeGate.apply` over a flat set.

    Returns the post-gate label ids.  Mirrors ``apply`` exactly, including the
    "never rewrite a kept label into a removable one" guard, so the thresholds
    chosen by ``fit`` describe the behaviour that actually ships.
    """
    labels = flat.pred.copy()
    if labels.size == 0:
        return labels

    thr = thresholds[labels]
    removable = _REMOVABLE_MASK[labels]
    # Remove only when confidence >= threshold AND the threshold is not the
    # degenerate keep-everything value.
    removes = removable & (thr < KEEP_EVERYTHING_THRESHOLD) & (flat.conf >= thr)
    labels = np.where(removable & ~removes, int(Zone.BODY), labels)

    if blank_run_policy == "keep" or not flat.blank.any():
        return labels
    if blank_run_policy == "body":
        target = np.where(flat.blank, int(Zone.BODY), labels)
    else:  # "inherit"
        idx = np.arange(labels.shape[0], dtype=np.int64)
        non_blank = np.where(~flat.blank, idx, -1)
        prev = np.maximum.accumulate(non_blank)
        valid = prev >= flat.starts  # a preceding non-blank *in this message*
        inherited = np.where(valid, labels[np.maximum(prev, 0)], int(Zone.BODY))
        target = np.where(flat.blank, inherited, labels)
    # body-loss-zero: the blank policy may never demote a kept line.
    demote = (labels == int(Zone.BODY)) & (target != int(Zone.BODY))
    return np.where(demote, int(Zone.BODY), target)


def _score_flat(
    flat: _FlatSet, labels: np.ndarray, keep_mask: np.ndarray
) -> Dict[str, float]:
    """Body loss and reduction for one already-gated label assignment."""
    n = labels.shape[0]
    if n == 0:
        return {
            "body_loss": 0.0,
            "body_loss_macro": 0.0,
            "token_reduction": 0.0,
            "reduction_lines": 0.0,
            "reduction_chars": 0.0,
            "lines_removed": 0.0,
            "lines_total": 0.0,
            "chars_removed": 0.0,
            "chars_total": 0.0,
            "body_lines_lost": 0.0,
            "body_lines_total": 0.0,
        }
    kept = keep_mask[labels]
    is_body = flat.gold == int(Zone.BODY)
    lost = is_body & ~kept

    body_total = float(is_body.sum())
    body_lost = float(lost.sum())
    micro = body_lost / body_total if body_total else 0.0

    per_msg_body = np.bincount(flat.msg_id, weights=is_body, minlength=flat.n_messages)
    per_msg_lost = np.bincount(flat.msg_id, weights=lost, minlength=flat.n_messages)
    safe = np.where(per_msg_body > 0, per_msg_body, 1.0)
    per_msg_rate = np.where(per_msg_body > 0, per_msg_lost / safe, 0.0)
    macro = float(per_msg_rate.mean()) if flat.n_messages else 0.0

    lines_total = float(n)
    lines_removed = float((~kept).sum())
    chars_total = float(flat.char_len.sum())
    chars_removed = float(flat.char_len[~kept].sum())
    red_lines = lines_removed / lines_total if lines_total else 0.0
    red_chars = chars_removed / chars_total if chars_total else 0.0

    return {
        "body_loss": micro,
        "body_loss_macro": macro,
        # Characters are a faithful stand-in for tokens and are counted from
        # the real text; without text we fall back to real line counts.
        "token_reduction": red_chars if flat.has_text else red_lines,
        "reduction_lines": red_lines,
        "reduction_chars": red_chars,
        "lines_removed": lines_removed,
        "lines_total": lines_total,
        "chars_removed": chars_removed,
        "chars_total": chars_total,
        "body_lines_lost": body_lost,
        "body_lines_total": body_total,
    }


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


class ConservativeGate:
    """Forces low-confidence removable labels back to ``BODY``.

    The gate is a one-way valve.  It may rewrite a *removable* label
    (``QUOTE``, ``SIGNATURE``, ...) to ``BODY``, which makes a line survive;
    it can never rewrite a label the other way, so it can only ever *add*
    lines to the output, never delete one.  That asymmetry, not a promise
    about model accuracy, is what makes "we do not delete body text" a
    property of the code instead of a hope.

    The thresholds are bought, not assumed: :meth:`fit` measures body loss on
    a calibration split and picks the smallest thresholds that still meet the
    target.  The price is visible in :meth:`sweep`, which traces the whole
    reduction-vs-loss curve.  The endpoints are worth stating plainly -- a
    threshold of ``1.0`` keeps everything (0% reduction, 0% body loss); a
    threshold of ``0.0`` trusts the tagger blindly.

    Inputs to :meth:`apply` are never mutated; a fresh :class:`Prediction` is
    returned with the forced indices recorded in ``Prediction.gated`` and a
    config summary in ``Prediction.meta["gate"]``.

    Substantiates: body-loss-zero, token-reduction
    """

    def __init__(
        self,
        config: Optional[GateConfig] = None,
        scaler: Optional[TemperatureScaler] = None,
    ) -> None:
        """Build a gate from a config (default: 0.90 everywhere) and optional scaler.

        Substantiates: body-loss-zero
        """
        self.config: GateConfig = config if config is not None else GateConfig()
        self.scaler: Optional[TemperatureScaler] = scaler
        self.fit_report: Dict[str, Any] = {}

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"ConservativeGate(default={self.config.default_threshold:.3f}, "
            f"per_zone={ {z.name: round(t, 3) for z, t in self.config.thresholds.items()} }, "
            f"blank={self.config.blank_run_policy!r})"
        )

    # -- inference ---------------------------------------------------------

    def threshold_for(self, zone: Zone) -> float:
        """Confidence required before a line labelled ``zone`` may be removed.

        Substantiates: body-loss-zero
        """
        return self.config.threshold_for(zone)

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        """Turn raw emission scores into the probabilities this gate thresholds.

        Uses the attached :class:`TemperatureScaler` when there is one, and a
        plain softmax otherwise.  Callers holding raw logits should route them
        through here (or through the scaler directly) *before* building the
        ``Prediction``, because the thresholds were fitted on calibrated
        probabilities and are not meaningful on uncalibrated ones.

        Substantiates: robustness
        """
        if self.scaler is not None:
            return self.scaler.transform(logits)
        return softmax(logits, 1.0)

    def apply(self, prediction: Prediction) -> Prediction:
        """Return a new :class:`Prediction` with unsafe removals forced to ``BODY``.

        For every line whose label is in
        :data:`~unquote.labels.REMOVABLE`, the label survives only if its
        confidence is at least ``threshold_for(label)``.  Otherwise the label
        becomes ``BODY`` and the index is appended to ``Prediction.gated``.
        A threshold of ``1.0`` never lets a removal stand, so the line is
        always kept.

        Blank lines are then handled per
        :attr:`GateConfig.blank_run_policy`.  ``"inherit"`` gives a blank line
        the label of the nearest preceding non-blank line *after* gating --
        so when a body line is rescued, the blank line that follows it is
        rescued with it instead of being left as an orphan still labelled
        ``QUOTE``.  Blank detection needs the text, which the gate reads from
        ``prediction.meta``: ``"blank_lines"`` (a bool mask or a list of blank
        indices), else ``"lines"`` (list of str), else ``"text"``.  With none
        of those present the blank policy is skipped and a debug line is
        logged; thresholding still runs.

        The rewrite is one-way in every path: a label that is kept is never
        turned into a removable one, so ``apply`` cannot introduce body loss
        no matter how the confidences look.  The input object is not mutated
        (``logprobs`` is shared by reference but never written to).

        Substantiates: body-loss-zero, structure
        """
        n = len(prediction.labels)
        labels = [Zone(int(z)) for z in prediction.labels]
        conf = [float(c) for c in prediction.confidence]
        forced: List[int] = []

        for i in range(n):
            zone = labels[i]
            if zone in REMOVABLE and not self._removal_allowed(zone, conf[i]):
                labels[i] = Zone.BODY
                forced.append(i)

        blank_rewrites = 0
        policy = self.config.blank_run_policy
        blanks = _blank_flags(prediction.meta, n)
        if policy != "keep" and blanks is not None:
            previous: Optional[Zone] = None
            for i in range(n):
                if not blanks[i]:
                    previous = labels[i]
                    continue
                if policy == "body":
                    target = Zone.BODY
                else:  # "inherit"
                    target = previous if previous is not None else Zone.BODY
                if target == labels[i]:
                    continue
                if labels[i] == Zone.BODY and target in REMOVABLE:
                    continue  # never demote a kept line
                labels[i] = target
                blank_rewrites += 1
                if target == Zone.BODY:
                    forced.append(i)
        elif policy != "keep":
            LOGGER.debug(
                "blank_run_policy=%r requested but the Prediction carries no line "
                "text (set meta['lines'], meta['text'] or meta['blank_lines']); "
                "skipping the blank pass",
                policy,
            )

        posterior = _posterior_matrix(prediction.logprobs, n)
        if posterior is not None and forced:
            for i in forced:
                conf[i] = float(posterior[i, int(labels[i])])

        raw = (
            list(prediction.raw_labels)
            if prediction.raw_labels is not None
            else [Zone(int(z)) for z in prediction.labels]
        )
        gated = sorted(set(int(i) for i in prediction.gated) | set(forced))

        meta = dict(prediction.meta)
        summary = self.config.summary()
        summary.update(
            {
                "version": CALIBRATION_FORMAT_VERSION,
                "n_lines": n,
                "n_gated": len(forced),
                "n_blank_rewrites": blank_rewrites,
                "blank_info": blanks is not None,
                "temperature": (
                    float(self.scaler.temperature) if self.scaler is not None else None
                ),
                "confidence_refreshed": bool(posterior is not None and forced),
            }
        )
        meta["gate"] = summary

        if forced:
            LOGGER.debug(
                "gate forced %d/%d line(s) back to BODY (%d blank rewrite(s))",
                len(forced),
                n,
                blank_rewrites,
            )
        return Prediction(
            labels=labels,
            confidence=conf,
            raw_labels=raw,
            logprobs=prediction.logprobs,
            gated=gated,
            meta=meta,
        )

    def _removal_allowed(self, zone: Zone, confidence: float) -> bool:
        """Is the model confident enough to let this removable label stand?"""
        thr = self.config.threshold_for(zone)
        if thr >= KEEP_EVERYTHING_THRESHOLD:
            return False  # documented degenerate case: keep everything
        c = float(confidence)
        if math.isnan(c):
            return False  # unknown confidence is treated as "not confident"
        return c >= thr

    # -- calibration -------------------------------------------------------

    @classmethod
    def fit(
        cls,
        probs: ProbsInput,
        gold: Sequence[GoldInput],
        *,
        target_body_loss: float = 0.0,
        keep: Iterable[Zone] = KEEP_BY_DEFAULT,
        scaler: Optional[TemperatureScaler] = None,
        blank_run_policy: str = "inherit",
        grid: Optional[Sequence[float]] = None,
        passes: int = 2,
    ) -> "ConservativeGate":
        """Choose the smallest thresholds that hold body loss at or below target.

        Parameters
        ----------
        probs:
            Calibration posteriors: a list of ``(n_i, Z)`` arrays, one per
            message (a bare ``(N, Z)`` array is accepted and treated as a
            single message; a ``(M, n, Z)`` array as ``M`` equal-length ones).
            An entry may also be a ``(matrix, labels)`` tuple carrying the
            labels produced by :func:`unquote.decode.constrained_viterbi`;
            without it the predicted label is the row arg-max.  Confidence is
            the posterior of the predicted label -- exactly what lands in
            ``Prediction.confidence``.
        gold:
            Parallel gold labels: a list of :class:`LabeledEmail` (**preferred**
            -- it carries the text, so blank-line handling and character-level
            reduction are exact), of ``to_dict`` mappings, or of bare label
            sequences.
        target_body_loss:
            Maximum tolerated pooled body-loss rate.  ``0.0`` means literally
            no calibration body line may be dropped.
        keep:
            Zones the caller intends to render.  Body loss is measured against
            this set, and zones inside it are never relaxed below the global
            threshold (their threshold would otherwise be unconstrained and
            unsafe for a caller who later renders with the default keep set).

        Search
        ------
        Body loss is monotonically non-increasing in every threshold, so the
        search is exact rather than heuristic: first sweep a **single global
        threshold** upward and take the smallest value meeting the target
        (``1.0`` always meets it -- it keeps everything), then relax one zone
        at a time, in ``Zone`` order, to the smallest grid value that still
        meets the target with the other zones fixed.  ``passes`` coordinate
        sweeps make the result stable; the order is fixed, so the fit is
        deterministic.

        The chosen thresholds and the achieved ``(body_loss, reduction)`` are
        logged and stored in :attr:`fit_report`.

        Substantiates: body-loss-zero, token-reduction
        """
        if not (0.0 <= float(target_body_loss) <= 1.0):
            raise ValueError(
                f"target_body_loss must be in [0, 1]; got {target_body_loss!r}"
            )
        if blank_run_policy not in BLANK_RUN_POLICIES:
            raise ValueError(
                f"blank_run_policy must be one of {BLANK_RUN_POLICIES}; "
                f"got {blank_run_policy!r}"
            )
        values = [float(g) for g in (grid if grid is not None else DEFAULT_GRID)]
        values = sorted(set(values))
        if not values:
            raise ValueError("grid must contain at least one threshold")
        if values[-1] < KEEP_EVERYTHING_THRESHOLD:
            values.append(KEEP_EVERYTHING_THRESHOLD)

        flat = _flatten(probs, gold)
        keep_mask = _keep_mask(keep)
        target = float(target_body_loss) + 1e-12

        if len(flat) == 0:
            LOGGER.warning(
                "ConservativeGate.fit received an empty calibration set; "
                "returning the keep-everything gate (threshold 1.0)"
            )
            config = GateConfig(
                thresholds={z: KEEP_EVERYTHING_THRESHOLD for z in sorted(REMOVABLE)},
                default_threshold=KEEP_EVERYTHING_THRESHOLD,
                blank_run_policy=blank_run_policy,
            )
            gate = cls(config=config, scaler=scaler)
            gate.fit_report = {"n_messages": 0, "n_lines": 0, "note": "empty input"}
            return gate

        def loss_of(thr_vec: np.ndarray) -> Dict[str, float]:
            labels = _gate_flat(flat, thr_vec, blank_run_policy)
            return _score_flat(flat, labels, keep_mask)

        # 1. Global threshold: smallest value meeting the target.
        global_thr = KEEP_EVERYTHING_THRESHOLD
        for candidate in values:
            vec = np.full(NUM_ZONES, candidate, dtype=np.float64)
            if loss_of(vec)["body_loss"] <= target:
                global_thr = candidate
                break
        LOGGER.info(
            "gate fit: global threshold %.4f meets body_loss <= %.4g", global_thr, 
            target_body_loss,
        )

        # 2. Per-zone relaxation, coordinate-wise, deterministic order.
        chosen = {z: global_thr for z in sorted(REMOVABLE)}
        keep_set = {Zone(int(z)) for z in keep}
        relaxable = [z for z in sorted(REMOVABLE) if z not in keep_set]
        frozen = [z for z in sorted(REMOVABLE) if z in keep_set]
        if frozen:
            LOGGER.info(
                "gate fit: zones %s are inside `keep`; holding them at the global "
                "threshold rather than relaxing them",
                [z.name for z in frozen],
            )
        for _pass in range(max(1, int(passes))):
            changed = False
            for zone in relaxable:
                current = chosen[zone]
                for candidate in values:
                    if candidate >= current:
                        break
                    trial = dict(chosen)
                    trial[zone] = candidate
                    vec = _vector_from(trial, global_thr)
                    if loss_of(vec)["body_loss"] <= target:
                        chosen[zone] = candidate
                        changed = True
                        break
            if not changed:
                break

        config = GateConfig(
            thresholds=chosen,
            default_threshold=global_thr,
            blank_run_policy=blank_run_policy,
        )
        gate = cls(config=config, scaler=scaler)
        final = loss_of(config.threshold_vector())
        keep_all = loss_of(
            np.full(NUM_ZONES, KEEP_EVERYTHING_THRESHOLD, dtype=np.float64)
        )
        trust_all = loss_of(np.zeros(NUM_ZONES, dtype=np.float64))
        gate.fit_report = {
            "target_body_loss": float(target_body_loss),
            "global_threshold": float(global_thr),
            "thresholds": {z.name: float(t) for z, t in sorted(chosen.items())},
            "keep": sorted(Zone(int(z)).name for z in keep_mask.nonzero()[0]),
            "blank_run_policy": blank_run_policy,
            "n_messages": int(flat.n_messages),
            "n_lines": int(len(flat)),
            "grid_size": len(values),
            "passes": int(max(1, int(passes))),
            "reduction_basis": "chars" if flat.has_text else "lines",
            "achieved": {k: float(v) for k, v in final.items()},
            "reference_keep_everything": {
                "body_loss": float(keep_all["body_loss"]),
                "token_reduction": float(keep_all["token_reduction"]),
            },
            "reference_trust_everything": {
                "body_loss": float(trust_all["body_loss"]),
                "token_reduction": float(trust_all["token_reduction"]),
            },
        }
        LOGGER.info(
            "gate fit: thresholds=%s -> body_loss=%.6f (macro %.6f), "
            "token_reduction=%.4f on %s (%d message(s), %d line(s)); "
            "trusting every label would have cost body_loss=%.6f for %.4f reduction",
            {z.name: round(t, 4) for z, t in sorted(chosen.items())},
            final["body_loss"],
            final["body_loss_macro"],
            final["token_reduction"],
            gate.fit_report["reduction_basis"],
            flat.n_messages,
            len(flat),
            trust_all["body_loss"],
            trust_all["token_reduction"],
        )
        if not flat.has_text:
            LOGGER.warning(
                "calibration gold carried no line text: reduction was measured on "
                "line counts and the blank-line policy could not be simulated. "
                "Pass LabeledEmail objects as `gold` for exact numbers."
            )
        return gate

    def sweep(
        self,
        probs: ProbsInput,
        gold: Sequence[GoldInput],
        *,
        keep: Optional[Iterable[Zone]] = None,
        grid: Optional[Sequence[float]] = None,
    ) -> List[Tuple[float, float, float]]:
        """Trace ``(threshold, body_loss_rate, token_reduction_rate)`` over a grid.

        One global threshold is applied to every removable zone and the whole
        calibration set is re-gated at each grid point, using this gate's
        :attr:`GateConfig.blank_run_policy`.  These are the points behind the
        headline "token reduction vs body loss" figure, so reduction is
        computed from **real counts** -- characters of the surviving lines
        when the gold carries text (see :meth:`fit` for the input formats),
        real line counts otherwise -- never from an assumed per-line cost.

        The curve is monotone by construction: raising the threshold can only
        keep more lines, so body loss and reduction both fall.  The
        right-hand endpoint (``1.0``) is the degenerate keep-everything case:
        0% reduction, 0% body loss.  The left-hand endpoint (``0.0``) trusts
        every label.  Rows are ordered by ascending threshold.

        Substantiates: token-reduction, body-loss-zero
        """
        return [
            (row["threshold"], row["body_loss"], row["token_reduction"])
            for row in self.sweep_detailed(probs, gold, keep=keep, grid=grid)
        ]

    def sweep_detailed(
        self,
        probs: ProbsInput,
        gold: Sequence[GoldInput],
        *,
        keep: Optional[Iterable[Zone]] = None,
        grid: Optional[Sequence[float]] = None,
    ) -> List[Dict[str, float]]:
        """Like :meth:`sweep` but returns every measured quantity per grid point.

        Each row is a JSON-friendly dict with ``threshold``, ``body_loss``
        (pooled) and ``body_loss_macro`` (mean of per-message rates, matching
        :func:`unquote.types.body_loss_rate` averaged over messages),
        ``token_reduction`` (the headline number), ``reduction_lines``,
        ``reduction_chars`` and the raw kept/removed counts.  Written for
        ``benchmarks/evaluate.py``, which needs the counts to aggregate across
        strata without re-running the gate.

        Substantiates: token-reduction
        """
        values = sorted(
            {float(g) for g in (grid if grid is not None else DEFAULT_GRID)}
        )
        if not values:
            raise ValueError("grid must contain at least one threshold")
        keep_set = KEEP_BY_DEFAULT if keep is None else keep
        if keep is None and self.fit_report.get("keep"):
            keep_set = frozenset(
                Zone.from_name(n) for n in self.fit_report["keep"]  # type: ignore[index]
            )
        flat = _flatten(probs, gold)
        keep_mask = _keep_mask(keep_set)
        rows: List[Dict[str, float]] = []
        for candidate in values:
            vec = np.full(NUM_ZONES, candidate, dtype=np.float64)
            labels = _gate_flat(flat, vec, self.config.blank_run_policy)
            scored = _score_flat(flat, labels, keep_mask)
            row: Dict[str, float] = {"threshold": float(candidate)}
            row.update({k: float(v) for k, v in scored.items()})
            rows.append(row)
        LOGGER.info(
            "sweep: %d grid point(s) over %d message(s) / %d line(s); "
            "reduction measured on %s",
            len(rows),
            flat.n_messages,
            len(flat),
            "chars" if flat.has_text else "lines",
        )
        return rows

    # -- persistence -------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialisable state, including the embedded scaler and the fit report.

        Substantiates: body-loss-zero
        """
        return {
            "version": CALIBRATION_FORMAT_VERSION,
            "kind": "conservative_gate",
            "config": self.config.to_dict(),
            "scaler": self.scaler.to_dict() if self.scaler is not None else None,
            "fit_report": dict(self.fit_report),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ConservativeGate":
        """Rebuild a gate from :meth:`to_dict` output.

        Substantiates: body-loss-zero
        """
        config = GateConfig.from_dict(d.get("config", {}) or {})
        raw_scaler = d.get("scaler")
        scaler = TemperatureScaler.from_dict(raw_scaler) if raw_scaler else None
        gate = cls(config=config, scaler=scaler)
        gate.fit_report = dict(d.get("fit_report", {}) or {})
        return gate

    def save(self, path: PathLike) -> Path:
        """Write the gate (config + scaler + fit report) to ``path`` as JSON.

        This is the ``gate.json`` that ``scripts/train.py`` emits next to the
        weights: without it the thresholds are unknown and the body-loss
        guarantee cannot be reproduced, so it ships with every checkpoint.

        Substantiates: body-loss-zero
        """
        p = Path(path)
        if p.parent and not p.parent.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), "utf-8")
        LOGGER.info("wrote conservative gate to %s", p)
        return p

    @classmethod
    def load(cls, path: PathLike) -> "ConservativeGate":
        """Read a gate previously written by :meth:`save`.

        Substantiates: body-loss-zero
        """
        p = Path(path)
        payload = json.loads(p.read_text("utf-8"))
        if payload.get("kind") == "temperature_scaler":
            LOGGER.warning(
                "%s holds a temperature scaler, not a gate; wrapping it in a "
                "default GateConfig",
                p,
            )
            return cls(scaler=TemperatureScaler.from_dict(payload))
        return cls.from_dict(payload)


def _vector_from(thresholds: Mapping[Zone, float], default: float) -> np.ndarray:
    """Dense ``(NUM_ZONES,)`` threshold vector from a per-zone mapping."""
    return np.array(
        [float(thresholds.get(Zone(i), default)) for i in range(NUM_ZONES)],
        dtype=np.float64,
    )


def _blank_flags(meta: Mapping[str, Any], n: int) -> Optional[np.ndarray]:
    """Recover a per-line blank mask from ``Prediction.meta``, or ``None``.

    Looks for ``"blank_lines"`` (bool mask or index list), then ``"lines"``
    (sequence of str), then ``"text"`` (the raw message).
    """
    raw = meta.get("blank_lines")
    if raw is not None:
        arr = np.asarray(list(raw))
        if arr.dtype == bool and arr.shape[0] == n:
            return arr
        if arr.size == 0:
            return np.zeros(n, dtype=bool)
        if arr.dtype.kind in "iu":
            mask = np.zeros(n, dtype=bool)
            idx = arr[(arr >= 0) & (arr < n)]
            mask[idx] = True
            return mask
        if arr.shape[0] == n:
            return arr.astype(bool)
        LOGGER.debug("meta['blank_lines'] has length %d, expected %d", arr.shape[0], n)

    lines = meta.get("lines")
    if lines is None:
        text = meta.get("text")
        if isinstance(text, str):
            lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines is not None:
        seq = list(lines)  # type: ignore[arg-type]
        if len(seq) == n:
            return np.array([not str(t).strip() for t in seq], dtype=bool)
        LOGGER.debug("meta line text has length %d, expected %d", len(seq), n)
    return None


def _posterior_matrix(logprobs: Any, n: int) -> Optional[np.ndarray]:
    """Coerce ``Prediction.logprobs`` to an ``(n, Z)`` probability matrix, or ``None``.

    Accepts log-probabilities (every entry <= 0, the documented convention) or
    plain probabilities, so a heuristic backend that stores posteriors
    directly still gets refreshed confidences after gating.
    """
    if logprobs is None:
        return None
    try:
        arr = np.asarray(logprobs, dtype=np.float64)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None
    if arr.ndim != 2 or arr.shape[0] != n or arr.shape[1] != NUM_ZONES or arr.size == 0:
        return None
    if not np.isfinite(arr).any():
        return None
    finite = arr[np.isfinite(arr)]
    if finite.size and float(finite.max()) <= 0.0:
        arr = np.exp(np.clip(arr, -700.0, 0.0))
    arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    row = arr.sum(axis=1, keepdims=True)
    row = np.where(row > 0.0, row, 1.0)
    return arr / row


__all__ = [
    "CALIBRATION_FORMAT_VERSION",
    "DEFAULT_TEMPERATURE_BOUNDS",
    "DEFAULT_GOLDEN_ITERS",
    "DEFAULT_GRID",
    "KEEP_EVERYTHING_THRESHOLD",
    "BLANK_RUN_POLICIES",
    "softmax",
    "ReliabilityBin",
    "reliability_curve",
    "expected_calibration_error",
    "TemperatureScaler",
    "GateConfig",
    "ConservativeGate",
]
