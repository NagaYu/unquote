"""Shared, dependency-free data structures passed between Unquote components.

Every stage of the pipeline speaks in these types:

``compose`` / ``damage``  ->  :class:`LabeledEmail`
``features``              ->  :class:`LineFeatures` (+ a dense ``numpy`` matrix)
``model`` / ``decode``    ->  :class:`Prediction`
``calibrate``             ->  :class:`Prediction` with adjusted labels
``savings``               ->  :class:`SavingsReport`

Claims substantiated here
-------------------------
* **body-loss-zero** -- :meth:`LabeledEmail.body_lines` and
  :func:`body_loss_rate` give evaluation a single, unambiguous definition of
  "a body line was deleted", so the headline metric cannot drift between the
  benchmark harness, the tests and the README.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .labels import KEEP_BY_DEFAULT, NUM_ZONES, Zone


@dataclass(frozen=True)
class Line:
    """One physical line of an email, with its provenance.

    ``index`` is the 0-based position in the message.  ``text`` excludes the
    trailing newline.

    Substantiates: structure
    """

    index: int
    text: str

    @property
    def is_blank(self) -> bool:
        """True when the line holds no non-whitespace characters.

        Blank lines carry no evidence of their own; every component treats
        them as inheriting the surrounding zone.

        Substantiates: structure
        """
        return not self.text.strip()


@dataclass
class LabeledEmail:
    """A message plus one gold or predicted zone label per line.

    Attributes
    ----------
    lines:
        Physical lines, newline-stripped.
    labels:
        Parallel list of :class:`~unquote.labels.Zone`, same length as ``lines``.
    meta:
        Free-form provenance: ``source`` (``"synthetic"`` / ``"apache"`` /
        ``"debian"`` ...), ``language`` (ISO 639-1), ``client``
        (``"gmail"`` / ``"outlook"`` / ``"apple_mail"`` ...), ``damage``
        (list of applied damage-layer names), ``license``, ``url``.
        Stratified reporting keys off exactly these fields.

    Substantiates: body-loss-zero
    """

    lines: List[str]
    labels: List[Zone]
    meta: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.lines) != len(self.labels):
            raise ValueError(
                f"lines/labels length mismatch: {len(self.lines)} vs {len(self.labels)}"
            )
        self.labels = [Zone(int(l)) for l in self.labels]

    def __len__(self) -> int:
        return len(self.lines)

    @property
    def text(self) -> str:
        """The message rejoined with newlines, exactly as it was split.

        Substantiates: body-loss-zero
        """
        return "\n".join(self.lines)

    @classmethod
    def from_text(cls, text: str, label: Zone = Zone.BODY, **meta) -> "LabeledEmail":
        """Wrap raw text with a uniform label -- used for unlabeled inference.

        Substantiates: body-loss-zero
        """
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        return cls(lines=lines, labels=[label] * len(lines), meta=dict(meta))

    def body_lines(self) -> List[int]:
        """Indices of lines whose gold label is ``BODY``.

        The denominator of the **body-loss-zero** metric.

        Substantiates: body-loss-zero
        """
        return [i for i, l in enumerate(self.labels) if l == Zone.BODY]

    def zone_spans(self) -> List[Tuple[Zone, int, int]]:
        """Collapse the label sequence into ``(zone, start, end_exclusive)`` runs.

        Substantiates: structure
        """
        spans: List[Tuple[Zone, int, int]] = []
        for i, lab in enumerate(self.labels):
            if spans and spans[-1][0] == lab:
                spans[-1] = (lab, spans[-1][1], i + 1)
            else:
                spans.append((lab, i, i + 1))
        return spans

    def render(self, keep: Iterable[Zone] = KEEP_BY_DEFAULT) -> str:
        """Return only the lines whose label is in ``keep``.

        Substantiates: body-loss-zero
        """
        keep = set(keep)
        return "\n".join(t for t, l in zip(self.lines, self.labels) if l in keep)

    def to_dict(self) -> Dict[str, object]:
        """Serialise to a JSON-safe dict, keeping both numeric and named labels.

        Substantiates: robustness
        """
        return {
            "lines": list(self.lines),
            "labels": [int(l) for l in self.labels],
            "label_names": [l.name for l in self.labels],
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "LabeledEmail":
        """Rebuild from :meth:`to_dict` output.

        Substantiates: robustness
        """
        return cls(
            lines=list(d["lines"]),  # type: ignore[arg-type]
            labels=[Zone(int(x)) for x in d["labels"]],  # type: ignore[union-attr]
            meta=dict(d.get("meta", {})),  # type: ignore[arg-type]
        )


@dataclass
class Prediction:
    """The tagger's output for one message.

    Attributes
    ----------
    labels:
        Final per-line zone after constrained decoding *and* the conservative
        gate.
    confidence:
        Per-line posterior of the chosen label, calibrated to [0, 1].
    raw_labels:
        Labels before the conservative gate ran.  Keeping both lets the
        benchmark quantify exactly how much the gate trades token savings for
        body safety -- the second headline figure.
    logprobs:
        Optional ``(n_lines, NUM_ZONES)`` array of calibrated log-posteriors.
    gated:
        Indices the gate forced back to ``BODY``.

    Substantiates: body-loss-zero
    """

    labels: List[Zone]
    confidence: List[float]
    raw_labels: Optional[List[Zone]] = None
    logprobs: Optional[object] = None  # numpy array; typed loosely to stay import-free
    gated: List[int] = field(default_factory=list)
    meta: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.labels) != len(self.confidence):
            raise ValueError("labels/confidence length mismatch")
        self.labels = [Zone(int(l)) for l in self.labels]
        if self.raw_labels is not None:
            self.raw_labels = [Zone(int(l)) for l in self.raw_labels]

    def __len__(self) -> int:
        return len(self.labels)


@dataclass
class SavingsReport:
    """Token and cost accounting for one message or a corpus.

    Substantiates the **token-reduction** claim.  ``removed_tokens`` and
    ``cost_saved_usd`` are always reported next to ``body_loss_rate`` so a
    reduction number is never presented without its safety number.

    Substantiates: token-reduction
    """

    original_tokens: int
    kept_tokens: int
    model: str
    price_per_mtok_usd: float
    n_messages: int = 1
    tokenizer: str = "unknown"

    @property
    def removed_tokens(self) -> int:
        """Tokens the cleaning step removed.

        Substantiates: token-reduction
        """
        return self.original_tokens - self.kept_tokens

    @property
    def reduction_rate(self) -> float:
        """Fraction of input tokens removed, in [0, 1].

        Always reported beside ``body_loss_rate``: a reduction number without
        its safety number is not meaningful.

        Substantiates: token-reduction
        """
        return self.removed_tokens / self.original_tokens if self.original_tokens else 0.0

    @property
    def cost_original_usd(self) -> float:
        """Input cost of the untouched message at the configured price.

        Substantiates: token-reduction
        """
        return self.original_tokens / 1_000_000 * self.price_per_mtok_usd

    @property
    def cost_kept_usd(self) -> float:
        """Input cost of the cleaned message at the configured price.

        Substantiates: token-reduction
        """
        return self.kept_tokens / 1_000_000 * self.price_per_mtok_usd

    @property
    def cost_saved_usd(self) -> float:
        """Estimated input-cost saving. Input tokens only; excludes caching.

        Substantiates: token-reduction
        """
        return self.cost_original_usd - self.cost_kept_usd


def body_loss_rate(gold: Sequence[Zone], pred: Sequence[Zone],
                   keep: Iterable[Zone] = KEEP_BY_DEFAULT) -> float:
    """Fraction of true ``BODY`` lines that a prediction would delete.

    This is *the* headline safety metric.  A line is "lost" when its gold
    label is ``BODY`` but its predicted label is not in ``keep`` (so the line
    would not survive :meth:`LabeledEmail.render`).  Returns ``0.0`` when the
    message has no body lines at all.

    Substantiates **body-loss-zero**: every benchmark row, every test and the
    README all call this one function.

    Substantiates: body-loss-zero
    """
    keep = set(keep)
    if len(gold) != len(pred):
        raise ValueError(f"length mismatch: gold={len(gold)} pred={len(pred)}")
    total = sum(1 for g in gold if g == Zone.BODY)
    if total == 0:
        return 0.0
    lost = sum(1 for g, p in zip(gold, pred) if g == Zone.BODY and p not in keep)
    return lost / total


__all__ = [
    "Line",
    "LabeledEmail",
    "Prediction",
    "SavingsReport",
    "body_loss_rate",
    "NUM_ZONES",
    "Zone",
]
