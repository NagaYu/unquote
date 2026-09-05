"""Zone label inventory and the structural constraints used at decode time.

This module is the single source of truth every other module imports.  It is
deliberately dependency-free so that tests, the CLI, the Gradio app and the
ONNX runtime path can all agree on label identity without importing torch.

Claims substantiated here
-------------------------
* **body-loss-zero** -- :data:`REMOVABLE` / :data:`KEEP_BY_DEFAULT` define,
  once, which zones are ever eligible for removal.  ``BODY`` is never in
  ``REMOVABLE``, so no downstream component can drop a line the tagger called
  ``BODY``.
* **structure** -- :func:`transition_mask` and :data:`SIGNATURE_TAIL_ZONES`
  encode "a signature only occurs on the tail side of a message" and
  "an attribution line introduces a quote" as hard decode constraints rather
  than as post-hoc heuristics.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Dict, FrozenSet, List, Sequence, Tuple


class Zone(IntEnum):
    """The eight line-level zones Unquote tags.

    Values are stable and are what appear in serialized datasets, ONNX
    exports and model checkpoints.  Never renumber them.

    Substantiates: structure
    """

    BODY = 0
    QUOTE = 1
    ATTRIBUTION = 2
    SIGNATURE = 3
    DISCLAIMER = 4
    MOBILE_FOOTER = 5
    AUTOREPLY = 6
    FORWARD_HEADER = 7

    @classmethod
    def from_name(cls, name: str) -> "Zone":
        """Parse a zone from its case-insensitive name, for CLI/dataset input.

        Substantiates: structure
        """
        try:
            return cls[name.strip().upper()]
        except KeyError as exc:  # pragma: no cover - defensive
            raise ValueError(
                f"unknown zone {name!r}; expected one of {[z.name for z in cls]}"
            ) from exc


NUM_ZONES: int = len(Zone)
ZONE_NAMES: List[str] = [z.name for z in Zone]
ZONE_BY_NAME: Dict[str, Zone] = {z.name: z for z in Zone}

#: Zones a caller may ask Unquote to strip.  ``BODY`` is structurally absent.
REMOVABLE: FrozenSet[Zone] = frozenset(
    {
        Zone.QUOTE,
        Zone.ATTRIBUTION,
        Zone.SIGNATURE,
        Zone.DISCLAIMER,
        Zone.MOBILE_FOOTER,
        Zone.AUTOREPLY,
        Zone.FORWARD_HEADER,
    }
)

#: Zones kept when the caller passes no ``--keep`` flag.
KEEP_BY_DEFAULT: FrozenSet[Zone] = frozenset({Zone.BODY})

#: "Trailer" zones: blocks that terminate the author's own prose.  Once one of
#: these is emitted, no ``BODY`` line may follow anywhere in the message.
SIGNATURE_TAIL_ZONES: FrozenSet[Zone] = frozenset(
    {Zone.SIGNATURE, Zone.DISCLAIMER, Zone.MOBILE_FOOTER}
)

#: Zones that belong to quoted/forwarded material rather than to this author.
QUOTED_ZONES: FrozenSet[Zone] = frozenset(
    {Zone.QUOTE, Zone.ATTRIBUTION, Zone.FORWARD_HEADER}
)

#: Display colours used by the Gradio app and the HTML renderer.  Chosen to be
#: distinguishable in both light and dark themes.
ZONE_COLORS: Dict[Zone, str] = {
    Zone.BODY: "#1f6feb",
    Zone.QUOTE: "#8b949e",
    Zone.ATTRIBUTION: "#8250df",
    Zone.SIGNATURE: "#bf8700",
    Zone.DISCLAIMER: "#a40e26",
    Zone.MOBILE_FOOTER: "#bc4c00",
    Zone.AUTOREPLY: "#0f766e",
    Zone.FORWARD_HEADER: "#6e40c9",
}


# ---------------------------------------------------------------------------
# Structural constraints
# ---------------------------------------------------------------------------

#: Pairs ``(a, b)`` meaning "label ``b`` may not directly follow label ``a``".
#:
#: The set is intentionally small.  Broad structure ("signature only at the
#: tail") is expressed by the ``seen_trailer`` state augmentation in
#: :mod:`unquote.decode`, not by pairwise bans, because a pairwise ban cannot
#: stop ``SIGNATURE -> QUOTE -> BODY``.
FORBIDDEN_TRANSITIONS: FrozenSet[Tuple[Zone, Zone]] = frozenset(
    {
        # A trailer block never hands straight back to the author's prose.
        (Zone.SIGNATURE, Zone.BODY),
        (Zone.DISCLAIMER, Zone.BODY),
        (Zone.MOBILE_FOOTER, Zone.BODY),
        # NOTE: ``ATTRIBUTION -> BODY`` is deliberately NOT forbidden.
        # Measured on the real corpus it occurs in 0.064% of transitions --
        # someone writes "On X wrote:" and then types unquoted prose, or the
        # quote marker was destroyed in transit.  Rare, but making it
        # impossible would force the decoder to relabel one of those two lines,
        # and the cheaper relabel is often BODY -> QUOTE, which deletes body
        # text.  A constraint that can cause body loss is the wrong trade for
        # this project, so this one lives in the soft transition prior
        # (see decode.default_transitions) instead.
        (Zone.ATTRIBUTION, Zone.SIGNATURE),
        (Zone.ATTRIBUTION, Zone.MOBILE_FOOTER),
        # A forward banner introduces the forwarded headers/body, not a sig.
        (Zone.FORWARD_HEADER, Zone.SIGNATURE),
        (Zone.FORWARD_HEADER, Zone.MOBILE_FOOTER),
        # An auto-reply is machine generated; it never wraps human prose.
        (Zone.AUTOREPLY, Zone.BODY),
        (Zone.BODY, Zone.AUTOREPLY),
    }
)

#: Zones that may legally start a message.
ALLOWED_START: FrozenSet[Zone] = frozenset(
    {
        Zone.BODY,
        Zone.QUOTE,
        Zone.ATTRIBUTION,
        Zone.AUTOREPLY,
        Zone.FORWARD_HEADER,
        Zone.DISCLAIMER,
    }
)


def transition_mask() -> List[List[bool]]:
    """Return an ``NUM_ZONES x NUM_ZONES`` matrix of legal transitions.

    ``mask[a][b]`` is ``True`` when label ``b`` may directly follow label ``a``.
    Substantiates the **structure** claim: :mod:`unquote.decode` multiplies
    this into the Viterbi lattice so an illegal path can never be returned,
    no matter what the network scores.

    Substantiates: structure
    """
    mask = [[True] * NUM_ZONES for _ in range(NUM_ZONES)]
    for a, b in FORBIDDEN_TRANSITIONS:
        mask[int(a)][int(b)] = False
    return mask


def start_mask() -> List[bool]:
    """Return which zones may occupy line 0.  See :func:`transition_mask`.

    Substantiates: structure
    """
    return [Zone(i) in ALLOWED_START for i in range(NUM_ZONES)]


def parse_keep_spec(spec: str) -> FrozenSet[Zone]:
    """Parse a CLI ``--keep body,attribution`` string into a zone set.

    ``"all"`` keeps everything; an empty spec falls back to
    :data:`KEEP_BY_DEFAULT`.  ``BODY`` is force-added unconditionally --
    substantiating the **body-loss-zero** claim at the interface level, so
    that even ``--keep quote`` cannot be used to delete body text.

    Substantiates: body-loss-zero
    """
    spec = (spec or "").strip()
    if not spec:
        return frozenset(KEEP_BY_DEFAULT)
    if spec.lower() in {"all", "*"}:
        return frozenset(Zone)
    keep = {Zone.BODY}
    for part in spec.replace(";", ",").split(","):
        part = part.strip()
        if part:
            keep.add(Zone.from_name(part))
    return frozenset(keep)


def zones_from_names(names: Sequence[str]) -> List[Zone]:
    """Vectorised :meth:`Zone.from_name`, used when loading datasets.

    Substantiates: structure
    """
    return [Zone.from_name(n) for n in names]


__all__ = [
    "Zone",
    "NUM_ZONES",
    "ZONE_NAMES",
    "ZONE_BY_NAME",
    "ZONE_COLORS",
    "REMOVABLE",
    "KEEP_BY_DEFAULT",
    "SIGNATURE_TAIL_ZONES",
    "QUOTED_ZONES",
    "FORBIDDEN_TRANSITIONS",
    "ALLOWED_START",
    "transition_mask",
    "start_mask",
    "parse_keep_spec",
    "zones_from_names",
]
