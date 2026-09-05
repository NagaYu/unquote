"""Unquote -- email zone segmentation that never deletes body text.

Unquote tags every line of an email as one of eight zones (body, quote,
attribution, signature, disclaimer, mobile footer, auto-reply, forward header)
so that quoted history and boilerplate can be stripped before the message is
handed to an expensive model.

What Unquote guarantees, and what it does not
---------------------------------------------
* **It guarantees it will not delete your body text.**  Removal is gated by a
  calibrated per-zone confidence threshold, and anything below threshold stays
  ``BODY``.  That is the metric we optimise and the one the tests enforce.
* **It does not guarantee a perfect split.**  Leftover quoted lines are an
  accepted outcome of that trade: when the model is unsure, the line survives.
  Any claim of "complete" segmentation would be a claim we cannot keep.

Quick start
-----------
>>> from unquote import ZoneTagger
>>> tagger = ZoneTagger.from_pretrained("unquote-small")   # or .heuristic()
>>> tagger.clean(raw_email)

Submodules are imported lazily so that ``import unquote`` stays cheap and does
not drag in torch for callers that only need the label definitions.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

from .labels import (  # noqa: F401  (cheap, dependency-free, always available)
    KEEP_BY_DEFAULT,
    NUM_ZONES,
    REMOVABLE,
    ZONE_COLORS,
    ZONE_NAMES,
    Zone,
    parse_keep_spec,
)
from .types import (  # noqa: F401
    LabeledEmail,
    Prediction,
    SavingsReport,
    body_loss_rate,
)

#: Attribute name -> module that provides it.  Resolved on first access.
_LAZY: dict = {
    "LineFeaturizer": "unquote.features",
    "LineFeatures": "unquote.features",
    "featurize_text": "unquote.features",
    "ZoneTagger": "unquote.model",
    "ModelConfig": "unquote.model",
    "PRESETS": "unquote.model",
    "constrained_viterbi": "unquote.decode",
    "posterior_marginals": "unquote.decode",
    "ConservativeGate": "unquote.calibrate",
    "GateConfig": "unquote.calibrate",
    "TemperatureScaler": "unquote.calibrate",
    "TokenSavingsReporter": "unquote.savings",
    "count_tokens": "unquote.savings",
    "ThreadComposer": "unquote.compose",
    "ComposeConfig": "unquote.compose",
    "apply_damage": "unquote.damage",
    "DAMAGE_LAYERS": "unquote.damage",
}


def __getattr__(name: str) -> Any:
    """Resolve a public name to its submodule on first access.

    Keeps ``import unquote`` free of torch, tokenizers and talon while still
    letting callers write ``from unquote import ZoneTagger``.

    Substantiates: speed
    """
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module 'unquote' has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value  # cache so later lookups skip this path
    return value


def __dir__():
    return sorted(list(globals()) + list(_LAZY))


if TYPE_CHECKING:  # pragma: no cover - static analysers only
    from .calibrate import ConservativeGate, GateConfig, TemperatureScaler
    from .compose import ComposeConfig, ThreadComposer
    from .damage import DAMAGE_LAYERS, apply_damage
    from .decode import constrained_viterbi, posterior_marginals
    from .features import LineFeatures, LineFeaturizer, featurize_text
    from .model import PRESETS, ModelConfig, ZoneTagger
    from .savings import TokenSavingsReporter, count_tokens

__all__ = [
    "__version__",
    "Zone", "NUM_ZONES", "ZONE_NAMES", "ZONE_COLORS", "REMOVABLE", "KEEP_BY_DEFAULT",
    "parse_keep_spec", "LabeledEmail", "Prediction", "SavingsReport", "body_loss_rate",
    *sorted(_LAZY),
]
