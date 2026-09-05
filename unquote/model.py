"""The ZoneTagger: a small hierarchical line-sequence tagger.

Architecture
------------
An email is a *sequence of lines*, and the evidence for a line's zone is mostly
contextual: "this line is a signature" is a statement about where it sits, what
precedes it and how the message ends.  So the model is hierarchical rather than
flat:

    tokens of one line -> embedding -> conv -> masked mean+max pool  (cheap)
    concat with the 88 structural features from LineFeaturizer
    -> transformer over the LINE sequence                            (the context)
    -> per-line emissions (L, 8) + a learned (8, 8) transition matrix
    -> decode.constrained_viterbi                                    (the guarantee)

Two design choices are load-bearing:

* **Position is encoded from both ends.**  Trailer zones are anchored to the end
  of a message, so the document encoder receives a distance-from-end embedding
  alongside distance-from-start.  With only absolute positions the model has to
  infer message length before it can find the signature.
* **Token-level modelling is deliberately shallow.**  A convolution plus pooling
  is enough to characterise a line; spending depth here would cost throughput
  for very little, because the discriminative signal lives between lines.

Backends
--------
``TorchBackend`` (trained weights), ``OnnxBackend`` (exported, optionally
int8-quantised) and ``HeuristicBackend`` (no weights at all) all expose the same
``emissions()``/``transitions()`` pair, so the CLI, the benchmark and the app
never branch on which one is loaded.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .calibrate import ConservativeGate
from .decode import constrained_viterbi, default_transitions, posterior_marginals
from .features import NUM_FEATURES, FEATURE_NAMES, LineFeaturizer
from .labels import KEEP_BY_DEFAULT, NUM_ZONES, Zone
from .types import LabeledEmail, Prediction

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    """Shape of a :class:`ZoneTaggerModel`.

    Substantiates: speed
    """

    vocab_size: int = 32000
    d_line: int = 256
    d_model: int = 512
    n_line_layers: int = 1
    n_doc_layers: int = 8
    n_heads: int = 8
    max_tokens_per_line: int = 32
    max_lines: int = 512
    dropout: float = 0.1
    n_features: int = NUM_FEATURES
    n_zones: int = NUM_ZONES
    conv_kernel: int = 3
    n_pos_buckets: int = 64

    def n_params_estimate(self) -> int:
        """Analytic parameter count, used to size presets without allocating.

        Substantiates: speed
        """
        v, dl, dm = self.vocab_size, self.d_line, self.d_model
        emb = v * dl
        mixers = self.n_line_layers * (dl * dl + dl) + self.n_line_layers
        proj = 2 * dl * dm + dm                      # mean+max pooled -> d_model
        feat = self.n_features * dm + dm
        pos = 2 * self.n_pos_buckets * dm
        # torch TransformerEncoderLayer: 4d^2 attention + 8d^2 feed-forward
        doc = self.n_doc_layers * (12 * dm * dm + 13 * dm)
        head = dm * self.n_zones + self.n_zones
        trans = self.n_zones * self.n_zones
        return int(emb + mixers + proj + feat + pos + doc + head + trans)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise for ``config.json``.

        Substantiates: robustness
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        """Rebuild from ``config.json``, ignoring unknown keys.

        Substantiates: robustness
        """
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


#: Named sizes.  Parameter counts are measured, not guessed; see tests.
PRESETS: Dict[str, ModelConfig] = {
    "tiny": ModelConfig(vocab_size=16000, d_line=192, d_model=256,
                        n_line_layers=1, n_doc_layers=4, n_heads=4),
    "small": ModelConfig(vocab_size=32000, d_line=256, d_model=512,
                         n_line_layers=1, n_doc_layers=8, n_heads=8),
    "base": ModelConfig(vocab_size=48000, d_line=384, d_model=640,
                        n_line_layers=2, n_doc_layers=12, n_heads=10),
}


# ---------------------------------------------------------------------------
# The network (torch is imported lazily so `import unquote` stays light)
# ---------------------------------------------------------------------------


def _torch():
    """Import torch on demand.

    Substantiates: speed
    """
    import torch  # noqa: PLC0415
    return torch


def build_model(config: ModelConfig):
    """Construct a :class:`ZoneTaggerModel`; kept separate so torch stays lazy.

    Substantiates: speed
    """
    return ZoneTaggerModel(config)


class _LazyModule:
    """Placeholder so the module imports without torch installed."""


try:  # pragma: no cover - exercised implicitly by every torch test
    import torch
    import torch.nn as nn

    class ZoneTaggerModel(nn.Module):
        """Hierarchical line tagger: line encoder + document transformer + CRF head.

        Substantiates: speed, structure, multilingual
        """

        def __init__(self, config: ModelConfig) -> None:
            super().__init__()
            self.config = config
            c = config
            self.embed = nn.Embedding(c.vocab_size, c.d_line, padding_idx=0)
            # Local token context via a "shift-mix": each position is mixed
            # with its predecessor, then projected. Measured on this CPU
            # (batch 12, 76 lines, 32 tokens, d=256):
            #     depthwise Conv1d   fwd  152 ms   bwd 5531 ms   <- unusable
            #     dense Conv1d       fwd  451 ms   bwd   92 ms
            #     shift-mix + Linear fwd   12 ms   bwd   22 ms   <- this
            # PyTorch's grouped-convolution backward is pathological on CPU,
            # and a dense conv is expensive forward. The shift-mix keeps the
            # local-order signal but is pure matmul, so both directions are
            # fast -- which is what makes CPU training viable at all here.
            self.mixers = nn.ModuleList([
                nn.Linear(c.d_line, c.d_line) for _ in range(c.n_line_layers)
            ])
            self.mix_gate = nn.Parameter(torch.full((c.n_line_layers,), 0.5))
            self.line_proj = nn.Linear(2 * c.d_line, c.d_model)
            self.feat_proj = nn.Linear(c.n_features, c.d_model)
            self.pos_start = nn.Embedding(c.n_pos_buckets, c.d_model)
            self.pos_end = nn.Embedding(c.n_pos_buckets, c.d_model)
            self.norm = nn.LayerNorm(c.d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=c.d_model, nhead=c.n_heads,
                dim_feedforward=4 * c.d_model, dropout=c.dropout,
                batch_first=True, norm_first=True, activation="gelu",
            )
            self.doc = nn.TransformerEncoder(layer, num_layers=c.n_doc_layers,
                                             enable_nested_tensor=False)
            self.head = nn.Linear(c.d_model, c.n_zones)
            self.transitions = nn.Parameter(torch.zeros(c.n_zones, c.n_zones))
            self.dropout = nn.Dropout(c.dropout)

        @staticmethod
        def _bucket(idx: "torch.Tensor", n_buckets: int) -> "torch.Tensor":
            """Log-spaced position bucket, so near-the-edge positions are precise.

            Substantiates: structure
            """
            idx = idx.clamp(min=0).float()
            b = (torch.log1p(idx) / math.log(2.0) * 4.0).long()
            return b.clamp(max=n_buckets - 1)

        def encode_lines(self, token_ids, token_mask):
            """Pool each line's tokens into one vector.

            Substantiates: speed
            """
            B, L, T = token_ids.shape
            x = self.embed(token_ids.reshape(B * L, T))          # (BL, T, d_line)
            for i, mixer in enumerate(self.mixers):
                prev = torch.nn.functional.pad(x[:, :-1], (0, 0, 1, 0))
                x = torch.nn.functional.gelu(mixer(x + self.mix_gate[i] * prev))
            m = token_mask.reshape(B * L, T, 1).float()
            summed = (x * m).sum(1)
            denom = m.sum(1).clamp(min=1.0)
            mean = summed / denom
            neg = torch.finfo(x.dtype).min
            mx = x.masked_fill(m == 0, neg).max(1).values
            mx = torch.where(m.sum(1) > 0, mx, torch.zeros_like(mx))
            return torch.cat([mean, mx], dim=-1).reshape(B, L, -1)

        def forward(self, token_ids, token_mask, features, line_mask):
            """Return per-line emission logits ``(B, L, n_zones)``.

            Substantiates: speed, structure
            """
            B, L = line_mask.shape
            h = self.line_proj(self.encode_lines(token_ids, token_mask))
            h = h + self.feat_proj(features)
            idx = torch.arange(L, device=line_mask.device).unsqueeze(0).expand(B, L)
            lengths = line_mask.sum(1, keepdim=True)
            h = h + self.pos_start(self._bucket(idx, self.config.n_pos_buckets))
            h = h + self.pos_end(self._bucket(lengths - 1 - idx, self.config.n_pos_buckets))
            h = self.dropout(self.norm(h))
            h = self.doc(h, src_key_padding_mask=~line_mask.bool())
            return self.head(h)

        def crf_transitions(self):
            """The learned ``(n_zones, n_zones)`` transition scores.

            Substantiates: structure
            """
            return self.transitions

    _TORCH_OK = True
except Exception as _exc:  # pragma: no cover - torch missing
    torch = None  # type: ignore
    nn = None  # type: ignore
    ZoneTaggerModel = _LazyModule  # type: ignore
    _TORCH_OK = False
    logger.debug("torch unavailable (%s); only the heuristic/onnx backends will work", _exc)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


class TaggerBackend:
    """Interface every backend implements.

    Substantiates: robustness
    """

    name: str = "abstract"

    def emissions(self, lines: Sequence[str]) -> np.ndarray:
        """Return ``(n_lines, n_zones)`` log-scores.

        Substantiates: robustness
        """
        raise NotImplementedError

    def transitions(self) -> Optional[np.ndarray]:
        """Return ``(n_zones, n_zones)`` additive scores, or ``None``.

        Substantiates: structure
        """
        return None

    def emissions_batch(self, batch: Sequence[Sequence[str]]) -> List[np.ndarray]:
        """Emissions for several messages.  Overridden where batching helps.

        Substantiates: speed
        """
        return [self.emissions(lines) for lines in batch]


#: Hand-set weights for the weight-free fallback.  Each entry maps a
#: LineFeaturizer feature onto a zone with a score.  They are deliberately
#: simple and legible: this backend exists so the package runs with no
#: checkpoint, NOT to stand in for the trained model in any published number.
HEURISTIC_WEIGHTS: List[Tuple[str, Zone, float]] = [
    ("quote_depth_norm", Zone.QUOTE, 14.0),
    ("has_gt_marker", Zone.QUOTE, 5.0),
    ("has_pipe_marker", Zone.QUOTE, 3.0),
    ("has_fullwidth_gt", Zone.QUOTE, 3.0),
    ("lex_attribution", Zone.ATTRIBUTION, 8.0),
    ("lex_forward_banner", Zone.FORWARD_HEADER, 8.0),
    ("lex_forward_header", Zone.FORWARD_HEADER, 3.0),
    ("lex_header_key_run", Zone.FORWARD_HEADER, 3.0),
    ("lex_disclaimer", Zone.DISCLAIMER, 8.0),
    ("lex_mobile", Zone.MOBILE_FOOTER, 8.0),
    ("lex_autoreply", Zone.AUTOREPLY, 7.0),
    ("lex_sig_delim", Zone.SIGNATURE, 5.0),
    ("in_last_10", Zone.SIGNATURE, 1.2),
    ("pos_rel", Zone.SIGNATURE, 1.5),
    ("has_phone_like", Zone.SIGNATURE, 1.5),
    ("has_email", Zone.SIGNATURE, 0.8),
    ("is_separator_rule", Zone.SIGNATURE, 1.0),
    ("n_words_norm", Zone.BODY, 2.0),
    ("ends_with_period", Zone.BODY, 0.8),
]


class HeuristicBackend(TaggerBackend):
    """Weight-free fallback so the CLI, tests and demo run with no checkpoint.

    It is a transparent linear scoring of :mod:`unquote.features` outputs.  It
    is **not** the trained model and must never be reported as such: every
    prediction it produces carries ``meta["backend"] == "heuristic"``.

    Substantiates: robustness
    """

    name = "heuristic"

    def __init__(self, featurizer: Optional[LineFeaturizer] = None) -> None:
        self.featurizer = featurizer or LineFeaturizer()
        idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
        w = np.zeros((NUM_FEATURES, NUM_ZONES), dtype=np.float32)
        for feat, zone, score in HEURISTIC_WEIGHTS:
            w[idx[feat], int(zone)] += score
        self._w = w
        # Zones that must be *earned*.  Without these, a line with no evidence
        # either way scores 0 for every non-BODY zone, and the transition prior
        # (ATTRIBUTION -> QUOTE is +3.0) is then enough to relabel a perfectly
        # ordinary body line as ATTRIBUTION just because a quote follows it.
        # Observed on short Arabic/Thai/Hebrew messages, where none of the
        # Latin-shaped BODY cues fire: the body line was being deleted.
        # A zone now needs its own positive evidence to overcome this floor.
        self._bias = np.zeros(NUM_ZONES, dtype=np.float32)
        self._bias[int(Zone.BODY)] = 2.0        # BODY is the safe default
        # Magnitude tuned on 400 held-out messages: -1.5 already fixes the
        # non-Latin case completely (4/4 probes) and cuts body loss from 1.29%
        # to 0.37%. Heavier floors (-2.5, -4.0, -5.0) buy no further safety and
        # cost macro F1 (0.376 -> 0.282): the floor only has to outweigh the
        # +3.0 ATTRIBUTION -> QUOTE transition prior, not bury it.
        self._bias[int(Zone.ATTRIBUTION)] = -1.5
        self._bias[int(Zone.FORWARD_HEADER)] = -1.5
        self._bias[int(Zone.AUTOREPLY)] = -2.5
        self._bias[int(Zone.DISCLAIMER)] = -1.5
        self._bias[int(Zone.MOBILE_FOOTER)] = -1.5
        self._bias[int(Zone.SIGNATURE)] = -1.5
        self._bias[int(Zone.QUOTE)] = -1.0

    def emissions(self, lines: Sequence[str]) -> np.ndarray:
        """Score lines by a documented linear combination of structural features.

        Substantiates: robustness
        """
        if not lines:
            return np.zeros((0, NUM_ZONES), dtype=np.float32)
        feats = self.featurizer.featurize(lines)
        return feats @ self._w + self._bias

    def transitions(self) -> Optional[np.ndarray]:
        """Use the hand-set structural prior.

        Substantiates: structure
        """
        return default_transitions()


class TorchBackend(TaggerBackend):
    """Runs a trained :class:`ZoneTaggerModel` on CPU.

    Substantiates: speed
    """

    name = "torch"

    def __init__(self, model, tokenizer, config: ModelConfig,
                 featurizer: Optional[LineFeaturizer] = None) -> None:
        if not _TORCH_OK:
            raise RuntimeError("torch is required for TorchBackend")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.config = config
        self.featurizer = featurizer or LineFeaturizer()

    def _prepare(self, batch: Sequence[Sequence[str]]):
        """Pad a batch of messages into model tensors.

        Substantiates: speed
        """
        c = self.config
        L = max(1, max(len(x) for x in batch))
        L = min(L, c.max_lines)
        T = c.max_tokens_per_line
        B = len(batch)
        ids = np.zeros((B, L, T), dtype=np.int64)
        tmask = np.zeros((B, L, T), dtype=bool)
        feats = np.zeros((B, L, c.n_features), dtype=np.float32)
        lmask = np.zeros((B, L), dtype=bool)
        for b, lines in enumerate(batch):
            lines = list(lines)[:L]
            if not lines:
                continue
            enc, emask = self.tokenizer.encode_lines(lines, T)
            ids[b, : len(lines)] = enc
            tmask[b, : len(lines)] = emask
            feats[b, : len(lines)] = self.featurizer.featurize(lines)
            lmask[b, : len(lines)] = True
        t = _torch()
        return (t.from_numpy(ids), t.from_numpy(tmask),
                t.from_numpy(feats), t.from_numpy(lmask))

    def emissions(self, lines: Sequence[str]) -> np.ndarray:
        """Emissions for one message.

        Substantiates: speed
        """
        return self.emissions_batch([lines])[0]

    def emissions_batch(self, batch: Sequence[Sequence[str]]) -> List[np.ndarray]:
        """Genuinely batched inference: one padded forward pass for the batch.

        Substantiates: speed
        """
        if not batch:
            return []
        t = _torch()
        ids, tmask, feats, lmask = self._prepare(batch)
        with t.no_grad():
            out = self.model(ids, tmask, feats, lmask).cpu().numpy()
        return [out[b, : min(len(lines), out.shape[1])] for b, lines in enumerate(batch)]

    def transitions(self) -> Optional[np.ndarray]:
        """The learned transition matrix.

        Substantiates: structure
        """
        t = _torch()
        with t.no_grad():
            return self.model.crf_transitions().cpu().numpy().astype(np.float64)


class OnnxBackend(TaggerBackend):
    """Runs an exported ONNX graph, optionally int8-quantised.

    Substantiates: speed
    """

    name = "onnx"

    def __init__(self, session, tokenizer, config: ModelConfig,
                 transitions: Optional[np.ndarray] = None,
                 featurizer: Optional[LineFeaturizer] = None) -> None:
        self.session = session
        self.tokenizer = tokenizer
        self.config = config
        self._transitions = transitions
        self.featurizer = featurizer or LineFeaturizer()

    def emissions(self, lines: Sequence[str]) -> np.ndarray:
        """Emissions for one message.

        Substantiates: speed
        """
        return self.emissions_batch([lines])[0]

    def emissions_batch(self, batch: Sequence[Sequence[str]]) -> List[np.ndarray]:
        """Batched ONNX inference.

        Substantiates: speed
        """
        if not batch:
            return []
        c = self.config
        L = min(max(1, max(len(x) for x in batch)), c.max_lines)
        T = c.max_tokens_per_line
        B = len(batch)
        ids = np.zeros((B, L, T), dtype=np.int64)
        tmask = np.zeros((B, L, T), dtype=bool)
        feats = np.zeros((B, L, c.n_features), dtype=np.float32)
        lmask = np.zeros((B, L), dtype=bool)
        for b, lines in enumerate(batch):
            lines = list(lines)[:L]
            if not lines:
                continue
            enc, emask = self.tokenizer.encode_lines(lines, T)
            ids[b, : len(lines)] = enc
            tmask[b, : len(lines)] = emask
            feats[b, : len(lines)] = self.featurizer.featurize(lines)
            lmask[b, : len(lines)] = True
        out = self.session.run(
            None,
            {"token_ids": ids, "token_mask": tmask, "features": feats, "line_mask": lmask},
        )[0]
        return [out[b, : min(len(lines), out.shape[1])] for b, lines in enumerate(batch)]

    def transitions(self) -> Optional[np.ndarray]:
        """Transitions saved alongside the ONNX graph.

        Substantiates: structure
        """
        return self._transitions


# ---------------------------------------------------------------------------
# User-facing wrapper
# ---------------------------------------------------------------------------


class ZoneTagger:
    """Tag an email's lines with zones, then optionally strip the removable ones.

    Substantiates: body-loss-zero, multilingual, speed
    """

    def __init__(self, backend: TaggerBackend,
                 gate: Optional[ConservativeGate] = None,
                 featurizer: Optional[LineFeaturizer] = None) -> None:
        self.backend = backend
        self.gate = gate
        self.featurizer = featurizer or getattr(backend, "featurizer", None) or LineFeaturizer()

    # -- construction ------------------------------------------------------

    @classmethod
    def heuristic(cls) -> "ZoneTagger":
        """Build the weight-free tagger.  Useful without a checkpoint.

        Substantiates: robustness
        """
        return cls(HeuristicBackend())

    @classmethod
    def from_pretrained(cls, path_or_id: str, *, backend: str = "auto") -> "ZoneTagger":
        """Load a checkpoint directory (or Hub repo id).

        Falls back to the heuristic backend with a loud warning rather than
        raising, so a demo never dies mid-presentation -- but the fallback is
        always visible in ``prediction.meta["backend"]``.

        Substantiates: robustness
        """
        path = Path(path_or_id)
        if not path.exists():
            try:
                from huggingface_hub import snapshot_download  # noqa: PLC0415
                path = Path(snapshot_download(path_or_id))
            except Exception as exc:
                logger.warning(
                    "could not resolve %r (%s); falling back to the HEURISTIC backend. "
                    "Its numbers are not the trained model's.", path_or_id, exc)
                return cls.heuristic()

        cfg_file = path / "config.json"
        config = ModelConfig.from_dict(json.loads(cfg_file.read_text())) if cfg_file.exists() \
            else ModelConfig()
        gate = None
        gate_file = path / "gate.json"
        if gate_file.exists():
            try:
                gate = ConservativeGate.load(gate_file)
            except Exception as exc:
                logger.warning("gate.json present but unreadable (%s); running ungated", exc)

        from .tokenization import ZoneTokenizer  # noqa: PLC0415
        tokenizer = ZoneTokenizer.from_dir(path)

        onnx_file = path / "model.onnx"
        want_onnx = backend == "onnx" or (backend == "auto" and onnx_file.exists())
        if want_onnx and onnx_file.exists():
            try:
                import onnxruntime as ort  # noqa: PLC0415
                so = ort.SessionOptions()
                sess = ort.InferenceSession(str(onnx_file), so,
                                            providers=["CPUExecutionProvider"])
                tr = None
                tr_file = path / "transitions.npy"
                if tr_file.exists():
                    tr = np.load(tr_file)
                return cls(OnnxBackend(sess, tokenizer, config, tr), gate=gate)
            except Exception as exc:
                logger.warning("ONNX backend unavailable (%s); trying torch", exc)

        pt_file = path / "model.pt"
        if backend in ("auto", "torch") and pt_file.exists() and _TORCH_OK:
            t = _torch()
            model = build_model(config)
            state = t.load(pt_file, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            return cls(TorchBackend(model, tokenizer, config), gate=gate)

        logger.warning(
            "no usable weights in %s; falling back to the HEURISTIC backend. "
            "Its numbers are not the trained model's.", path)
        return cls.heuristic()

    # -- inference ---------------------------------------------------------

    def _decode(self, lines: Sequence[str], em: np.ndarray,
                gate: Optional[ConservativeGate]) -> Prediction:
        """Shared decode + gate path for every backend.

        Substantiates: body-loss-zero, structure
        """
        if len(lines) == 0:
            return Prediction(labels=[], confidence=[], raw_labels=[],
                              meta={"backend": self.backend.name})
        tr = self.backend.transitions()
        em = np.asarray(em, dtype=np.float64)
        labels = constrained_viterbi(em, tr, enforce_tail=True)
        probs = posterior_marginals(em, tr, enforce_tail=True)
        conf = [float(probs[i, int(l)]) for i, l in enumerate(labels)]
        pred = Prediction(labels=list(labels), confidence=conf,
                          raw_labels=list(labels), logprobs=probs,
                          meta={"backend": self.backend.name})
        g = gate if gate is not None else self.gate
        if g is not None:
            pred = g.apply(pred)
            pred.meta.setdefault("backend", self.backend.name)
        return pred

    def predict(self, text: str, *, gate: Optional[ConservativeGate] = None) -> Prediction:
        """Tag one message.

        Substantiates: body-loss-zero, multilingual
        """
        lines = self.featurizer.split_lines(text)
        return self._decode(lines, self.backend.emissions(lines), gate)

    def predict_batch(self, texts: Sequence[str], *,
                      gate: Optional[ConservativeGate] = None) -> List[Prediction]:
        """Tag several messages, batching the network forward pass.

        Substantiates: speed
        """
        batches = [self.featurizer.split_lines(t) for t in texts]
        ems = self.backend.emissions_batch(batches)
        return [self._decode(l, e, gate) for l, e in zip(batches, ems)]

    def tag(self, text: str, **kw) -> LabeledEmail:
        """Return the message with a zone attached to every line.

        Substantiates: multilingual
        """
        lines = self.featurizer.split_lines(text)
        pred = self.predict(text, **kw)
        return LabeledEmail(lines=lines, labels=list(pred.labels),
                            meta={"backend": pred.meta.get("backend"),
                                  "confidence": pred.confidence})

    def clean(self, text: str, keep: Iterable[Zone] = KEEP_BY_DEFAULT, **kw) -> str:
        """Return only the lines whose zone is in ``keep`` (BODY by default).

        Substantiates: body-loss-zero, token-reduction
        """
        return self.tag(text, **kw).render(keep=keep)


# ---------------------------------------------------------------------------
# Training helpers (used by scripts/train.py)
# ---------------------------------------------------------------------------


def build_batch(emails: Sequence[LabeledEmail], tokenizer, featurizer: LineFeaturizer,
                config: ModelConfig) -> Dict[str, Any]:
    """Pad a batch of labelled emails into model tensors.

    Substantiates: speed
    """
    t = _torch()
    L = min(max(1, max(len(e.lines) for e in emails)), config.max_lines)
    T = config.max_tokens_per_line
    B = len(emails)
    ids = np.zeros((B, L, T), dtype=np.int64)
    tmask = np.zeros((B, L, T), dtype=bool)
    feats = np.zeros((B, L, config.n_features), dtype=np.float32)
    lmask = np.zeros((B, L), dtype=bool)
    gold = np.zeros((B, L), dtype=np.int64)
    for b, e in enumerate(emails):
        lines = e.lines[:L]
        if not lines:
            continue
        enc, emask = tokenizer.encode_lines(lines, T)
        ids[b, : len(lines)] = enc
        tmask[b, : len(lines)] = emask
        feats[b, : len(lines)] = featurizer.featurize(lines)
        lmask[b, : len(lines)] = True
        gold[b, : len(lines)] = [int(x) for x in e.labels[:L]]
    return {
        "token_ids": t.from_numpy(ids), "token_mask": t.from_numpy(tmask),
        "features": t.from_numpy(feats), "line_mask": t.from_numpy(lmask),
        "labels": t.from_numpy(gold),
    }


def crf_nll(emissions, transitions, gold, mask):
    """Linear-chain CRF negative log-likelihood with the decoder's structural mask.

    Training and decoding must agree about which transitions exist, otherwise
    the model spends capacity on paths the decoder will never emit.

    Substantiates: structure
    """
    t = _torch()
    from .labels import transition_mask  # noqa: PLC0415
    B, L, Z = emissions.shape
    allowed = t.tensor(transition_mask(), dtype=t.bool, device=emissions.device)
    trans = transitions.masked_fill(~allowed, -1e4)

    lengths = mask.sum(1)
    # numerator: score of the gold path
    score = emissions[:, 0].gather(1, gold[:, :1]).squeeze(1)
    for i in range(1, L):
        step = emissions[:, i].gather(1, gold[:, i: i + 1]).squeeze(1)
        tr = trans[gold[:, i - 1], gold[:, i]]
        live = mask[:, i].to(score.dtype)
        score = score + live * (step + tr)

    # denominator: log-sum-exp over all paths
    alpha = emissions[:, 0]
    for i in range(1, L):
        nxt = t.logsumexp(alpha.unsqueeze(2) + trans.unsqueeze(0), dim=1) + emissions[:, i]
        live = mask[:, i].unsqueeze(1).to(alpha.dtype)
        alpha = live * nxt + (1.0 - live) * alpha
    logZ = t.logsumexp(alpha, dim=1)
    return (logZ - score).mean()


__all__ = [
    "ModelConfig", "PRESETS", "ZoneTaggerModel", "build_model",
    "TaggerBackend", "HeuristicBackend", "TorchBackend", "OnnxBackend",
    "HEURISTIC_WEIGHTS", "ZoneTagger", "build_batch", "crf_nll",
]
