"""Sub-word tokenisation for the per-line encoder.

Unquote reads a message one *line* at a time, so the tokenizer's job is narrow
and unusual: turn a short string -- often a quote marker plus a fragment of a
sentence, often not English -- into at most ``max_tokens_per_line`` ids, fast,
and never fail.

Two implementations satisfy that, and both live here:

``ZoneTokenizer``
    A byte-level BPE vocabulary trained on the corpus with the HuggingFace
    ``tokenizers`` library.  Byte-level means every possible input already has a
    representation: Japanese, Cyrillic, mojibake, a raw ``\\xff`` -- there is no
    ``<unk>`` cliff for text the vocabulary has not seen, which is exactly the
    failure mode a multilingual email tagger must not have.

``ByteTokenizer``
    A 260-symbol table (4 specials + 256 raw UTF-8 byte values) with no trained
    state at all.  It is what ``ZoneTokenizer`` falls back to when no
    ``tokenizer.json`` exists, so the package, the CLI, the tests and the demo
    all run correctly straight from a checkout with zero downloads.  It costs
    sequence length, not correctness.

Nothing in this module touches the network, and nothing here imports torch --
``encode_lines`` returns plain numpy arrays that :mod:`unquote.model` turns into
tensors.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

LOGGER = logging.getLogger(__name__)

#: Bumped when the special-token layout changes; a checkpoint is only valid for
#: the layout it was trained against.
TOKENIZER_FORMAT_VERSION: int = 1

PAD_TOKEN: str = "<pad>"
BOS_TOKEN: str = "<bos>"
EOS_TOKEN: str = "<eos>"
UNK_TOKEN: str = "<unk>"

#: Special ids are pinned so that the byte fallback and a trained BPE agree.
PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
UNK_ID: int = 3

SPECIAL_TOKENS: List[str] = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
N_SPECIAL: int = len(SPECIAL_TOKENS)

#: Byte fallback vocabulary: 4 specials + one symbol per possible byte value.
BYTE_VOCAB_SIZE: int = N_SPECIAL + 256

#: Default on-disk names, shared with ``scripts/train_tokenizer.py`` and
#: ``ZoneTagger.from_pretrained``.
TOKENIZER_FILENAME: str = "tokenizer.json"

PathLike = Union[str, "os.PathLike[str]"]


def _as_path(path: PathLike) -> Path:
    return Path(os.fspath(path)).expanduser()


class ByteTokenizer:
    """Trained-state-free tokenizer over raw UTF-8 bytes.

    Ids ``0..3`` are the specials; byte value ``b`` maps to ``b + 4``.  Encoding
    is a single ``str.encode`` plus a list comprehension, so it is roughly as
    cheap as tokenisation can be, and it is total: every string, in every
    script, with any amount of mojibake, encodes without an ``<unk>`` and
    round-trips through :meth:`decode`.

    The cost is sequence length -- a Japanese line needs ~3 ids per character
    where a trained BPE needs ~1 -- which matters for a 32-token line budget.
    Use it as the zero-configuration default, and train a
    :class:`ZoneTokenizer` for the real model.

    Substantiates: multilingual, robustness
    """

    name: str = "byte"
    vocab_size: int = BYTE_VOCAB_SIZE
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    unk_id: int = UNK_ID

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"ByteTokenizer(vocab_size={self.vocab_size})"

    def encode(self, text: str) -> List[int]:
        """Encode one string to a list of ids, without special tokens.

        Substantiates: multilingual, robustness
        """
        if not text:
            return []
        return [b + N_SPECIAL for b in text.encode("utf-8", errors="replace")]

    def encode_batch(self, texts: Sequence[str]) -> List[List[int]]:
        """Encode many strings.  Present so the two backends share an interface.

        Substantiates: speed
        """
        return [self.encode(t) for t in texts]

    def decode(self, ids: Sequence[int]) -> str:
        """Inverse of :meth:`encode`; specials are dropped.

        Substantiates: robustness
        """
        raw = bytes(
            int(i) - N_SPECIAL for i in ids if N_SPECIAL <= int(i) < BYTE_VOCAB_SIZE
        )
        return raw.decode("utf-8", errors="replace")


class ZoneTokenizer:
    """The tokenizer the model is trained and served with.

    Wraps a HuggingFace ``tokenizers`` byte-level BPE when one has been trained,
    and a :class:`ByteTokenizer` otherwise.  Callers do not branch: they call
    :meth:`encode_lines` and get the same ``(ids, mask)`` contract either way,
    with ``vocab_size`` reporting whichever vocabulary is actually in force so a
    :class:`~unquote.model.ModelConfig` can be sized against it.

    Every encoded line starts with ``<bos>``.  That is not decoration: it
    guarantees at least one unmasked token per line, which keeps the per-line
    attention softmax well defined for blank lines -- of which real email has a
    great many.

    Substantiates: multilingual, robustness, speed
    """

    def __init__(self, backend: Optional[Any] = None, *, name: Optional[str] = None) -> None:
        """Wrap ``backend`` (a ``tokenizers.Tokenizer``), or fall back to bytes.

        Substantiates: robustness
        """
        if backend is None:
            backend = ByteTokenizer()
        self._backend = backend
        self.is_byte_fallback: bool = isinstance(backend, ByteTokenizer)
        self.name: str = name or ("byte" if self.is_byte_fallback else "bytelevel-bpe")

    # -- introspection ------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"ZoneTokenizer(name={self.name!r}, vocab_size={self.vocab_size})"

    @property
    def vocab_size(self) -> int:
        """Number of distinct ids, including the four specials.

        Substantiates: robustness
        """
        if self.is_byte_fallback:
            return BYTE_VOCAB_SIZE
        return int(self._backend.get_vocab_size())

    @property
    def pad_id(self) -> int:
        """Id of ``<pad>`` -- always 0, by construction, in both backends.

        Substantiates: robustness
        """
        return PAD_ID

    @property
    def bos_id(self) -> int:
        """Id of ``<bos>``, prepended to every line.

        Substantiates: robustness
        """
        return BOS_ID

    @property
    def eos_id(self) -> int:
        """Id of ``<eos>``.

        Substantiates: robustness
        """
        return EOS_ID

    @property
    def unk_id(self) -> int:
        """Id of ``<unk>``.  A byte-level vocabulary never emits it.

        Substantiates: multilingual, robustness
        """
        return UNK_ID

    @property
    def backend(self) -> Any:
        """The wrapped implementation, for tests and ``scripts/train_tokenizer.py``.

        Substantiates: robustness
        """
        return self._backend

    # -- encoding -----------------------------------------------------------

    def encode(self, text: str) -> List[int]:
        """Encode one string to ids, without special tokens.

        Substantiates: multilingual
        """
        if not text:
            return []
        if self.is_byte_fallback:
            return self._backend.encode(text)
        return list(self._backend.encode(text, add_special_tokens=False).ids)

    def encode_lines(
        self,
        lines: Sequence[str],
        max_tokens_per_line: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Encode a message's lines into a padded ``(n, T)`` id matrix.

        Returns ``(ids, mask)`` where ``ids`` is int64 ``(n, max_tokens_per_line)``
        padded with :data:`PAD_ID` and ``mask`` is the matching bool array of
        real positions.  Position 0 of every row is ``<bos>`` and is always
        unmasked, so ``mask.any(axis=1)`` is ``True`` everywhere -- including
        blank lines.

        Long lines are truncated to their first ``T - 1`` content tokens.  The
        head is what carries the structural signal (quote markers, ``"On ... X
        wrote:"``, ``"-----Original Message-----"``, a ``"From:"`` key), and the
        featuriser separately supplies length, wrap-width and character-mix
        statistics for the part that was cut.

        Substantiates: multilingual, speed, robustness
        """
        t = max(2, int(max_tokens_per_line))
        n = len(lines)
        ids = np.full((n, t), PAD_ID, dtype=np.int64)
        mask = np.zeros((n, t), dtype=bool)
        if n == 0:
            return ids, mask

        encoded = self._encode_many(list(lines))
        for i, seq in enumerate(encoded):
            take = seq[: t - 1]
            ids[i, 0] = BOS_ID
            mask[i, 0] = True
            k = len(take)
            if k:
                ids[i, 1 : 1 + k] = take
                mask[i, 1 : 1 + k] = True
        return ids, mask

    def encode_documents(
        self,
        documents: Sequence[Sequence[str]],
        max_tokens_per_line: int = 32,
        max_lines: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode a *batch* of messages into ``(B, L, T)`` tensors' worth of numpy.

        Returns ``(ids, token_mask, line_mask)``.  ``L`` is the longest message
        in the batch, clipped to ``max_lines``.  Padded lines still carry a
        ``<bos>`` so that no per-line attention row is entirely masked; they are
        excluded from the document level by ``line_mask``.

        Encoding the whole batch in one call is what lets the trained backend
        run a single padded forward pass per batch instead of one per message --
        the mechanism behind the throughput number.

        Substantiates: speed, robustness
        """
        b = len(documents)
        cap = max(1, int(max_lines))
        lengths = [min(len(d), cap) for d in documents]
        length = max(lengths) if lengths else 0
        length = max(1, length)
        t = max(2, int(max_tokens_per_line))

        ids = np.full((b, length, t), PAD_ID, dtype=np.int64)
        token_mask = np.zeros((b, length, t), dtype=bool)
        line_mask = np.zeros((b, length), dtype=bool)
        # Padded rows still need a legal (unmasked) BOS position.
        ids[:, :, 0] = BOS_ID
        token_mask[:, :, 0] = True

        for i, doc in enumerate(documents):
            k = lengths[i]
            if k == 0:
                continue
            row_ids, row_mask = self.encode_lines(list(doc)[:k], t)
            ids[i, :k] = row_ids
            token_mask[i, :k] = row_mask
            line_mask[i, :k] = True
        return ids, token_mask, line_mask

    def _encode_many(self, lines: List[str]) -> List[List[int]]:
        """Encode a list of lines, using the backend's batch path when it has one.

        Substantiates: speed
        """
        if self.is_byte_fallback:
            return self._backend.encode_batch(lines)
        # ``tokenizers`` rejects an empty batch and releases the GIL per batch,
        # so the batch path is both required and materially faster.
        non_empty = [ln if ln else " " for ln in lines]
        encodings = self._backend.encode_batch(non_empty, add_special_tokens=False)
        out: List[List[int]] = []
        for ln, enc in zip(lines, encodings):
            out.append([] if not ln else list(enc.ids))
        return out

    # -- training / persistence --------------------------------------------

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 32000,
        min_frequency: int = 2,
        special_tokens: Optional[Sequence[str]] = None,
        show_progress: bool = False,
    ) -> "ZoneTokenizer":
        """Train a byte-level BPE vocabulary from an iterable of raw messages.

        No download and no pretrained checkpoint is involved: the alphabet is
        seeded with the full 256-symbol byte alphabet so the resulting
        vocabulary covers every language in the corpus and every language that
        is not, which is the property the multilingual claim rests on.

        ``special_tokens`` defaults to :data:`SPECIAL_TOKENS` and must keep
        ``<pad>``/``<bos>``/``<eos>``/``<unk>`` in positions 0-3; the trainer
        assigns ids in list order, and both this class and the model assume it.

        Raises ``ImportError`` when the ``tokenizers`` package is absent --
        training is an explicit, optional step, unlike inference.

        Substantiates: multilingual, token-reduction
        """
        tokenizers = _import_tokenizers()
        specials = list(special_tokens) if special_tokens else list(SPECIAL_TOKENS)
        if specials[:N_SPECIAL] != SPECIAL_TOKENS:
            raise ValueError(
                "special_tokens must start with "
                f"{SPECIAL_TOKENS}; got {specials[:N_SPECIAL]}"
            )
        if int(vocab_size) <= len(specials) + 256:
            raise ValueError(
                f"vocab_size={vocab_size} leaves no room for merges above the "
                f"{len(specials) + 256}-symbol byte alphabet"
            )

        backend = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token=None))
        backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = tokenizers.decoders.ByteLevel()
        trainer = tokenizers.trainers.BpeTrainer(
            vocab_size=int(vocab_size),
            min_frequency=int(min_frequency),
            special_tokens=specials,
            initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
            show_progress=bool(show_progress),
        )
        backend.train_from_iterator(texts, trainer=trainer)
        tok = cls(backend)
        LOGGER.info(
            "trained byte-level BPE tokenizer: %d merges -> vocab_size=%d",
            max(tok.vocab_size - len(specials) - 256, 0),
            tok.vocab_size,
        )
        return tok

    @classmethod
    def train_from_files(
        cls,
        files: Sequence[PathLike],
        *,
        vocab_size: int = 32000,
        min_frequency: int = 2,
        show_progress: bool = False,
    ) -> "ZoneTokenizer":
        """Train from plain-text files, streaming them line by line.

        Substantiates: multilingual, token-reduction
        """

        def _iter() -> Iterable[str]:
            for f in files:
                with _as_path(f).open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        yield line.rstrip("\n")

        return cls.train(
            _iter(),
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            show_progress=show_progress,
        )

    def save(self, path: PathLike) -> Path:
        """Write ``tokenizer.json`` to ``path`` (a file, or a directory).

        The byte fallback has no trained state, so it serialises a tiny JSON
        marker instead; reloading it reconstructs the same 260-symbol table.

        Substantiates: robustness
        """
        p = _as_path(path)
        if p.is_dir() or not p.suffix:
            p.mkdir(parents=True, exist_ok=True)
            p = p / TOKENIZER_FILENAME
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
        if self.is_byte_fallback:
            p.write_text(
                json.dumps(
                    {
                        "unquote_tokenizer": "byte",
                        "version": TOKENIZER_FORMAT_VERSION,
                        "vocab_size": BYTE_VOCAB_SIZE,
                        "special_tokens": SPECIAL_TOKENS,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            self._backend.save(str(p))
        LOGGER.info("wrote tokenizer to %s (%s)", p, self.name)
        return p

    @classmethod
    def load(cls, path: PathLike) -> "ZoneTokenizer":
        """Load a tokenizer from a ``tokenizer.json`` file or a directory.

        Raises ``FileNotFoundError`` if nothing is there -- callers that want a
        silent fallback should use :meth:`from_dir`.

        Substantiates: robustness
        """
        p = _as_path(path)
        if p.is_dir():
            p = p / TOKENIZER_FILENAME
        if not p.is_file():
            raise FileNotFoundError(f"no tokenizer at {p}")
        head = p.read_text(encoding="utf-8", errors="replace")[:512]
        if '"unquote_tokenizer"' in head and '"byte"' in head:
            return cls(ByteTokenizer())
        tokenizers = _import_tokenizers()
        backend = tokenizers.Tokenizer.from_file(str(p))
        return cls(backend)

    @classmethod
    def from_dir(cls, path: Optional[PathLike], *, warn: bool = True) -> "ZoneTokenizer":
        """Load from a directory, or return the byte fallback if that is not possible.

        This is the path :meth:`unquote.model.ZoneTagger.from_pretrained` takes.
        A missing or unreadable ``tokenizer.json`` is a warning, never an error,
        because a working tagger with a longer id sequence beats no tagger.

        Substantiates: robustness
        """
        if path is not None:
            try:
                return cls.load(path)
            except FileNotFoundError:
                if warn:
                    LOGGER.warning(
                        "no %s under %s; falling back to the %d-symbol byte "
                        "tokenizer (correct, but longer id sequences)",
                        TOKENIZER_FILENAME,
                        path,
                        BYTE_VOCAB_SIZE,
                    )
            except Exception as exc:  # pragma: no cover - corrupt file path
                if warn:
                    LOGGER.warning(
                        "could not load tokenizer from %s (%s); falling back to bytes",
                        path,
                        exc,
                    )
        return cls(ByteTokenizer())

    @classmethod
    def byte(cls) -> "ZoneTokenizer":
        """The explicit byte-fallback tokenizer, for tests and the demo.

        Substantiates: robustness
        """
        return cls(ByteTokenizer())

    def to_dict(self) -> Dict[str, Any]:
        """Small provenance record embedded in ``config.json``.

        Substantiates: robustness
        """
        return {
            "name": self.name,
            "vocab_size": self.vocab_size,
            "byte_fallback": self.is_byte_fallback,
            "version": TOKENIZER_FORMAT_VERSION,
        }


def _import_tokenizers() -> Any:
    """Import the optional ``tokenizers`` package with an actionable error.

    Kept out of module scope so that importing :mod:`unquote.tokenization`
    never requires the training extra -- and never touches the network.

    Substantiates: robustness
    """
    try:
        import tokenizers  # noqa: F401  (imported for its submodules)
        from tokenizers import decoders, models, pre_tokenizers, trainers  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "training or loading a BPE tokenizer needs the 'tokenizers' package "
            "(pip install 'unquote[train]'); ZoneTokenizer.byte() works without it"
        ) from exc
    return tokenizers


__all__ = [
    "TOKENIZER_FORMAT_VERSION",
    "TOKENIZER_FILENAME",
    "PAD_TOKEN",
    "BOS_TOKEN",
    "EOS_TOKEN",
    "UNK_TOKEN",
    "PAD_ID",
    "BOS_ID",
    "EOS_ID",
    "UNK_ID",
    "SPECIAL_TOKENS",
    "N_SPECIAL",
    "BYTE_VOCAB_SIZE",
    "ByteTokenizer",
    "ZoneTokenizer",
]
