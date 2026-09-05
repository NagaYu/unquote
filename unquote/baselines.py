"""Comparison systems -- the honesty layer of the benchmark.

Why this module exists
----------------------
A headline like "Unquote beats talon" is only worth printing if talon was given
a fair run.  Two things make that unusually hard here:

1. **talon does not import on a modern interpreter.**  It needs ``cchardet``
   (no wheels for Python 3.11+) and ``sklearn.externals.joblib`` (removed in
   scikit-learn 0.23).  The lazy option is to record "talon: import error" and
   claim a win.  :func:`install_talon_shims` instead repairs the import so
   talon actually runs.
2. **talon fails silently.**  Its ML signature classifier is a pickle produced
   by a long-dead scikit-learn.  On scikit-learn 1.7 it unpickles into an
   object whose ``coef_`` is a ``joblib`` ``NDArrayWrapper``; the first
   ``predict`` call raises ``AttributeError: 'NDArrayWrapper' object has no
   attribute 'T'``, talon catches that internally, logs it, and returns
   ``signature=None``.  A benchmark that just called ``talon.signature.extract``
   would report a talon that never finds a signature and would never learn why.
   :class:`TalonBaseline` probes for this at construction time, records the
   result in :attr:`TalonBaseline.ml_signature_available` and writes the exact
   failure into :attr:`TalonBaseline.notes`, which the benchmark and the README
   print verbatim.

Zone mapping is the other place a comparison can quietly cheat.  Each baseline
here maps only what its own library actually decided:

* text a baseline **kept** becomes :attr:`~unquote.labels.Zone.BODY` -- including
  disclaimers, mobile footers and auto-reply blocks, because a baseline that has
  no concept of those zones genuinely does leave them in the output;
* text a baseline **discarded** becomes :attr:`~unquote.labels.Zone.QUOTE`;
* only an explicit signature decision becomes
  :attr:`~unquote.labels.Zone.SIGNATURE`;
* :attr:`~unquote.labels.Zone.ATTRIBUTION` is assigned to a discarded line only
  when the baseline's *own* pattern table identifies it (for talon,
  ``talon.quotations.SPLITTER_PATTERNS``).  Unquote's regex tables from
  :mod:`unquote.features` are never used to score a competitor -- doing so would
  lend talon our multilingual coverage and then measure the loan.

Claims substantiated here
-------------------------
* **multilingual** -- the baselines are run unmodified on every language in the
  corpus; the per-language gap they show is the measurement, not a bug to patch.
* **body-loss-zero** -- baselines are mapped into the same eight zones and the
  same one-label-per-line contract, so ``body_loss_rate`` compares like with
  like.
* **robustness** -- alignment from a baseline's returned *text* back to the
  original *line list* survives the whitespace and line-splitting mutations
  these libraries perform internally.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

from .features import LineFeaturizer
from .labels import NUM_ZONES, ZONE_NAMES, Zone

logger = logging.getLogger(__name__)

#: Human-readable status for every baseline that has been *attempted* in this
#: process: ``"ok: ..."`` when it initialised, ``"unavailable: ..."`` when it
#: did not.  :func:`available_baselines` refreshes it; the benchmark and the
#: README print it so an omitted system is never mistaken for a lost system.
BASELINE_STATUS: Dict[str, str] = {}

#: Bump when :data:`LLM_PROMPT_TEMPLATE` changes: it is part of the cache key, so
#: a reworded prompt can never be served stale answers from an old run.
LLM_PROMPT_VERSION: int = 1

#: Where :func:`available_baselines` looks for a recorded LLM run.
DEFAULT_LLM_CACHE: Path = (
    Path(__file__).resolve().parent.parent / "benchmarks" / "llm_cache.jsonl"
)

_FEATURIZER = LineFeaturizer()


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class BaselineUnavailable(RuntimeError):
    """Raised when a baseline cannot run in this environment.

    The benchmark catches this and records "not run" for that system rather
    than substituting a degraded stand-in, so a missing competitor is never
    silently converted into a favourable number.

    Substantiates: robustness
    """


class LLMBaselineUnavailable(BaselineUnavailable):
    """Raised when the LLM baseline has neither a cache hit nor a callable.

    :class:`LLMPromptBaseline` never invents labels.  With no cached response
    and no ``call_fn`` it refuses, and the benchmark row stays empty.

    Substantiates: robustness
    """


def _set_status(name: str, status: str) -> None:
    """Record a baseline's availability in :data:`BASELINE_STATUS`.

    Substantiates: robustness
    """
    BASELINE_STATUS[name] = status


# ---------------------------------------------------------------------------
# The protocol
# ---------------------------------------------------------------------------


class Baseline(Protocol):
    """One comparison system: text in, one :class:`~unquote.labels.Zone` per line.

    Implementations must return exactly
    ``len(LineFeaturizer().split_lines(text))`` labels -- the same line
    definition the gold data and the tagger use.  Anything else makes
    ``body_loss_rate`` compare misaligned sequences.

    Substantiates: body-loss-zero
    """

    name: str

    def predict(self, text: str) -> List[Zone]:
        """Label every line of ``text``.

        Substantiates: body-loss-zero
        """
        ...


# ---------------------------------------------------------------------------
# Alignment: baseline text -> our line list
# ---------------------------------------------------------------------------


def _norm(s: str) -> str:
    """Whitespace-normalise one line for alignment comparisons.

    Substantiates: robustness
    """
    return " ".join(s.split())


def align_labels(
    lines: Sequence[str],
    spans: Sequence[Tuple[Zone, str]],
    *,
    default: Zone = Zone.BODY,
    inherit_blanks: bool = True,
    min_fuzzy_len: int = 4,
) -> List[Zone]:
    """Map ``(zone, text)`` chunks returned by a baseline back onto ``lines``.

    talon and email-reply-parser hand back *strings*, not line indices, and both
    mutate the text on the way (talon splits a line when a splitter pattern is
    preceded by prose; email-reply-parser collapses multi-line ``On ... wrote:``
    headers, injects a newline before ``_______`` rules and strips every
    fragment).  Comparing raw strings would therefore drop labels for reasons
    that have nothing to do with segmentation quality.

    The alignment walks ``spans`` in order with a monotonically advancing cursor
    and, per chunk line, tries three matches against the whitespace-normalised
    original: exact, *merged* (the chunk line equals several consecutive
    originals joined -- the collapsed-header case), and *contained* (the chunk
    line is a piece of one original -- the injected-newline case).  Order is
    never violated, so a repeated line such as ``">"`` cannot be matched
    backwards.

    Lines the spans never account for are resolved in three passes: unassigned
    lines strictly inside a matched span take that span's zone; blank lines
    inherit the nearest preceding assignment (and failing that, the nearest
    following one), matching the corpus convention that a blank line belongs to
    the block above it; whatever is still unassigned becomes ``default``.  For a
    baseline whose spans describe what it *kept*, passing ``default=Zone.QUOTE``
    makes "everything the baseline discarded" fall out correctly.

    Substantiates: robustness, body-loss-zero
    """
    n = len(lines)
    if n == 0:
        return []
    norm = [_norm(l) for l in lines]
    assigned: List[Optional[Zone]] = [None] * n

    cursor = 0
    for zone, text in spans:
        if not text:
            continue
        chunk = [_norm(c) for c in str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        chunk = [c for c in chunk if c]
        first_hit: Optional[int] = None
        last_hit: Optional[int] = None
        for c in chunk:
            hit_lo, hit_hi, next_cursor = _match_chunk_line(norm, c, cursor, min_fuzzy_len)
            if hit_lo is None or hit_hi is None or next_cursor is None:
                continue
            for j in range(hit_lo, hit_hi + 1):
                assigned[j] = zone
            first_hit = hit_lo if first_hit is None else first_hit
            last_hit = hit_hi
            cursor = next_cursor
        if first_hit is not None and last_hit is not None:
            for j in range(first_hit, last_hit + 1):
                if assigned[j] is None:
                    assigned[j] = zone

    if inherit_blanks:
        last_seen: Optional[Zone] = None
        for i in range(n):
            if assigned[i] is not None:
                last_seen = assigned[i]
            elif not norm[i] and last_seen is not None:
                assigned[i] = last_seen
        next_seen: Optional[Zone] = None
        for i in range(n - 1, -1, -1):
            if assigned[i] is not None:
                next_seen = assigned[i]
            elif not norm[i] and next_seen is not None:
                assigned[i] = next_seen

    return [a if a is not None else default for a in assigned]


def _match_chunk_line(
    norm: Sequence[str], chunk: str, cursor: int, min_fuzzy_len: int
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Find ``chunk`` in ``norm[cursor:]``; return ``(lo, hi, next_cursor)``.

    Exact match first, then the merged and contained fallbacks documented on
    :func:`align_labels`.  Returns ``(None, None, None)`` when the chunk line
    cannot be placed, which the caller treats as "leave it to the fill passes"
    rather than as an error.

    Substantiates: robustness
    """
    n = len(norm)
    for j in range(cursor, n):
        if norm[j] == chunk:
            return j, j, j + 1

    # Merged: the baseline joined several of our lines into one.
    for j in range(cursor, n):
        if not norm[j] or not chunk.startswith(norm[j]):
            continue
        acc = norm[j]
        k = j
        while k + 1 < n and acc != chunk and chunk.startswith(acc):
            nxt = (acc + " " + norm[k + 1]).strip() if norm[k + 1] else acc
            if not chunk.startswith(nxt):
                break
            acc = nxt
            k += 1
        if acc == chunk:
            return j, k, k + 1

    # Contained: the baseline split one of our lines, or stripped a prefix.
    if len(chunk) >= min_fuzzy_len:
        for j in range(cursor, n):
            if chunk in norm[j]:
                return j, j, j
    return None, None, None


def _fit_length(labels: Sequence[Zone], n: int, pad: Zone = Zone.BODY) -> List[Zone]:
    """Force a label sequence to exactly ``n`` entries.

    Padding uses ``BODY`` -- the keep-by-default zone -- so a truncation bug in a
    baseline can never be turned into extra token savings for it.

    Substantiates: body-loss-zero
    """
    out = [Zone(int(l)) for l in labels[:n]]
    if len(out) < n:
        out.extend([pad] * (n - len(out)))
    return out


# ---------------------------------------------------------------------------
# talon compatibility shims
# ---------------------------------------------------------------------------

#: What :func:`install_talon_shims` actually injected, for the record.
TALON_SHIMS: Dict[str, str] = {}


def install_talon_shims() -> None:
    """Make ``import talon`` possible on a modern Python / scikit-learn.

    talon is unmaintained.  Three of its dependencies moved out from under it:

    ``cchardet``
        A C charset detector with no wheels for Python 3.11+.  ``talon.utils``
        only ever calls ``cchardet.detect``, so a module object delegating to
        the pure-Python ``chardet`` is a complete substitute.  Without this,
        ``import talon`` raises ``ModuleNotFoundError: No module named
        'cchardet'`` -- verified on this machine.

    ``sklearn.externals.joblib``
        Removed in scikit-learn 0.23.  talon's ``signature/__init__.py``
        imports it to load the shipped classifier pickles.  Installed both as
        an attribute on ``sklearn.externals`` and in ``sys.modules`` so that
        ``import sklearn.externals.joblib`` and ``from sklearn.externals import
        joblib`` both resolve.

    ``sklearn.svm.classes`` / ``sklearn.linear_model.stochastic_gradient``
        Pre-0.22 module paths baked into the pickles themselves.  Aliased to
        their modern private counterparts so unpickling can find the classes.

    Idempotent, and safe to call when talon is not installed -- it touches only
    the shim modules, never talon.  It also never overwrites a genuine module:
    if a real ``cchardet`` is importable it is left alone.

    Substantiates: robustness
    """
    # --- cchardet -> chardet -------------------------------------------------
    if "cchardet" not in sys.modules:
        try:
            __import__("cchardet")
            TALON_SHIMS["cchardet"] = "not needed (real cchardet importable)"
        except ImportError:
            try:
                import chardet  # noqa: WPS433 - optional bench dependency
            except ImportError:
                TALON_SHIMS["cchardet"] = "FAILED (chardet not installed)"
                logger.warning(
                    "cannot shim cchardet: chardet is not installed; "
                    "install the 'bench' extra to run the talon baseline"
                )
            else:
                shim = types.ModuleType("cchardet")
                shim.__doc__ = (
                    "Unquote compatibility shim: delegates to chardet because "
                    "cchardet has no wheels for this Python."
                )
                shim.detect = chardet.detect  # type: ignore[attr-defined]
                shim.detect_with_confidence = chardet.detect  # type: ignore[attr-defined]
                shim.__version__ = "0.0.0+unquote-shim"  # type: ignore[attr-defined]
                sys.modules["cchardet"] = shim
                TALON_SHIMS["cchardet"] = f"shimmed -> chardet {getattr(chardet, '__version__', '?')}"

    # --- sklearn.externals.joblib -> joblib ---------------------------------
    try:
        import joblib  # noqa: WPS433 - optional bench dependency
        import sklearn  # noqa: WPS433
    except ImportError:
        TALON_SHIMS.setdefault(
            "sklearn.externals.joblib", "FAILED (scikit-learn/joblib not installed)"
        )
    else:
        externals = sys.modules.get("sklearn.externals")
        if externals is None:
            try:
                import sklearn.externals as externals  # type: ignore[no-redef]
            except ImportError:
                externals = types.ModuleType("sklearn.externals")
                externals.__doc__ = "Unquote compatibility shim."
                sys.modules["sklearn.externals"] = externals
                sklearn.externals = externals  # type: ignore[attr-defined]
        if getattr(externals, "joblib", None) is not joblib:
            externals.joblib = joblib  # type: ignore[attr-defined]
        sys.modules["sklearn.externals.joblib"] = joblib
        TALON_SHIMS["sklearn.externals.joblib"] = (
            f"shimmed -> joblib {getattr(joblib, '__version__', '?')}"
        )

        # --- legacy pickle module paths -------------------------------------
        for legacy, modern, fallback in (
            ("sklearn.svm.classes", "sklearn.svm._classes", "sklearn.svm"),
            (
                "sklearn.linear_model.stochastic_gradient",
                "sklearn.linear_model._stochastic_gradient",
                "sklearn.linear_model",
            ),
        ):
            if legacy in sys.modules:
                continue
            target = None
            for candidate in (modern, fallback):
                try:
                    target = __import__(candidate, fromlist=["*"])
                    break
                except ImportError:
                    continue
            if target is None:
                TALON_SHIMS[legacy] = "FAILED (no target module)"
                continue
            sys.modules[legacy] = target
            parent_name, _, leaf = legacy.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is not None and not hasattr(parent, leaf):
                setattr(parent, leaf, target)
            TALON_SHIMS[legacy] = f"aliased -> {target.__name__}"


class _LogCapture(logging.Handler):
    """Collect log records emitted under a logger while a probe runs.

    talon logs its classifier failure and then returns ``None``.  Capturing the
    record is the only way to report *why* the ML path is dead instead of just
    that it produced nothing.

    Substantiates: robustness
    """

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: List[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Store one record.

        Substantiates: robustness
        """
        self.records.append(record)


#: A synthetic message used to probe talon's ML signature classifier.  Nothing
#: here belongs to a real person; the address is in the reserved
#: ``example.com`` domain and the number in the reserved ``555-01xx`` range.
TALON_PROBE_MESSAGE: str = (
    "Hi Dana,\n"
    "\n"
    "The revised schedule works on our side. I will send the updated deck\n"
    "tomorrow morning.\n"
    "\n"
    "Best,\n"
    "Robin\n"
    "\n"
    "--\n"
    "Robin Marsh\n"
    "Operations, Example Industries\n"
    "+1 555 0142 | robin@example.com\n"
)


# ---------------------------------------------------------------------------
# talon
# ---------------------------------------------------------------------------


class TalonBaseline(Baseline):
    """Mailgun's talon: ``quotations`` plus the bruteforce signature extractor.

    Construction installs the compatibility shims, imports talon, initialises
    it, and then *probes* the ML signature classifier with
    :data:`TALON_PROBE_MESSAGE`.  The probe result lands in
    :attr:`ml_signature_available` and the full story in :attr:`notes`, which
    the benchmark writes into ``results.json`` and the README quotes.  On this
    machine the probe fails -- talon's pickle predates scikit-learn's removal of
    ``joblib.numpy_pickle.NDArrayWrapper`` -- so the ML path is dead and the
    documented bruteforce fallback is used instead.  Reporting a talon score
    without saying which of its two signature engines ran would be meaningless.

    Zone mapping
    ------------
    ``extract_from_plain`` gives the reply; ``bruteforce.extract_signature``
    splits that into prose and signature.  Prose -> ``BODY``, signature ->
    ``SIGNATURE``, every line talon discarded -> ``QUOTE``.  With
    ``mark_attribution=True`` (the default) a discarded line that matches one of
    ``talon.quotations.SPLITTER_PATTERNS`` -- talon's own table, never Unquote's
    -- is promoted to ``ATTRIBUTION``.  Lines talon *kept* are never promoted:
    crediting talon with removing something it left in the output would inflate
    its token reduction.

    Substantiates: multilingual, robustness
    """

    name = "talon"

    def __init__(self, *, mark_attribution: bool = True, name: str = "talon") -> None:
        """Import, initialise and probe talon; raise if it cannot run.

        Substantiates: robustness
        """
        self.name = name
        self.mark_attribution = mark_attribution
        self.ml_signature_available: bool = False
        self.n_errors: int = 0
        self.notes: str = ""

        install_talon_shims()
        try:
            import talon  # noqa: WPS433 - optional bench dependency
            import talon.quotations as talon_quotations  # noqa: WPS433
            from talon.signature.bruteforce import (  # noqa: WPS433
                extract_signature as _bruteforce,
            )
        except Exception as exc:  # pragma: no cover - depends on environment
            _set_status(name, f"unavailable: import talon failed ({exc!r})")
            raise BaselineUnavailable(f"talon is not usable here: {exc!r}") from exc

        self._talon = talon
        self._quotations = talon_quotations
        self._bruteforce = _bruteforce
        self._version = _dist_version("talon")
        self._splitters = list(getattr(talon_quotations, "SPLITTER_PATTERNS", []))

        init_note = "talon.init() ok"
        try:
            talon.init()
        except Exception as exc:  # pragma: no cover - depends on environment
            init_note = f"talon.init() raised {exc!r} (ML models not loaded)"
            logger.warning("talon.init() failed: %r", exc)

        self.ml_signature_available, ml_note = self._probe_ml_signature()
        self.notes = self._build_notes(init_note, ml_note)
        _set_status(
            name,
            "ok: talon {v}, quotations + signature.bruteforce, "
            "ml_signature_available={ml}".format(
                v=self._version, ml=self.ml_signature_available
            ),
        )

    # -- probing ------------------------------------------------------------

    def _probe_ml_signature(self) -> Tuple[bool, str]:
        """Run talon's ML signature extractor once and report what happened.

        talon catches classifier errors internally and returns
        ``signature=None``, so "did it work?" can only be answered by calling it
        on a message that obviously has a signature and watching both the return
        value and talon's own log stream.

        Substantiates: robustness
        """
        try:
            import talon.signature  # noqa: WPS433
        except Exception as exc:  # pragma: no cover - depends on environment
            return False, f"talon.signature could not be imported ({exc!r})"

        talon_logger = logging.getLogger("talon")
        capture = _LogCapture()
        old_propagate = talon_logger.propagate
        old_level = talon_logger.level
        talon_logger.propagate = False
        talon_logger.setLevel(logging.DEBUG)
        talon_logger.addHandler(capture)
        try:
            _text, signature = talon.signature.extract(
                TALON_PROBE_MESSAGE, sender="robin@example.com"
            )
        except Exception as exc:  # pragma: no cover - depends on environment
            talon_logger.removeHandler(capture)
            talon_logger.propagate = old_propagate
            talon_logger.setLevel(old_level)
            return False, f"talon.signature.extract raised {exc!r}"
        finally:
            if capture in talon_logger.handlers:
                talon_logger.removeHandler(capture)
            talon_logger.propagate = old_propagate
            talon_logger.setLevel(old_level)

        errors = [r for r in capture.records if r.levelno >= logging.ERROR]
        detail = ""
        if errors:
            rec = errors[0]
            exc_name = ""
            if rec.exc_info and rec.exc_info[1] is not None:
                exc_name = "{0}: {1}".format(
                    type(rec.exc_info[1]).__name__, rec.exc_info[1]
                )
            detail = "; talon logged {0!r}{1}".format(
                rec.getMessage(), f" -> {exc_name}" if exc_name else ""
            )

        if signature and not errors:
            return True, "talon.signature.extract returned a signature on the probe message"
        if signature and errors:
            return (
                False,
                "talon.signature.extract returned a signature but logged an error"
                + detail,
            )
        return (
            False,
            "talon.signature.extract returned signature=None on a message that "
            "plainly has one" + detail,
        )

    def _build_notes(self, init_note: str, ml_note: str) -> str:
        """Compose the human-readable description of what actually ran.

        Substantiates: robustness
        """
        shims = ", ".join(f"{k} [{v}]" for k, v in sorted(TALON_SHIMS.items())) or "none"
        attribution = (
            "discarded lines matching talon's own quotations.SPLITTER_PATTERNS are "
            "labelled ATTRIBUTION (Unquote's pattern tables are never used to score "
            "talon); talon has no pattern for CJK attributions, so those stay QUOTE"
            if self.mark_attribution
            else "ATTRIBUTION is not assigned at all: talon exposes no attribution "
            "concept, so every discarded line stays QUOTE"
        )
        engine = (
            "the ML signature classifier IS available and would be used by "
            "talon.signature.extract, but this baseline still uses bruteforce so the "
            "reported configuration is reproducible across machines"
            if self.ml_signature_available
            else "the ML signature classifier is NOT available, so "
            "talon.signature.bruteforce.extract_signature -- talon's own fallback -- "
            "is used"
        )
        return (
            "talon {version}: talon.quotations.extract_from_plain for quote removal + "
            "talon.signature.bruteforce.extract_signature for signatures. "
            "Import shims required: {shims}. {init}. "
            "ML signature probe: {ml_note}; therefore {engine}. "
            "Zone mapping: kept prose -> BODY (talon has no DISCLAIMER / "
            "MOBILE_FOOTER / AUTOREPLY / FORWARD_HEADER zone, so lines it keeps stay "
            "BODY and lines it drops become QUOTE), signature -> SIGNATURE, "
            "everything discarded -> QUOTE; {attribution}."
        ).format(
            version=self._version,
            shims=shims,
            init=init_note,
            ml_note=ml_note,
            engine=engine,
            attribution=attribution,
        )

    # -- prediction ---------------------------------------------------------

    def predict(self, text: str) -> List[Zone]:
        """Label every line of ``text`` the way talon would treat it.

        Substantiates: multilingual, body-loss-zero
        """
        lines = _FEATURIZER.split_lines(text)
        if not lines:
            return []
        try:
            reply = self._quotations.extract_from_plain(text)
        except Exception as exc:
            self.n_errors += 1
            logger.warning("talon.extract_from_plain failed: %r", exc)
            return [Zone.BODY] * len(lines)

        spans: List[Tuple[Zone, str]] = []
        try:
            body, signature = self._bruteforce(reply)
        except Exception as exc:
            self.n_errors += 1
            logger.warning("talon bruteforce signature failed: %r", exc)
            body, signature = reply, None
        if body:
            spans.append((Zone.BODY, body))
        if signature:
            spans.append((Zone.SIGNATURE, signature))
        if not spans:
            spans.append((Zone.BODY, reply))

        labels = align_labels(lines, spans, default=Zone.QUOTE)
        if self.mark_attribution:
            labels = self._promote_attributions(lines, labels)
        return _fit_length(labels, len(lines))

    def _promote_attributions(
        self, lines: Sequence[str], labels: List[Zone]
    ) -> List[Zone]:
        """Relabel discarded lines that talon's own splitters recognise.

        talon applies ``SPLITTER_PATTERNS`` to whole text, and two of them span
        up to three lines, so the patterns are tried against a rolling
        three-line window and the match's own newline count decides how many
        lines it covers.  Only ``QUOTE`` lines are eligible: a line talon
        *kept* is, by talon's decision, not an attribution it removes.

        Substantiates: multilingual, structure
        """
        if not self._splitters:
            return labels
        out = list(labels)
        i = 0
        n = len(lines)
        while i < n:
            if out[i] != Zone.QUOTE:
                i += 1
                continue
            window = "\n".join(lines[i : i + 3])
            covered = 0
            for pattern in self._splitters:
                try:
                    m = pattern.match(window)
                except Exception:  # pragma: no cover - defensive
                    continue
                if m and m.group():
                    covered = m.group().count("\n") + 1
                    break
            if covered:
                for j in range(i, min(n, i + covered)):
                    if out[j] == Zone.QUOTE:
                        out[j] = Zone.ATTRIBUTION
                i += covered
            else:
                i += 1
        return out


# ---------------------------------------------------------------------------
# email-reply-parser
# ---------------------------------------------------------------------------


class EmailReplyParserBaseline(Baseline):
    """GitHub's email-reply-parser (zapier's Python port).

    The library splits a message into fragments flagged ``quoted``,
    ``signature``, ``headers`` and ``hidden``.  ``reply`` is the concatenation
    of the fragments that are neither hidden nor quoted, i.e. exactly what the
    library would hand to a downstream consumer.

    Mapping: ``quoted -> QUOTE``, then ``signature -> SIGNATURE``, then any
    remaining ``hidden`` fragment (which includes its ``headers`` fragments)
    ``-> QUOTE``, and everything visible ``-> BODY``.  ``quoted`` is checked
    before ``signature`` deliberately: a signature *inside* quoted material
    belongs to the quoted author, and the corpus labels it ``QUOTE``, so
    checking quoted first is the reading that scores the library higher.

    ``EmailMessage.read`` rewrites its own input (it collapses multi-line quote
    headers and injects newlines before long rules) and strips every fragment,
    which is why the fragment texts are re-aligned with :func:`align_labels`
    rather than assumed to line up.

    Substantiates: multilingual, robustness
    """

    name = "email_reply_parser"

    def __init__(self, *, name: str = "email_reply_parser") -> None:
        """Import email-reply-parser; raise :class:`BaselineUnavailable` if absent.

        Substantiates: robustness
        """
        self.name = name
        self.n_errors: int = 0
        try:
            from email_reply_parser import EmailReplyParser  # noqa: WPS433
        except Exception as exc:  # pragma: no cover - depends on environment
            _set_status(name, f"unavailable: import email_reply_parser failed ({exc!r})")
            raise BaselineUnavailable(
                f"email_reply_parser is not usable here: {exc!r}"
            ) from exc
        self._parser = EmailReplyParser
        self._version = _dist_version("email_reply_parser")
        self.notes = (
            "email-reply-parser {v}: EmailReplyParser.read() fragments. Mapping: "
            "quoted -> QUOTE, signature -> SIGNATURE, other hidden (incl. header) "
            "fragments -> QUOTE, visible -> BODY. The library has no DISCLAIMER / "
            "MOBILE_FOOTER / AUTOREPLY / ATTRIBUTION / FORWARD_HEADER zone; its "
            "quote detection is anchored on '>' and the English 'On ... wrote:' "
            "regex, and its signature regex is '(--|__|-\\w)|(^Sent from my ...)'."
        ).format(v=self._version)
        _set_status(name, f"ok: email_reply_parser {self._version}")

    def predict(self, text: str) -> List[Zone]:
        """Label every line of ``text`` the way email-reply-parser would treat it.

        Substantiates: multilingual, body-loss-zero
        """
        lines = _FEATURIZER.split_lines(text)
        if not lines:
            return []
        try:
            message = self._parser.read(text)
            fragments = list(message.fragments)
        except Exception as exc:
            self.n_errors += 1
            logger.warning("email_reply_parser failed: %r", exc)
            return [Zone.BODY] * len(lines)

        spans: List[Tuple[Zone, str]] = []
        for fragment in fragments:
            content = getattr(fragment, "content", "") or ""
            if not content.strip():
                continue
            if getattr(fragment, "quoted", False):
                zone = Zone.QUOTE
            elif getattr(fragment, "signature", False):
                zone = Zone.SIGNATURE
            elif getattr(fragment, "hidden", False):
                zone = Zone.QUOTE
            else:
                zone = Zone.BODY
            spans.append((zone, content))

        labels = align_labels(lines, spans, default=Zone.BODY)
        return _fit_length(labels, len(lines))


# ---------------------------------------------------------------------------
# LLM prompting
# ---------------------------------------------------------------------------

LLM_PROMPT_TEMPLATE: str = """\
You are an email zone segmentation engine. You will be given the plain-text body
of ONE email, split into numbered lines. Assign exactly one zone label to every
line, including blank lines.

Zone definitions (use these exact names):

BODY
    Prose this author wrote in this message, plus their own headings, lists,
    code blocks and pasted material. A closing salutation on its own line
    ("Thanks,", "Best regards,", "Mit freundlichen Gruessen") is BODY, not
    SIGNATURE.
QUOTE
    Any line belonging to an earlier message that is reproduced here, whether
    or not it carries a ">" marker. Everything inside the quoted message
    collapses to QUOTE: its body, its signature, its disclaimer, its mobile
    footer. A bare ">" is a quoted blank line and is still QUOTE.
ATTRIBUTION
    The line, or the header block, that introduces a REPLY quotation:
    "On Tue, 6 Jan 2026 at 10:12, Kim wrote:", "Am 06.01.2026 schrieb Kim:",
    "2026/01/06 10:12 Kim <kim@example.com>:", "-----Original Message-----"
    together with the From:/Sent:/To:/Subject: block underneath it.
SIGNATURE
    This author's sign-off block: the "--" sigdash and everything after it, or
    the name / job title / company / phone / address block that ends the
    message when no sigdash is present.
DISCLAIMER
    Legal or corporate boilerplate: confidentiality notices, "if you are not
    the intended recipient", registration numbers, "please consider the
    environment before printing".
MOBILE_FOOTER
    Client-inserted footers such as "Sent from my iPhone", "Von meinem iPhone
    gesendet", "iPhone kara soushin", "Get Outlook for Android".
AUTOREPLY
    Machine-generated out-of-office or delivery-status text.
FORWARD_HEADER
    The banner and header block that introduces FORWARDED (not replied-to)
    material: "---------- Forwarded message ----------", "Begin forwarded
    message:", and the From:/Date:/Subject:/To: block beneath it.

Rules
-----
1. Output exactly {n_lines} labels, one per input line, in order.
2. A blank line takes the zone of the block immediately above it.
3. Judge by structure, not by language. The message may be in any language;
   the zones are the same in all of them.
4. Once a SIGNATURE, DISCLAIMER or MOBILE_FOOTER block has started, no later
   line in the message is BODY.
5. If you are unsure about a line, label it BODY. A wrongly-kept line costs
   tokens; a wrongly-removed line loses the user's text.

Output format
-------------
Return ONLY a JSON object, no prose and no code fence:

{{"labels": ["BODY", "BODY", "QUOTE"]}}

with exactly {n_lines} strings in "labels".

MESSAGE ({n_lines} lines):
{numbered_lines}
"""

_ZONE_SYNONYMS: Dict[str, Zone] = {
    "TEXT": Zone.BODY,
    "CONTENT": Zone.BODY,
    "REPLY": Zone.BODY,
    "VISIBLE": Zone.BODY,
    "QUOTED": Zone.QUOTE,
    "QUOTATION": Zone.QUOTE,
    "QUOTE_LINE": Zone.QUOTE,
    "ATTR": Zone.ATTRIBUTION,
    "ATTRIBUTION_LINE": Zone.ATTRIBUTION,
    "QUOTE_HEADER": Zone.ATTRIBUTION,
    "SIG": Zone.SIGNATURE,
    "SIGNATURE_BLOCK": Zone.SIGNATURE,
    "LEGAL": Zone.DISCLAIMER,
    "BOILERPLATE": Zone.DISCLAIMER,
    "MOBILE": Zone.MOBILE_FOOTER,
    "FOOTER": Zone.MOBILE_FOOTER,
    "AUTO_REPLY": Zone.AUTOREPLY,
    "AUTORESPONDER": Zone.AUTOREPLY,
    "OOO": Zone.AUTOREPLY,
    "OUT_OF_OFFICE": Zone.AUTOREPLY,
    "FORWARD": Zone.FORWARD_HEADER,
    "FORWARDED": Zone.FORWARD_HEADER,
    "FORWARD_BANNER": Zone.FORWARD_HEADER,
    "HEADER": Zone.FORWARD_HEADER,
}


def format_llm_prompt(lines: Sequence[str]) -> str:
    """Render :data:`LLM_PROMPT_TEMPLATE` for one message.

    Lines are numbered from 1 and blank lines are shown as an explicit
    ``<blank>`` marker, because a model cannot count invisible lines reliably
    and a miscount desynchronises every label after it.

    Substantiates: multilingual
    """
    numbered = "\n".join(
        "{0:>4}: {1}".format(i + 1, line if line.strip() else "<blank>")
        for i, line in enumerate(lines)
    )
    return LLM_PROMPT_TEMPLATE.format(n_lines=len(lines), numbered_lines=numbered)


def _zone_from_token(token: object) -> Zone:
    """Map one model-emitted token to a :class:`~unquote.labels.Zone`.

    Unknown tokens become ``BODY``: the keep-by-default zone, so a parse failure
    can never be scored as extra token savings for the LLM.

    Substantiates: body-loss-zero
    """
    if isinstance(token, bool):
        return Zone.BODY
    if isinstance(token, int):
        return Zone(token) if 0 <= int(token) < NUM_ZONES else Zone.BODY
    if not isinstance(token, str):
        return Zone.BODY
    key = token.strip().upper().replace("-", "_").replace(" ", "_")
    key = key.strip("_.,:;\"'")
    if key in ZONE_NAMES:
        return Zone[key]
    if key in _ZONE_SYNONYMS:
        return _ZONE_SYNONYMS[key]
    if key.isdigit():
        value = int(key)
        return Zone(value) if 0 <= value < NUM_ZONES else Zone.BODY
    for name in ZONE_NAMES:
        if name in key:
            return Zone[name]
    return Zone.BODY


def _iter_json_blobs(text: str) -> Iterable[object]:
    """Yield every top-level JSON object/array embedded in ``text``.

    Models wrap JSON in prose, in ``` fences, or emit several objects.  A
    brace-balanced scan that respects string literals finds them all without
    depending on the wrapper.

    Substantiates: robustness
    """
    openers = {"{": "}", "[": "]"}
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch not in openers:
            i += 1
            continue
        closer = openers[ch]
        depth = 0
        in_string = False
        escape = False
        j = i
        while j < n:
            c = text[j]
            if in_string:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == '"':
                    in_string = False
            elif c == '"':
                in_string = True
            elif c == ch:
                depth += 1
            elif c == closer:
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j < n and depth == 0:
            try:
                yield json.loads(text[i : j + 1])
            except (ValueError, TypeError):
                pass
            i = j + 1
        else:
            i += 1


def _labels_from_object(obj: object, n_lines: int) -> Optional[List[Zone]]:
    """Extract a label list from one decoded JSON value, or ``None``.

    Handles the four shapes models actually produce: ``{"labels": [...]}``,
    a bare list of strings, a list of ``{"line": 1, "zone": "BODY"}`` records,
    and a ``{"1": "BODY", ...}`` mapping.

    Substantiates: robustness
    """
    if isinstance(obj, dict):
        for key in ("labels", "zones", "lines", "result", "output", "predictions"):
            if key in obj:
                inner = _labels_from_object(obj[key], n_lines)
                if inner:
                    return inner
        numbered: Dict[int, Zone] = {}
        for key, value in obj.items():
            skey = str(key).strip().lstrip("#").strip()
            if skey.isdigit():
                numbered[int(skey)] = _zone_from_token(value)
        if numbered:
            base = 0 if 0 in numbered else 1
            return [numbered.get(i + base, Zone.BODY) for i in range(n_lines)]
        return None
    if isinstance(obj, list):
        if not obj:
            return None
        if all(isinstance(x, dict) for x in obj):
            numbered = {}
            order: List[Zone] = []
            for item in obj:
                zone = Zone.BODY
                for zkey in ("zone", "label", "class", "tag", "z"):
                    if zkey in item:
                        zone = _zone_from_token(item[zkey])
                        break
                order.append(zone)
                for nkey in ("line", "index", "i", "n", "line_number", "lineno"):
                    if nkey in item:
                        try:
                            numbered[int(item[nkey])] = zone
                        except (TypeError, ValueError):
                            pass
                        break
            if numbered:
                base = 0 if 0 in numbered else 1
                return [numbered.get(i + base, Zone.BODY) for i in range(n_lines)]
            return order
        return [_zone_from_token(x) for x in obj]
    return None


def parse_llm_response(text: str, n_lines: int) -> List[Zone]:
    """Parse a model response into exactly ``n_lines`` zones.

    Deliberately forgiving: JSON in a fence, JSON with commentary around it,
    a bare list, a ``{"1": "BODY"}`` map, or plain ``12: SIGNATURE`` text all
    parse.  Everything that still cannot be read becomes ``BODY``, and the
    result is padded or truncated to ``n_lines``.  Falling back to ``BODY``
    rather than to a removable zone means a badly-formatted response costs the
    LLM baseline token reduction, never the user's body text -- the failure
    mode a real deployment would want.

    Substantiates: body-loss-zero, robustness
    """
    if n_lines <= 0:
        return []
    if not text:
        return [Zone.BODY] * n_lines

    best: Optional[List[Zone]] = None
    for blob in _iter_json_blobs(text):
        candidate = _labels_from_object(blob, n_lines)
        if not candidate:
            continue
        if best is None or abs(len(candidate) - n_lines) < abs(len(best) - n_lines):
            best = candidate
        if len(candidate) == n_lines:
            break
    if best is not None:
        return _fit_length(best, n_lines)

    # Plain-text fallback: "<line number><sep><ZONE>" one per line.
    numbered: Dict[int, Zone] = {}
    ordered: List[Zone] = []
    for raw in text.replace("\r\n", "\n").split("\n"):
        stripped = raw.strip().strip("-*• \t")
        if not stripped:
            continue
        head, sep, tail = stripped.partition(":")
        if sep and head.strip().isdigit():
            numbered[int(head.strip())] = _zone_from_token(tail)
            continue
        upper = stripped.upper().replace("-", "_").replace(" ", "_").strip("_.,;\"'")
        if upper in ZONE_NAMES or upper in _ZONE_SYNONYMS:
            ordered.append(_zone_from_token(stripped))
    if numbered:
        base = 0 if 0 in numbered else 1
        return [numbered.get(i + base, Zone.BODY) for i in range(n_lines)]
    if ordered:
        return _fit_length(ordered, n_lines)
    return [Zone.BODY] * n_lines


@dataclass
class LLMCacheEntry:
    """One recorded prompt/response pair from an LLM baseline run.

    Persisted as a JSONL line so a benchmark can be replayed offline, byte for
    byte, by anyone who has the cache file -- no API key, no network, no
    nondeterminism.

    Substantiates: robustness
    """

    key: str
    model: str
    prompt_version: int
    n_lines: int
    response: str

    def to_json(self) -> str:
        """Serialise to one JSONL record.

        Substantiates: robustness
        """
        return json.dumps(
            {
                "key": self.key,
                "model": self.model,
                "prompt_version": self.prompt_version,
                "n_lines": self.n_lines,
                "response": self.response,
            },
            ensure_ascii=False,
        )


class LLMPromptBaseline(Baseline):
    """A frontier model prompted to do the same job, replayed from a cache.

    The point of this baseline is cost and honesty, not novelty: it is the
    obvious thing a team would try instead of a 35M-parameter tagger, and it
    belongs in the table.  But a benchmark that silently needs an API key is not
    reproducible, and one that invents plausible numbers when the key is missing
    is worse than useless.  So:

    * a message whose prompt hash is in the JSONL cache is answered from the
      cache -- offline, deterministic, free;
    * otherwise ``call_fn(prompt, model)`` is invoked and the response appended
      to the cache, so the run becomes replayable;
    * with neither, :meth:`predict` raises :class:`LLMBaselineUnavailable` and
      the benchmark records "not run".

    The cache key covers the model id, :data:`LLM_PROMPT_VERSION` and the exact
    message text, so editing the prompt invalidates old answers instead of
    quietly reusing them.

    Substantiates: multilingual, robustness
    """

    name = "llm_prompt"

    def __init__(
        self,
        cache_path: Optional[str] = None,
        call_fn: Optional[Callable[[str, str], str]] = None,
        model: str = "claude-sonnet-5",
        *,
        name: str = "llm_prompt",
    ) -> None:
        """Load the response cache, if any, and record availability.

        Substantiates: robustness
        """
        self.name = name
        self.model = model
        self.call_fn = call_fn
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: Dict[str, str] = {}
        self.n_cache_hits: int = 0
        self.n_calls: int = 0
        self.n_parse_fallbacks: int = 0
        if self.cache_path is not None and self.cache_path.exists():
            self._cache = self._load_cache(self.cache_path)
        self.notes = (
            "LLM prompt baseline, model={model}, prompt v{ver}. "
            "{n} cached responses loaded from {path}; live calls are {live}."
        ).format(
            model=model,
            ver=LLM_PROMPT_VERSION,
            n=len(self._cache),
            path=self.cache_path if self.cache_path else "<no cache configured>",
            live="enabled via call_fn" if call_fn else "disabled (offline)",
        )
        if self._cache or call_fn:
            _set_status(
                name,
                "ok: model={0}, {1} cached responses, live calls {2}".format(
                    model, len(self._cache), "on" if call_fn else "off"
                ),
            )
        else:
            _set_status(
                name,
                "unavailable: no cached responses at {0} and no call_fn; "
                "the benchmark records 'not run' rather than fabricating scores".format(
                    self.cache_path if self.cache_path else "<no cache configured>"
                ),
            )

    @staticmethod
    def _load_cache(path: Path) -> Dict[str, str]:
        """Read a JSONL response cache, skipping unreadable records.

        Substantiates: robustness
        """
        cache: Dict[str, str] = {}
        try:
            with path.open("r", encoding="utf-8") as handle:
                for lineno, raw in enumerate(handle, 1):
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        record = json.loads(raw)
                        cache[str(record["key"])] = str(record["response"])
                    except (ValueError, KeyError, TypeError):
                        logger.warning("skipping malformed LLM cache line %d", lineno)
        except OSError as exc:  # pragma: no cover - filesystem dependent
            logger.warning("cannot read LLM cache %s: %r", path, exc)
        return cache

    def cache_key(self, text: str) -> str:
        """Stable cache key for one message under the current model and prompt.

        Substantiates: robustness
        """
        digest = hashlib.sha256()
        digest.update(self.model.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(LLM_PROMPT_VERSION).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(text.encode("utf-8", "surrogatepass"))
        return digest.hexdigest()

    def _append_cache(self, entry: LLMCacheEntry) -> None:
        """Append one response to the JSONL cache, creating it if needed.

        Substantiates: robustness
        """
        if self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as handle:
                handle.write(entry.to_json() + "\n")
        except OSError as exc:  # pragma: no cover - filesystem dependent
            logger.warning("cannot append to LLM cache %s: %r", self.cache_path, exc)

    def predict(self, text: str) -> List[Zone]:
        """Label every line of ``text``, from cache or via ``call_fn``.

        Substantiates: multilingual, body-loss-zero
        """
        lines = _FEATURIZER.split_lines(text)
        if not lines:
            return []
        key = self.cache_key(text)
        response = self._cache.get(key)
        if response is not None:
            self.n_cache_hits += 1
        else:
            if self.call_fn is None:
                raise LLMBaselineUnavailable(
                    "no cached response for this message (key {0}) and no call_fn; "
                    "record a run with call_fn set, or point cache_path at an "
                    "existing JSONL cache".format(key[:12])
                )
            prompt = format_llm_prompt(lines)
            response = str(self.call_fn(prompt, self.model))
            self.n_calls += 1
            self._cache[key] = response
            self._append_cache(
                LLMCacheEntry(
                    key=key,
                    model=self.model,
                    prompt_version=LLM_PROMPT_VERSION,
                    n_lines=len(lines),
                    response=response,
                )
            )
        labels = parse_llm_response(response, len(lines))
        if all(z == Zone.BODY for z in labels) and "BODY" not in response.upper():
            self.n_parse_fallbacks += 1
        return _fit_length(labels, len(lines))


# ---------------------------------------------------------------------------
# Unquote itself
# ---------------------------------------------------------------------------


class UnquoteBaseline(Baseline):
    """Unquote's own tagger, wrapped in the same one-label-per-line interface.

    :mod:`unquote.model` is imported lazily inside ``__init__`` so that
    importing this module never pulls in torch, and so that the talon and
    email-reply-parser baselines remain usable before any weights exist.  When
    the model module is absent or unimportable this raises
    :class:`BaselineUnavailable` and :func:`available_baselines` simply omits
    the entry, with the reason in :data:`BASELINE_STATUS`.

    ``backend`` is passed straight through to
    :meth:`unquote.model.ZoneTagger.from_pretrained`; with no ``model_path`` the
    weight-free ``ZoneTagger.heuristic()`` is used and the default ``name`` is
    ``"unquote_heuristic"`` so a results table can never present heuristic
    numbers as the neural model's.

    Substantiates: multilingual, body-loss-zero
    """

    name = "unquote"

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        backend: str = "auto",
        gate: Optional[object] = None,
        name: Optional[str] = None,
        tagger: Optional[object] = None,
    ) -> None:
        """Build (or adopt) a :class:`~unquote.model.ZoneTagger`.

        Substantiates: robustness
        """
        self.name = name or ("unquote" if model_path else "unquote_heuristic")
        self.gate = gate
        self.model_path = model_path
        self.n_errors: int = 0
        if tagger is not None:
            self.tagger = tagger
            self.notes = "Unquote tagger supplied by the caller."
            _set_status(self.name, "ok: caller-supplied tagger")
            return
        try:
            from .model import ZoneTagger  # noqa: WPS433 - lazy on purpose
        except Exception as exc:
            _set_status(
                self.name,
                f"unavailable: unquote.model could not be imported ({exc!r})",
            )
            raise BaselineUnavailable(
                f"unquote.model is not importable: {exc!r}"
            ) from exc
        try:
            if model_path:
                self.tagger = ZoneTagger.from_pretrained(model_path, backend=backend)
                self.notes = (
                    f"Unquote ZoneTagger from {model_path!r}, backend={backend!r}."
                )
            else:
                self.tagger = ZoneTagger.heuristic()
                self.notes = (
                    "Unquote ZoneTagger.heuristic(): the weight-free feature-driven "
                    "fallback, NOT the trained neural tagger."
                )
        except Exception as exc:
            _set_status(self.name, f"unavailable: ZoneTagger construction failed ({exc!r})")
            raise BaselineUnavailable(
                f"could not construct ZoneTagger: {exc!r}"
            ) from exc
        _set_status(self.name, f"ok: {self.notes}")

    def predict(self, text: str) -> List[Zone]:
        """Label every line of ``text`` with the Unquote tagger.

        Substantiates: multilingual, body-loss-zero, structure
        """
        lines = _FEATURIZER.split_lines(text)
        if not lines:
            return []
        try:
            prediction = self.tagger.predict(text, gate=self.gate)
            labels = list(prediction.labels)
        except Exception as exc:
            self.n_errors += 1
            logger.warning("unquote tagger failed: %r", exc)
            return [Zone.BODY] * len(lines)
        return _fit_length(labels, len(lines))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def _dist_version(package: str) -> str:
    """Best-effort installed version string for ``package``.

    Substantiates: robustness
    """
    try:
        from importlib import metadata

        return metadata.version(package)
    except Exception:
        module = sys.modules.get(package)
        return str(getattr(module, "__version__", "unknown"))


def available_baselines(
    *,
    llm_cache_path: Optional[str] = None,
    llm_call_fn: Optional[Callable[[str, str], str]] = None,
    unquote_model_path: Optional[str] = None,
    unquote_backend: str = "auto",
) -> Dict[str, "Baseline"]:
    """Construct every baseline that actually works here, keyed by name.

    A baseline that cannot be built is *omitted*, never replaced by a stub, and
    :data:`BASELINE_STATUS` is left holding the reason -- so a results table with
    a missing row can always be traced to an environment fact rather than to a
    convenient silence.  The LLM baseline is included only when it has a
    non-empty cache or a live ``call_fn``; with neither it would raise on the
    first message.

    Substantiates: robustness
    """
    BASELINE_STATUS.clear()
    out: Dict[str, "Baseline"] = {}

    for factory in (TalonBaseline, EmailReplyParserBaseline):
        try:
            instance = factory()  # type: ignore[call-arg]
        except BaselineUnavailable as exc:
            logger.info("%s unavailable: %s", factory.__name__, exc)
            continue
        except Exception as exc:  # pragma: no cover - defensive
            _set_status(getattr(factory, "name", factory.__name__), f"unavailable: {exc!r}")
            logger.warning("%s raised %r", factory.__name__, exc)
            continue
        out[instance.name] = instance

    cache = Path(llm_cache_path) if llm_cache_path else DEFAULT_LLM_CACHE
    llm = LLMPromptBaseline(
        cache_path=str(cache) if (llm_call_fn or cache.exists()) else None,
        call_fn=llm_call_fn,
    )
    if llm._cache or llm.call_fn:
        out[llm.name] = llm

    try:
        unquote = UnquoteBaseline(
            model_path=unquote_model_path, backend=unquote_backend
        )
    except BaselineUnavailable as exc:
        logger.info("UnquoteBaseline unavailable: %s", exc)
    else:
        out[unquote.name] = unquote

    return out


__all__ = [
    "Baseline",
    "BaselineUnavailable",
    "LLMBaselineUnavailable",
    "BASELINE_STATUS",
    "TALON_SHIMS",
    "TALON_PROBE_MESSAGE",
    "LLM_PROMPT_TEMPLATE",
    "LLM_PROMPT_VERSION",
    "LLMCacheEntry",
    "DEFAULT_LLM_CACHE",
    "TalonBaseline",
    "EmailReplyParserBaseline",
    "LLMPromptBaseline",
    "UnquoteBaseline",
    "align_labels",
    "format_llm_prompt",
    "parse_llm_response",
    "install_talon_shims",
    "available_baselines",
]
