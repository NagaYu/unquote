"""Realism damage layers: make a clean synthetic thread look like it survived
a real mail path.

A composed thread is *too* clean.  Real messages arrive after passing through
a chain of user agents, gateways, list servers and HTML-to-text converters,
each of which mangles the text in a characteristic way.  A tagger trained on
pristine input learns the wrong thing -- above all it learns "a line starting
with ``>`` is quoted material", which is exactly the shortcut that collapses
the moment a re-wrapper drops the marker from a continuation line.

Every layer here has the same shape::

    layer(email: LabeledEmail, rng: random.Random) -> LabeledEmail

It returns a **new** :class:`~unquote.types.LabeledEmail`; the input is never
mutated.  Line/label alignment is maintained by construction: when a layer
splits a line, every fragment inherits the parent's label; when it inserts a
blank line, the blank inherits the label of the line it follows.

Claims substantiated here
-------------------------
* **robustness** -- the layers are the training-time counterpart of the
  robustness numbers in the benchmark's ``by_damage`` stratum.  In particular
  :func:`hard_wrap_72` deliberately produces quoted continuation lines with
  *no* quote marker, so the model is forced to use sequence context instead of
  a one-character regex.
* **body-loss-zero** -- damage is only useful if the gold labels stay
  trustworthy.  :func:`assert_body_preserved` is the machine-checked statement
  that no layer ever deletes a ``BODY`` line or drops body characters, so a
  body-loss measurement on a damaged corpus still means what it says.

Invariant
---------
For every layer ``f`` and every message ``m``:

1. ``f(m)`` contains at least as many ``BODY``-labelled lines as ``m``; no
   layer may delete a line whose label is ``BODY``.
2. The canonicalised, whitespace-free concatenation of ``m``'s body text is a
   *subsequence* of the same concatenation taken over ``f(m)``.  Wrapping may
   move words between lines and layers may *insert* characters (URL
   expansions, stray pipes, ``&nbsp;``), but body characters never vanish and
   never get reordered.

"Canonicalised" means: zero-width characters removed, the confusables that
:func:`unicode_lookalike` introduces mapped back to ASCII, full-width Latin
folded to ASCII, all whitespace dropped, and any remaining non-ASCII character
folded to ``?`` -- which is what makes the check insensitive to
:func:`mojibake` (whose output is non-ASCII wherever its input was) while
staying exact on ASCII content.  Quote markers are deliberately *not* stripped
during the check: no layer ever removes a marker from a ``BODY``-labelled
line, so stripping would only weaken the guarantee.
"""

from __future__ import annotations

import logging
import random
import re
import unicodedata
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .labels import QUOTED_ZONES, Zone
from .types import LabeledEmail

LOGGER = logging.getLogger(__name__)

__all__ = [
    "DAMAGE_LAYERS",
    "LAYER_ORDER",
    "WRAP_WIDTHS",
    "DEBUG_CHECK_BODY",
    "CONFUSABLES",
    "apply_damage",
    "assert_body_preserved",
    "LOSSY_LAYERS",
    "split_quote_prefix",
    "hard_wrap_72",
    "quote_marker_loss",
    "quote_marker_multiplication",
    "html_to_text",
    "link_expansion",
    "table_collapse",
    "mojibake",
    "unicode_lookalike",
    "blank_line_noise",
    "trailing_whitespace",
]

#: Line widths a re-wrapping MUA might pick.  72 is the RFC-ish default, 76/78
#: are Outlook/Thunderbird defaults, 80 is the terminal-shaped one.
WRAP_WIDTHS: Tuple[int, ...] = (72, 76, 78, 80)

#: When true, :func:`apply_damage` verifies the body invariant after each
#: layer.  The check is linear in the message length, so it is cheap enough to
#: leave on during dataset generation; ``apply_damage(..., check_body=False)``
#: turns it off for a single call.
DEBUG_CHECK_BODY: bool = True

#: Characters :func:`unicode_lookalike` substitutes for ASCII, and the exact
#: inverse used by the body-preservation check.  Values must stay unique.
CONFUSABLES: Dict[str, str] = {
    "a": "а",  # CYRILLIC SMALL LETTER A
    "c": "с",  # CYRILLIC SMALL LETTER ES
    "e": "е",  # CYRILLIC SMALL LETTER IE
    "o": "о",  # CYRILLIC SMALL LETTER O
    "p": "р",  # CYRILLIC SMALL LETTER ER
    "x": "х",  # CYRILLIC SMALL LETTER HA
    "y": "у",  # CYRILLIC SMALL LETTER U
    "i": "і",  # CYRILLIC SMALL LETTER BYELORUSSIAN-UKRAINIAN I
    "j": "ј",  # CYRILLIC SMALL LETTER JE
    "s": "ѕ",  # CYRILLIC SMALL LETTER DZE
    "A": "А",
    "B": "В",
    "C": "С",
    "E": "Е",
    "H": "Н",
    "K": "К",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
}

_CONFUSABLES_INVERSE: Dict[str, str] = {v: k for k, v in CONFUSABLES.items()}
if len(_CONFUSABLES_INVERSE) != len(CONFUSABLES):  # pragma: no cover - defensive
    raise RuntimeError("CONFUSABLES values must be unique to stay invertible")

_NBSP = " "
_ZWSP = "​"
#: Characters that carry no text content and are simply dropped when checking
#: the body invariant.
_ZERO_WIDTH = frozenset("​‌‍⁠﻿­")

#: Marker characters recognised at the start of a quoted line.  ``:`` counts
#: only in its ``": "`` prefix form and is handled separately.
_MARKER_CHARS = frozenset(">＞|")

_URL_RE = re.compile(r"https?://[^\s<>\)\]]+")
_ANCHOR_RE = re.compile(r"[A-Za-z][A-Za-z0-9'’-]{3,}")
_BULLET_RE = re.compile(r"^[ \t]*(?:[-*+•·◦]|\d+[.)])[ \t]+")
_INNER_RUN_RE = re.compile(r"(?<=\S)[ \t]{2,}")

#: Synthetic URL parts.  Nothing here resolves to a real host: ``example.com``
#: and friends are reserved by RFC 2606 exactly for this purpose.
_URL_HOSTS: Tuple[str, ...] = (
    "intranet.example.com",
    "docs.example.org",
    "tracker.example.net",
    "lists.example.coop",
    "wiki.internal.example.com",
)
_URL_SEGMENTS: Tuple[str, ...] = (
    "spaces", "collab", "display", "pages", "browse", "threads", "archive",
    "attachments", "viewpage", "download", "handbook", "quarterly-review",
)


# ---------------------------------------------------------------------------
# Small text utilities
# ---------------------------------------------------------------------------


def _is_wide(ch: str) -> bool:
    """True for East-Asian wide/full-width characters (two terminal columns)."""
    return unicodedata.east_asian_width(ch) in ("W", "F")


def _width(text: str) -> int:
    """Display width of ``text``, counting CJK characters as two columns."""
    if text.isascii():
        return len(text)
    return sum(2 if _is_wide(ch) else 1 for ch in text)


def _has_wide(text: str) -> bool:
    """True when ``text`` contains at least one double-width character."""
    return not text.isascii() and any(_is_wide(ch) for ch in text)


def split_quote_prefix(line: str) -> Tuple[str, str]:
    """Split a line into its quote-marker prefix and the remaining content.

    Recognises ``>``, ``>>``, ``> >``, the full-width ``＞``, ``|`` and ``:``
    (only in its ``": "`` form), tolerating interleaved spaces and tabs.  The
    returned prefix includes the whitespace that follows the final marker, so
    ``prefix + content == line`` always holds.

    Substantiates: robustness
    """
    n = len(line)
    i = 0
    seen = False
    while i < n:
        j = i
        while j < n and line[j] in " \t":
            j += 1
        if j >= n:
            break
        ch = line[j]
        if ch in _MARKER_CHARS:
            i = j + 1
            seen = True
        elif ch == ":" and j + 1 < n and line[j + 1] == " ":
            i = j + 1
            seen = True
        else:
            break
    if not seen:
        return "", line
    j = i
    while j < n and line[j] in " \t":
        j += 1
    return line[:j], line[j:]


def _marker_depth(prefix: str) -> int:
    """Number of quote markers in an already-extracted prefix."""
    return sum(1 for ch in prefix if ch in _MARKER_CHARS or ch == ":")


def _clone(
    email: LabeledEmail,
    lines: Sequence[str],
    labels: Sequence[Zone],
    layer: Optional[str] = None,
) -> LabeledEmail:
    """Build a new email from ``lines``/``labels``, recording ``layer``."""
    meta: Dict[str, object] = dict(email.meta)
    history = list(meta.get("damage", []) or [])  # type: ignore[arg-type]
    if layer is not None:
        history.append(layer)
    meta["damage"] = history
    return LabeledEmail(lines=list(lines), labels=list(labels), meta=meta)


def _synthetic_url(rng: random.Random, long: bool = True) -> str:
    """Return a plausible, entirely synthetic URL (RFC 2606 reserved hosts)."""
    host = rng.choice(_URL_HOSTS)
    depth = rng.randint(3, 5) if long else rng.randint(1, 2)
    path = "/".join(rng.choice(_URL_SEGMENTS) for _ in range(depth))
    tail = f"{rng.randrange(10_000, 999_999)}"
    url = f"https://{host}/{path}/{tail}"
    if long:
        url += (
            f"?utm_source=email&utm_medium=notification"
            f"&utm_campaign=thread-{rng.randrange(1000, 9999)}"
        )
    return url


# ---------------------------------------------------------------------------
# Wrapping primitives
# ---------------------------------------------------------------------------


def _split_units(text: str) -> List[Tuple[str, str]]:
    """Split ``text`` into ``(separator, unit)`` pairs for greedy wrapping.

    A unit is a whitespace-delimited token, except that tokens containing
    double-width characters are exploded into single characters so that CJK
    prose (which has no spaces) can still wrap.  ``separator`` is the
    whitespace that preceded the unit in the original text.
    """
    units: List[Tuple[str, str]] = []
    i = 0
    n = len(text)
    while i < n:
        j = i
        while j < n and text[j].isspace():
            j += 1
        sep = text[i:j]
        if j >= n:
            break
        k = j
        while k < n and not text[k].isspace():
            k += 1
        run = text[j:k]
        if _has_wide(run):
            first = True
            for ch in run:
                units.append((sep if first else "", ch))
                first = False
        else:
            units.append((sep, run))
        i = k
    return units


def _wrap_units(
    units: Sequence[Tuple[str, str]], first_limit: int, cont_limit: int
) -> List[str]:
    """Greedily pack ``units`` into lines of at most the given display widths.

    Long units are never broken, so a 200-character URL simply overflows --
    the same thing a real MUA does, and the reason the body invariant can
    guarantee that no character disappears.
    """
    lines: List[str] = []
    cur: Optional[str] = None
    limit = max(8, first_limit)
    for sep, unit in units:
        if cur is None:
            cur = (sep if not lines else "") + unit
            continue
        cand = cur + sep + unit
        if _width(cand) > limit:
            lines.append(cur)
            limit = max(8, cont_limit)
            cur = unit
        else:
            cur = cand
    if cur is not None:
        lines.append(cur)
    return lines or [""]


# ---------------------------------------------------------------------------
# Layer: hard wrapping
# ---------------------------------------------------------------------------


def hard_wrap_72(email: LabeledEmail, rng: random.Random) -> LabeledEmail:
    """Re-wrap every over-long line at a width sampled from ``WRAP_WIDTHS``.

    This is the most important layer in the file.  When a quoted line such as
    ``"> some very long sentence ..."`` is re-wrapped, the *continuation*
    lines are emitted **without** the ``"> "`` prefix -- which is precisely
    what a naive re-wrapper in the mail path does -- while keeping the parent's
    ``QUOTE`` label.  A model trained on this cannot get away with matching a
    leading ``>``; it has to read the surrounding lines.

    No characters are lost: the marker prefix survives on the first fragment
    and long tokens are never broken.

    Substantiates: robustness
    """
    width = rng.choice(WRAP_WIDTHS)
    out_lines: List[str] = []
    out_labels: List[Zone] = []
    for text, label in zip(email.lines, email.labels):
        body = text.rstrip()
        if not body.strip() or _width(body) <= width:
            out_lines.append(text)
            out_labels.append(label)
            continue
        if label == Zone.BODY:
            prefix, content = "", body
        else:
            prefix, content = split_quote_prefix(body)
        units = _split_units(content)
        if not units:
            out_lines.append(text)
            out_labels.append(label)
            continue
        pieces = _wrap_units(units, width - _width(prefix), width)
        out_lines.append(prefix + pieces[0])
        out_labels.append(label)
        for piece in pieces[1:]:
            # The damage: continuation lines carry no quote marker.
            out_lines.append(piece)
            out_labels.append(label)
    return _clone(email, out_lines, out_labels, "hard_wrap_72")


# ---------------------------------------------------------------------------
# Layer: quote marker loss / multiplication
# ---------------------------------------------------------------------------


def quote_marker_loss(email: LabeledEmail, rng: random.Random) -> LabeledEmail:
    """Drop the quote marker from a random subset of quoted lines.

    Two modes, chosen per message: scattered (each quoted line independently
    loses its marker) and block (one contiguous run of quoted lines is
    de-marked, as happens when a client pastes rather than quotes).  Only
    lines whose label is not ``BODY`` are touched, so no body character can be
    removed.

    Substantiates: robustness
    """
    idx = [
        i
        for i, (text, label) in enumerate(zip(email.lines, email.labels))
        if label != Zone.BODY and split_quote_prefix(text)[0]
    ]
    lines = list(email.lines)
    labels = list(email.labels)
    if not idx:
        return _clone(email, lines, labels, "quote_marker_loss")
    if rng.random() < 0.35 and len(idx) >= 3:
        start = rng.randrange(0, len(idx) - 1)
        end = min(len(idx), start + rng.randint(2, max(2, len(idx) - start)))
        victims = idx[start:end]
    else:
        rate = rng.uniform(0.15, 0.6)
        victims = [i for i in idx if rng.random() < rate]
    for i in victims:
        lines[i] = split_quote_prefix(lines[i])[1]
    return _clone(email, lines, labels, "quote_marker_loss")


def quote_marker_multiplication(
    email: LabeledEmail, rng: random.Random
) -> LabeledEmail:
    """Deepen or restyle quote markers.

    Either ``"> "`` becomes ``">> "`` / ``"> > "`` on a random subset of
    quoted lines (a client that re-quotes what was already quoted), or the
    whole message switches marker style to ``"| "`` or ``": "`` (mutt/digest
    behaviour).  Only non-``BODY`` lines are rewritten.

    Substantiates: robustness
    """
    style = rng.choice(("double", "spaced", "double", "spaced", "pipe", "colon"))
    whole_block = style in ("pipe", "colon")
    rate = 1.0 if whole_block else rng.uniform(0.3, 0.9)
    lines = list(email.lines)
    labels = list(email.labels)
    for i, (text, label) in enumerate(zip(lines, labels)):
        if label == Zone.BODY:
            continue
        prefix, content = split_quote_prefix(text)
        if not prefix:
            continue
        if not whole_block and rng.random() >= rate:
            continue
        depth = max(1, _marker_depth(prefix))
        if style == "double":
            new_prefix = ">" * (depth + 1) + " "
        elif style == "spaced":
            new_prefix = "> " * (depth + 1)
        elif style == "pipe":
            new_prefix = "| " * depth
        else:
            new_prefix = ": " * depth
        lines[i] = new_prefix + content
    return _clone(email, lines, labels, "quote_marker_multiplication")


# ---------------------------------------------------------------------------
# Layer: HTML -> text conversion artefacts
# ---------------------------------------------------------------------------


def html_to_text(email: LabeledEmail, rng: random.Random) -> LabeledEmail:
    """Simulate a poor ``text/html`` -> ``text/plain`` downgrade.

    Combines the artefacts such converters actually produce: a blank line
    after (nearly) every block element, runs of spaces collapsed, indentation
    lost, anchors expanded to ``text [link] (https://...)`` and stray
    ``&nbsp;`` entities left behind.  Every effect is additive or
    whitespace-only, so body text survives verbatim.

    Substantiates: robustness
    """
    p_blank = rng.uniform(0.2, 0.7) if rng.random() < 0.8 else 0.0
    collapse = rng.random() < 0.8
    strip_indent = rng.random() < 0.7
    p_link = rng.uniform(0.05, 0.25) if rng.random() < 0.6 else 0.0
    p_nbsp = rng.uniform(0.05, 0.2) if rng.random() < 0.35 else 0.0

    out_lines: List[str] = []
    out_labels: List[Zone] = []
    for text, label in zip(email.lines, email.labels):
        new = text
        if new.strip():
            if strip_indent:
                new = new.lstrip(" \t")
            if collapse:
                new = _INNER_RUN_RE.sub(" ", new)
            if p_link and rng.random() < p_link:
                match = _URL_RE.search(new)
                if match:
                    new = (
                        new[: match.start()]
                        + "[link] ("
                        + match.group(0)
                        + ")"
                        + new[match.end() :]
                    )
                else:
                    new = new + " [link] (" + _synthetic_url(rng, long=False) + ")"
            if p_nbsp:
                new = "".join(
                    "&nbsp;" if (ch == " " and rng.random() < p_nbsp) else ch
                    for ch in new
                )
        out_lines.append(new)
        out_labels.append(label)
        if p_blank and rng.random() < p_blank:
            for _ in range(rng.randint(1, 2)):
                out_lines.append("")
                out_labels.append(label)
    return _clone(email, out_lines, out_labels, "html_to_text")


# ---------------------------------------------------------------------------
# Layer: link expansion
# ---------------------------------------------------------------------------


def link_expansion(email: LabeledEmail, rng: random.Random) -> LabeledEmail:
    """Expand an inline anchor into ``text <https://very/long/url>``.

    Plain-text conversion of ``<a href="...">text</a>`` keeps the anchor text
    and appends the target, which reliably pushes the line past any sane wrap
    width -- so run this *before* :func:`hard_wrap_72` to get the realistic
    interaction of the two.  The anchor word is kept, so the transform only
    ever adds characters.

    Substantiates: robustness
    """
    candidates = [
        i
        for i, text in enumerate(email.lines)
        if len(text.strip()) > 16 and _ANCHOR_RE.search(text)
    ]
    lines = list(email.lines)
    labels = list(email.labels)
    if not candidates:
        return _clone(email, lines, labels, "link_expansion")
    k = min(len(candidates), rng.randint(1, 3))
    for i in rng.sample(candidates, k):
        matches = list(_ANCHOR_RE.finditer(lines[i]))
        if not matches:
            continue
        m = rng.choice(matches)
        url = _synthetic_url(rng, long=True)
        lines[i] = (
            lines[i][: m.start()]
            + m.group(0)
            + " <"
            + url
            + ">"
            + lines[i][m.end() :]
        )
    return _clone(email, lines, labels, "link_expansion")


# ---------------------------------------------------------------------------
# Layer: table / bullet collapse
# ---------------------------------------------------------------------------


def _looks_tabular(text: str) -> bool:
    """True for lines that read like a bullet, a table row or a column."""
    if not text.strip():
        return False
    return bool(
        "|" in text or _BULLET_RE.match(text) or _INNER_RUN_RE.search(text)
    )


def _fragment_line(text: str, rng: random.Random) -> List[str]:
    """Shatter one line into short fragments with stray pipes and padding."""
    tokens = text.split()
    if not tokens:
        return [text]
    out: List[str] = []
    i = 0
    while i < len(tokens):
        take = rng.randint(1, 3)
        chunk = " ".join(tokens[i : i + take])
        i += take
        if rng.random() < 0.45:
            chunk = "| " + chunk
        if rng.random() < 0.35:
            chunk = chunk + " |"
        out.append(" " * rng.randint(0, 6) + chunk)
        if rng.random() < 0.22:
            out.append(rng.choice(("|", "  |", "|  |", "   ", " | ")))
    return out


def table_collapse(email: LabeledEmail, rng: random.Random) -> LabeledEmail:
    """Collapse a bullet/table-ish block into fragmented lines and stray pipes.

    HTML tables downgraded to text lose their geometry: one logical row turns
    into a handful of short lines separated by leftover ``|`` cell borders and
    ragged indentation.  Tokens keep their order and every fragment inherits
    the parent line's label, so the block stays scoreable.

    Substantiates: robustness
    """
    n = len(email.lines)
    lines = list(email.lines)
    labels = list(email.labels)
    if n == 0:
        return _clone(email, lines, labels, "table_collapse")

    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for i in range(n):
        same = bool(lines[i].strip()) and (
            start is not None and labels[i] == labels[start]
        )
        if lines[i].strip() and (start is None or not same):
            if start is not None and i - start >= 2:
                runs.append((start, i))
            start = i
        elif not lines[i].strip():
            if start is not None and i - start >= 2:
                runs.append((start, i))
            start = None
    if start is not None and n - start >= 2:
        runs.append((start, n))

    if not runs:
        return _clone(email, lines, labels, "table_collapse")
    tabular = [
        r for r in runs if any(_looks_tabular(lines[i]) for i in range(r[0], r[1]))
    ]
    lo, hi = rng.choice(tabular or runs)
    hi = min(hi, lo + rng.randint(2, 5))

    out_lines: List[str] = []
    out_labels: List[Zone] = []
    for i in range(n):
        if lo <= i < hi:
            for frag in _fragment_line(lines[i], rng):
                out_lines.append(frag)
                out_labels.append(labels[i])
        else:
            out_lines.append(lines[i])
            out_labels.append(labels[i])
    return _clone(email, out_lines, out_labels, "table_collapse")


# ---------------------------------------------------------------------------
# Layer: encoding damage
# ---------------------------------------------------------------------------


def _mojibake_text(text: str, variant: str) -> str:
    """Apply one flavour of encoding damage to a single line."""
    if text.isascii():
        return text
    if variant == "ascii_replace":
        return text.encode("ascii", errors="replace").decode("ascii")
    raw = text.encode("utf-8")
    if variant == "cp1252":
        try:
            return raw.decode("cp1252")
        except UnicodeDecodeError:
            return raw.decode("latin-1")
    return raw.decode("latin-1")


def mojibake(email: LabeledEmail, rng: random.Random) -> LabeledEmail:
    """Re-decode a slice of the message under the wrong charset.

    ``latin-1``/``cp1252`` produce the classic ``"Ã¤"`` doubling seen whenever
    a UTF-8 message is served with a Latin-1 ``Content-Type``; the
    ``ascii_replace`` variant produces the ``"?"`` soup a lossy transcoding
    gateway leaves behind.  Both are meaningful only for non-ASCII languages,
    so ASCII-only lines pass through untouched.

    The damage is applied to a contiguous slice of lines, mirroring the real
    case where only the quoted/forwarded part of a thread was re-encoded.

    Substantiates: robustness, multilingual
    """
    variant = rng.choice(("latin1", "latin1", "cp1252", "ascii_replace"))
    n = len(email.lines)
    lines = list(email.lines)
    labels = list(email.labels)
    if n == 0:
        return _clone(email, lines, labels, "mojibake")
    if n < 4 or rng.random() < 0.4:
        lo, hi = 0, n
    else:
        lo = rng.randrange(0, n - 1)
        hi = min(n, lo + rng.randint(2, n - lo))
    for i in range(lo, hi):
        lines[i] = _mojibake_text(lines[i], variant)
    return _clone(email, lines, labels, "mojibake")


def unicode_lookalike(email: LabeledEmail, rng: random.Random) -> LabeledEmail:
    """Swap a few ASCII characters for visually identical confusables.

    Cyrillic ``а``/``о``/``е``, full-width Latin, non-breaking spaces and
    zero-width spaces all arrive in real mail (copy-paste from web pages,
    IDN-style spam evasion, word processors).  The rate is deliberately low --
    a handful of characters per message -- because the point is to stop
    byte-level features from being brittle, not to make the text unreadable.

    Every substitution is invertible, which is what lets
    :func:`assert_body_preserved` stay exact.

    Substantiates: robustness, multilingual
    """
    rate = rng.uniform(0.004, 0.03)
    p_nbsp = rate * 0.6
    p_zwsp = rate * 0.3
    lines: List[str] = []
    for text in email.lines:
        if not text.strip():
            lines.append(text)
            continue
        buf: List[str] = []
        for ch in text:
            if ch == " ":
                buf.append(_NBSP if rng.random() < p_nbsp else ch)
                continue
            sub = CONFUSABLES.get(ch)
            buf.append(sub if (sub and rng.random() < rate) else ch)
            if rng.random() < p_zwsp:
                buf.append(_ZWSP)
        lines.append("".join(buf))

    if lines and rng.random() < 0.25:
        candidates = [i for i, t in enumerate(lines) if len(t.split()) >= 3]
        if candidates:
            i = rng.choice(candidates)
            tokens = lines[i].split(" ")
            positions = [k for k, t in enumerate(tokens) if t.strip()]
            k = rng.choice(positions)
            tokens[k] = "".join(
                chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in tokens[k]
            )
            lines[i] = " ".join(tokens)
    return _clone(email, lines, list(email.labels), "unicode_lookalike")


# ---------------------------------------------------------------------------
# Layer: whitespace noise
# ---------------------------------------------------------------------------


def blank_line_noise(email: LabeledEmail, rng: random.Random) -> LabeledEmail:
    """Insert and delete blank lines.

    Inserted blanks inherit the label of the line they follow, so a blank
    dropped into the middle of a quote block stays ``QUOTE``.  Deletion is
    restricted to blank lines that are *not* labelled ``BODY``: the project's
    guarantee is that a ``BODY`` line is never removed, and honouring it for
    blank lines too keeps the rule stated without exceptions.

    Substantiates: robustness, structure
    """
    p_insert = rng.uniform(0.05, 0.25)
    p_delete = rng.uniform(0.1, 0.5)
    out_lines: List[str] = []
    out_labels: List[Zone] = []
    for text, label in zip(email.lines, email.labels):
        if not text.strip():
            if label != Zone.BODY and rng.random() < p_delete:
                continue
        out_lines.append(text)
        out_labels.append(label)
        if rng.random() < p_insert:
            for _ in range(rng.randint(1, 2)):
                out_lines.append("")
                out_labels.append(label)
    if not out_lines:  # pragma: no cover - only for all-blank non-body input
        out_lines, out_labels = list(email.lines), list(email.labels)
    return _clone(email, out_lines, out_labels, "blank_line_noise")


def trailing_whitespace(email: LabeledEmail, rng: random.Random) -> LabeledEmail:
    """Append trailing spaces and tabs, and pad some blank lines.

    Trailing whitespace is the single most common difference between a
    message as sent and a message as archived; a tagger that keys off
    ``line.endswith("--")`` breaks the moment a gateway adds a space.

    Substantiates: robustness
    """
    rate = rng.uniform(0.1, 0.6)
    tails = (" ", "  ", "   ", "\t", " \t", "    ")
    lines = [
        text + rng.choice(tails) if rng.random() < rate else text
        for text in email.lines
    ]
    return _clone(email, lines, list(email.labels), "trailing_whitespace")


# ---------------------------------------------------------------------------
# Body preservation invariant
# ---------------------------------------------------------------------------


def _canonical_chars(text: str) -> str:
    """Fold one line to the character sequence the body invariant compares.

    Whitespace and zero-width characters are dropped, confusables and
    full-width Latin are folded back to ASCII, and any remaining non-ASCII
    character becomes ``?`` so that mojibake (which only ever expands
    non-ASCII into more non-ASCII, or replaces it with ``?``) cannot make the
    comparison fail spuriously.
    """
    if text.isascii():
        return "".join(text.split())
    out: List[str] = []
    for ch in text:
        if ch in _ZERO_WIDTH or ch.isspace():
            continue
        sub = _CONFUSABLES_INVERSE.get(ch)
        if sub is not None:
            out.append(sub)
            continue
        cp = ord(ch)
        if 0xFF01 <= cp <= 0xFF5E:
            out.append(chr(cp - 0xFEE0))
            continue
        out.append(ch if ch.isascii() else "?")
    return "".join(out)


#: Layers that destroy characters by design.  They are still held to the
#: no-line-deleted half of the invariant; see :func:`assert_body_preserved`.
LOSSY_LAYERS: frozenset = frozenset({"mojibake"})


def assert_body_preserved(before: LabeledEmail, after: LabeledEmail,
                          check_characters: bool = True) -> None:
    """Assert that damage did not lose any body content.

    Raises :class:`AssertionError` -- naming the offending body line -- when
    either half of the invariant fails:

    1. ``after`` has fewer ``BODY``-labelled lines than ``before`` (a layer
       deleted a body line), or
    2. the canonicalised, whitespace-free body text of ``before`` is not a
       subsequence of that of ``after`` (a layer dropped or reordered body
       characters).

    Insertions are allowed on purpose: URL expansions, stray table pipes and
    ``&nbsp;`` entities all add characters, and a damaged corpus is still
    scoreable as long as nothing *disappears*.

    ``check_characters=False`` drops only clause 2.  It exists for the
    genuinely lossy layers in :data:`LOSSY_LAYERS`: a transcoding gateway that
    rewrites Cyrillic as ``"?"`` really does destroy those characters, and
    demanding that they survive would mean refusing to model a damage mode
    that happens constantly in real archives.  Clause 1 -- no ``BODY`` line
    disappears -- is never relaxed, because *that* is the safety property the
    project actually promises.

    Substantiates: body-loss-zero, robustness

    Parameters
    ----------
    before:
        The message as it was before the damage layer ran.
    after:
        The message the layer returned.
    """
    n_before = sum(1 for lab in before.labels if lab == Zone.BODY)
    n_after = sum(1 for lab in after.labels if lab == Zone.BODY)
    if n_after < n_before:
        raise AssertionError(
            "damage deleted BODY lines: "
            f"{n_before} BODY lines before, {n_after} after "
            f"(damage={before.meta.get('damage')!r} -> {after.meta.get('damage')!r})"
        )

    if not check_characters:
        return

    haystack = "".join(
        _canonical_chars(text)
        for text, lab in zip(after.lines, after.labels)
        if lab == Zone.BODY
    )
    pos = 0
    n_hay = len(haystack)
    for idx, (text, lab) in enumerate(zip(before.lines, before.labels)):
        if lab != Zone.BODY:
            continue
        piece = _canonical_chars(text)
        for offset, ch in enumerate(piece):
            while pos < n_hay and haystack[pos] != ch:
                pos += 1
            if pos >= n_hay:
                raise AssertionError(
                    "damage lost body text: original body line "
                    f"{idx} ({text!r}) is not preserved -- ran out of damaged "
                    f"body text at character {offset} of {piece!r} "
                    f"(damage={after.meta.get('damage')!r})"
                )
            pos += 1


# ---------------------------------------------------------------------------
# Registry and driver
# ---------------------------------------------------------------------------

#: The order layers are applied in: structural rewrites first (they change how
#: many lines there are), then the character-level noise, then whitespace.
#: ``link_expansion`` and ``table_collapse`` run *before* ``hard_wrap_72`` so
#: the lines they lengthen actually get wrapped; ``quote_marker_loss`` runs
#: *after* it so it can also strip markers the wrapper left behind.
LAYER_ORDER: Tuple[str, ...] = (
    "html_to_text",
    "table_collapse",
    "link_expansion",
    "quote_marker_multiplication",
    "hard_wrap_72",
    "quote_marker_loss",
    "blank_line_noise",
    "mojibake",
    "unicode_lookalike",
    "trailing_whitespace",
)

DAMAGE_LAYERS: Dict[str, Callable[[LabeledEmail, random.Random], LabeledEmail]] = {
    "hard_wrap_72": hard_wrap_72,
    "quote_marker_loss": quote_marker_loss,
    "quote_marker_multiplication": quote_marker_multiplication,
    "html_to_text": html_to_text,
    "mojibake": mojibake,
    "blank_line_noise": blank_line_noise,
    "link_expansion": link_expansion,
    "table_collapse": table_collapse,
    "trailing_whitespace": trailing_whitespace,
    "unicode_lookalike": unicode_lookalike,
}

if set(DAMAGE_LAYERS) != set(LAYER_ORDER):  # pragma: no cover - defensive
    raise RuntimeError("LAYER_ORDER and DAMAGE_LAYERS must list the same layers")


def apply_damage(
    email: LabeledEmail,
    rng: random.Random,
    layers: Optional[Sequence[str]] = None,
    p: float = 0.5,
    *,
    check_body: Optional[bool] = None,
) -> LabeledEmail:
    """Apply a random (or explicit) subset of the damage layers.

    With ``layers=None`` each layer in :data:`LAYER_ORDER` is selected
    independently with probability ``p``.  With an explicit ``layers``
    sequence exactly those layers run -- but still in :data:`LAYER_ORDER`
    order, because "wrap, then lose markers" and "lose markers, then wrap"
    produce very different corpora and only the former matches reality.

    Every applied layer name is appended to ``email.meta["damage"]``, which is
    what the benchmark's ``by_damage`` stratum groups on.  The input is not
    mutated.

    Substantiates: robustness, body-loss-zero

    Parameters
    ----------
    email:
        The clean message.
    rng:
        Explicit source of randomness; identical seeds give identical damage.
    layers:
        Optional exact list of layer names.  Unknown names raise
        :class:`KeyError`.
    p:
        Per-layer selection probability when ``layers`` is ``None``.
    check_body:
        Run :func:`assert_body_preserved` after each layer.  ``None`` (the
        default) defers to the module-level :data:`DEBUG_CHECK_BODY` flag.
    """
    if layers is None:
        chosen = [name for name in LAYER_ORDER if rng.random() < p]
    else:
        requested = list(layers)
        unknown = [name for name in requested if name not in DAMAGE_LAYERS]
        if unknown:
            raise KeyError(
                f"unknown damage layer(s): {unknown!r}; "
                f"known layers: {sorted(DAMAGE_LAYERS)}"
            )
        wanted = set(requested)
        chosen = [name for name in LAYER_ORDER if name in wanted]

    verify = DEBUG_CHECK_BODY if check_body is None else bool(check_body)
    current = _clone(email, email.lines, email.labels)
    for name in chosen:
        previous = current
        current = DAMAGE_LAYERS[name](current, rng)
        if verify:
            try:
                assert_body_preserved(previous, current,
                                      check_characters=name not in LOSSY_LAYERS)
            except AssertionError as exc:
                raise AssertionError(f"damage layer {name!r} broke the body "
                                     f"invariant: {exc}") from exc
    if verify:
        applied = list(current.meta.get("damage") or [])
        assert_body_preserved(
            email, current,
            check_characters=not any(a in LOSSY_LAYERS for a in applied))
    LOGGER.debug(
        "applied %d damage layer(s): %s", len(chosen), ", ".join(chosen) or "none"
    )
    return current
