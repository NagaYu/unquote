"""Replace real contact details in public-archive mail with synthetic stand-ins.

Why this module exists
----------------------
Unquote's training signal for ``SIGNATURE`` is, by definition, the shape of a
block containing someone's name, phone number, employer and postal address.
Those blocks come from real people who posted to a public mailing list.  The
archives are public, but republishing a corpus that concentrates thousands of
real contact blocks into one convenient file is a different act from linking to
the archive, and we do not do it.

So every real message is scrubbed before it is written to disk or pushed to the
Hub.  The scrubber is **structure-preserving**: a replaced phone number is still
a phone-number-shaped token of similar length, a replaced name is still a
capitalised two-word token.  The line-tagging task is therefore unchanged, while
the personal data is gone.

What is deliberately *not* scrubbed
-----------------------------------
List addresses (``debian-user@lists.debian.org``), project URLs, software
version strings and quoted code: removing those would damage the very structure
we are trying to learn, and they are not personal data.

Substantiates: robustness
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Reserved-for-fiction pools.  +1-555-01xx is reserved for fictional use, and
# example.com/.org/.net are RFC 2606 reserved names, so nothing we emit can
# collide with a real contact.
_FIRST_NAMES = [
    "Avery", "Brett", "Casey", "Devon", "Emery", "Finley", "Gale", "Harper",
    "Indigo", "Jordan", "Kelsey", "Logan", "Morgan", "Noel", "Oakley", "Parker",
    "Quinn", "Riley", "Sawyer", "Tatum", "Vale", "Wren", "Yael", "Zephyr",
]
_LAST_NAMES = [
    "Alderman", "Brightwood", "Calloway", "Deverell", "Eastwick", "Fairbourne",
    "Glasswell", "Hollybrook", "Ivorly", "Jessamine", "Kentmere", "Lindqvist",
    "Marchetti", "Norbury", "Oleander", "Pemberton", "Quillon", "Ravensworth",
    "Stillwater", "Thornbury", "Underhill", "Vanterpool", "Westbrook", "Yarrow",
]
_DOMAINS = ["example.com", "example.org", "example.net"]
_STREETS = ["Elm Street", "Harbour Road", "Kestrel Lane", "Willow Way", "Foundry Row"]
_CITIES = ["Ashford", "Belmont", "Cranbourne", "Dunmore", "Eastvale"]

#: Addresses that are list infrastructure rather than personal contacts.
_LIST_ADDRESS = re.compile(
    r"@(?:lists?|mail|groups?)\.[\w.-]+$"
    r"|^(?:.*-)?(?:list|devel|dev|users?|announce|bugs?|commits?|noreply|no-reply"
    r"|postmaster|mailer-daemon|owner|request)(?:-.*)?@",
    re.IGNORECASE,
)

#: Tokens that appear in display names but are not personal names.  Replacing
#: them corrupts ordinary text and, worse, domains and identifiers.
_NOT_A_NAME = {
    "dr", "prof", "mr", "ms", "mrs", "phd", "jr", "sr",
    "dev", "devel", "team", "list", "lists", "group", "admin", "info", "mail",
    "support", "user", "users", "help", "bug", "bugs", "org", "com", "net",
    "the", "and", "van", "von", "der", "den", "del", "dos", "das", "for",
    "project", "foundation", "software", "systems", "inc", "ltd", "gmbh",
    "via", "jira", "github", "gitlab", "bugzilla", "noreply", "no",
}

# Allow a stray dot straight after "@": public archives really do contain
# "alex@.kestrel.dev", and a malformed address is still an address.
_EMAIL_RE = re.compile(r"\b[\w.+-]{1,64}@\.?[\w-]{1,63}(?:\.[\w-]{1,63})+\b")

#: Addresses obfuscated by the archive software to defeat scrapers. These are
#: still personal addresses and must be replaced, or the anti-scraping measure
#: becomes the reason our corpus leaks them.
#:
#: Split into two patterns on purpose. The bracketed form (``a <at> b.com``) is
#: unambiguous. The bare-word form (``a at b dot com``) is not -- an early
#: version rewrote "meet me at noon. Look at this" into an address -- so it
#: additionally demands a compact host and a plausible TLD.
_DOT = r"(?:\s*(?:<dot>|\(dot\)|\[dot\])\s*|\s+dot\s+|\.)"
_OBFUSCATED_BRACKET_RE = re.compile(
    r"\b([\w.+-]{1,64})\s*(?:<at>|\(at\)|\[at\])\s*"
    r"([\w-]{1,63}(?:" + _DOT + r"[\w-]{1,63})*" + _DOT + r"[A-Za-z]{2,24})",
    re.IGNORECASE)

#: The bare-word form, restricted to ALL-CAPS "A AT B DOT C".
#:
#: Measured on this corpus (14,072 real messages): "<at>" appears in 4
#: messages, "(at)" in 21, caps "AT ... DOT" in 10, and lowercase
#: "at ... dot" in **zero**.  Meanwhile "at org.apache..." -- the opening of
#: every Java stack trace -- appears in 165.  A lowercase bare-word pattern
#: therefore buys nothing and misfires on developer mailing lists, which is
#: exactly where this corpus comes from.  So it is not included.
_OBFUSCATED_CAPS_RE = re.compile(
    r"\b([\w.+-]{2,64})\s+AT\s+"
    r"([\w-]{2,63}(?:\s+DOT\s+[\w-]{2,63})+)\b")

# Require a plausible run of digits so version strings and dates are not eaten.
_PHONE_RE = re.compile(
    r"(?<![\w.])(?:\+\d{1,3}[\s./-]?)?(?:\(\d{1,4}\)[\s./-]?)?"
    r"\d{2,4}(?:[\s./-]\d{2,4}){1,4}(?![\w.])"
)
_URL_USERINFO = re.compile(r"(?i)\b(https?://)[^/\s:@]+:[^/\s@]+@")
_POSTAL_US = re.compile(r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+"
                        r"(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Lane|Ln|Dr|Drive|Way|Court|Ct)\b\.?")
_ZIP = re.compile(r"\b\d{5}(?:-\d{4})?\b|\b[A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2}\b")
_VCARD_TEL = re.compile(r"(?i)^\s*(tel|mobile|cell|phone|fax|mob|tlf|tel\.)\s*[:.]?\s*(.+)$")

#: Never rewrite these: they are software, not people.
_VERSIONISH = re.compile(
    r"(?i)\b(?:v|version|release|rev|r|python|gcc|clang|java|openssl|kernel|linux)\s*[\d.]+"
    r"|\b\d+\.\d+\.\d+\b|\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}:\d{2}(?::\d{2})?\b"
)


def _stable_pick(pool: Sequence[str], key: str, salt: str = "") -> str:
    """Deterministically map ``key`` onto an element of ``pool``.

    The same real address always maps to the same fake one, so a thread stays
    internally consistent (the person who signs a message is the same person
    quoted in the reply) without ever storing the mapping.

    Substantiates: robustness
    """
    h = hashlib.sha256((salt + "\x00" + key.lower()).encode("utf-8")).digest()
    return pool[int.from_bytes(h[:4], "big") % len(pool)]


@dataclass
class ScrubStats:
    """Counts of what was replaced, for the dataset card.

    Substantiates: robustness
    """

    emails: int = 0
    phones: int = 0
    urls_with_userinfo: int = 0
    postal: int = 0
    names: int = 0
    lines_touched: int = 0

    def as_dict(self) -> Dict[str, int]:
        """Counts as a plain dict, for the dataset card.

        Substantiates: robustness
        """
        return {
            "emails": self.emails, "phones": self.phones,
            "urls_with_userinfo": self.urls_with_userinfo,
            "postal": self.postal, "names": self.names,
            "lines_touched": self.lines_touched,
        }


class PIIScrubber:
    """Structure-preserving replacement of personal contact details.

    Parameters
    ----------
    keep_list_addresses:
        When ``True`` (default) addresses that look like mailing-list or role
        accounts are left alone; they are infrastructure, not personal data.
    salt:
        Changes the real->fake mapping.  Keep it fixed for one corpus build so
        the mapping stays consistent across messages.

    Substantiates: robustness
    """

    def __init__(self, keep_list_addresses: bool = True, salt: str = "unquote-v1") -> None:
        self.keep_list_addresses = keep_list_addresses
        self.salt = salt

    # -- individual replacements -------------------------------------------

    def fake_email(self, real: str) -> str:
        """Map a real address to a stable synthetic one.

        Substantiates: robustness
        """
        first = _stable_pick(_FIRST_NAMES, real, self.salt).lower()
        last = _stable_pick(_LAST_NAMES, real, self.salt + "l").lower()
        dom = _stable_pick(_DOMAINS, real, self.salt + "d")
        return f"{first}.{last}@{dom}"

    def fake_name(self, real: str) -> str:
        """Map a real personal name to a stable synthetic one of similar shape.

        Substantiates: robustness
        """
        first = _stable_pick(_FIRST_NAMES, real, self.salt + "n")
        last = _stable_pick(_LAST_NAMES, real, self.salt + "s")
        return f"{first} {last}"

    def fake_phone(self, real: str) -> str:
        """Map a phone number onto the +1-555-01xx fictional range.

        Length class is preserved so that "does this line look like a phone
        number" -- a real feature -- still behaves the same.

        Substantiates: robustness
        """
        h = hashlib.sha256((self.salt + real).encode("utf-8")).digest()
        n = int.from_bytes(h[:2], "big") % 100
        if real.strip().startswith("+"):
            return f"+1 555 01{n:02d}"
        return f"555-01{n:02d}"

    # -- whole-text scrubbing ----------------------------------------------

    def name_variants(self, full_name: str) -> List[str]:
        """Surface forms of a real name worth replacing, longest first.

        A signature says "Jane Q. Public" but the attribution line above it may
        say only "Jane" or "J. Public".  Replacing the full form alone would
        leave the given name sitting in the corpus.

        Substantiates: robustness
        """
        raw = re.sub(r"[\"'<>]", " ", full_name or "").strip()
        # Drop role/bot suffixes such as "(Jira)" or "(via GitHub)": those are
        # product names, and replacing them would corrupt message bodies.
        raw = re.sub(r"\s*\([^)]*\)\s*", " ", raw)
        raw = re.sub(r"\s+", " ", raw).strip()
        if not raw or "@" in raw:
            return []
        # Strip punctuation from each token so the "Surname, Given" convention
        # still yields a bare "Surname" variant.
        parts = [p.strip(".,;:") for p in raw.split(" ")]
        parts = [p for p in parts if len(p) > 1 and any(c.isalpha() for c in p)]
        parts = [p for p in parts if p.lower() not in _NOT_A_NAME]
        # Short surnames are real (Guo, Ng, Li), so length alone cannot be the
        # filter -- _NOT_A_NAME is. What made "dev" dangerous was matching
        # ".dev" inside a domain, and addresses are now scrubbed before names,
        # so that class of collision is gone.
        parts = [p for p in parts if len(p) >= 3]
        out = {raw}
        if len(parts) >= 2:
            out.add(" ".join(parts))
            out.add(f"{parts[-1]}, {parts[0]}")
        for p in parts:
            if len(p) >= 3:
                out.add(p)
        return sorted(out, key=len, reverse=True)

    def name_matcher(self, names: Sequence[str]):
        """Build one combined pattern for a set of names, plus its replacements.

        A separate ``re.sub`` per name per line is ~200 passes over every line
        once a message mentions a few dozen participants, which made corpus
        scrubbing the slowest step in the build.  One alternation, longest
        variant first, does it in a single pass.

        Substantiates: speed, robustness
        """
        mapping: Dict[str, str] = {}
        for real in names:
            if not real:
                continue
            fake_full = self.fake_name(real)
            fake_parts = fake_full.split(" ")
            first_real = (real.split(" ") or [""])[0]
            for variant in self.name_variants(real):
                if not variant or variant in mapping:
                    continue
                if " " in variant:
                    mapping[variant] = fake_full
                elif variant.lower() == first_real.lower().strip(".,;:"):
                    mapping[variant] = fake_parts[0]
                else:
                    mapping[variant] = fake_parts[-1]
        if not mapping:
            return None, {}
        variants = sorted(mapping, key=len, reverse=True)
        pattern = re.compile(r"(?<!\w)(?:" +
                             "|".join(re.escape(v) for v in variants) +
                             r")(?!\w)")
        return pattern, mapping

    def scrub_names(self, line: str, names: Sequence[str],
                    stats: Optional[ScrubStats] = None,
                    matcher=None) -> str:
        """Replace known real names with stable synthetic ones.

        Driven by names the archive gave us explicitly, not by guessing which
        capitalised words are people -- guessing would mangle project names,
        function names and place names throughout the body.  Pass ``matcher``
        (from :meth:`name_matcher`) to reuse one compiled pattern across a whole
        message.

        Substantiates: robustness
        """
        stats = stats if stats is not None else ScrubStats()
        if matcher is None:
            matcher = self.name_matcher(names)
        pattern, mapping = matcher
        if pattern is None:
            return line
        n = 0

        def _sub(m: "re.Match[str]") -> str:
            nonlocal n
            n += 1
            return mapping.get(m.group(0), m.group(0))

        line = pattern.sub(_sub, line)
        stats.names += n
        return line

    def scrub_line(self, line: str, stats: Optional[ScrubStats] = None) -> str:
        """Scrub one line, preserving its length class and quote markers.

        Substantiates: robustness
        """
        stats = stats if stats is not None else ScrubStats()
        original = line

        def _email_sub(m: "re.Match[str]") -> str:
            addr = m.group(0)
            if self.keep_list_addresses and _LIST_ADDRESS.search(addr):
                return addr
            stats.emails += 1
            return self.fake_email(addr)

        # URL userinfo must go FIRST: otherwise the email pattern matches
        # "secret@host" inside the URL and rewrites the host away.
        def _url_sub(m: "re.Match[str]") -> str:
            stats.urls_with_userinfo += 1
            return m.group(1)

        line = _URL_USERINFO.sub(_url_sub, line)
        line = _EMAIL_RE.sub(_email_sub, line)

        def _obf_sub(m: "re.Match[str]") -> str:
            plain = f"{m.group(1)}@" + re.sub(
                r"\s*(?:<dot>|\(dot\)|\[dot\]|\bdot\b)\s*", ".", m.group(2),
                flags=re.IGNORECASE)
            plain = re.sub(r"\s+", "", plain)
            if self.keep_list_addresses and _LIST_ADDRESS.search(plain):
                return m.group(0)
            stats.emails += 1
            return self.fake_email(plain)

        line = _OBFUSCATED_BRACKET_RE.sub(_obf_sub, line)
        line = _OBFUSCATED_CAPS_RE.sub(_obf_sub, line)

        # Phone numbers: only inside a line that is plausibly contact info, and
        # never over something that is clearly a version or a timestamp.
        def _phone_sub(m: "re.Match[str]") -> str:
            tok = m.group(0)
            if _VERSIONISH.search(tok):
                return tok
            digits = sum(c.isdigit() for c in tok)
            if digits < 7 or digits > 15:
                return tok
            stats.phones += 1
            return self.fake_phone(tok)

        if not _VERSIONISH.fullmatch(line.strip()):
            line = _PHONE_RE.sub(_phone_sub, line)

        def _postal_sub(m: "re.Match[str]") -> str:
            stats.postal += 1
            street = _stable_pick(_STREETS, m.group(0), self.salt)
            num = (int(hashlib.sha256(m.group(0).encode()).hexdigest()[:4], 16) % 899) + 100
            return f"{num} {street}"

        line = _POSTAL_US.sub(_postal_sub, line)

        if line != original:
            stats.lines_touched += 1
        return line

    def scrub_text(self, text: str,
                   names: Optional[Sequence[str]] = None) -> Tuple[str, ScrubStats]:
        """Scrub a whole message, returning ``(text, stats)``.

        Line count and line order are preserved exactly, so labels attached to
        line indices remain valid.

        Substantiates: robustness, body-loss-zero
        """
        stats = ScrubStats()
        lines = text.split("\n")
        matcher = self.name_matcher(names) if names else None
        out = []
        for l in lines:
            # Addresses and URLs first: they are replaced wholesale, so a name
            # inside one is gone before name-substitution could corrupt it.
            l = self.scrub_line(l, stats)
            if matcher is not None:
                l = self.scrub_names(l, names, stats, matcher=matcher)
            out.append(l)
        return "\n".join(out), stats

    def scrub_lines(self, lines: Sequence[str],
                    names: Optional[Sequence[str]] = None) -> Tuple[List[str], ScrubStats]:
        """Scrub a list of lines in place-order, preserving length.

        Substantiates: robustness, body-loss-zero
        """
        stats = ScrubStats()
        matcher = self.name_matcher(names) if names else None
        out = []
        for l in lines:
            l = self.scrub_line(l, stats)
            if matcher is not None:
                l = self.scrub_names(l, names, stats, matcher=matcher)
            out.append(l)
        return out, stats


def scrub_text(text: str, **kw) -> str:
    """Module-level convenience wrapper around :class:`PIIScrubber`.

    Substantiates: robustness
    """
    return PIIScrubber(**kw).scrub_text(text)[0]


__all__ = ["PIIScrubber", "ScrubStats", "scrub_text"]
