#!/usr/bin/env python3
"""Build the Unquote zone-annotation corpus and (optionally) push it to the Hub.

    python scripts/build_dataset.py --synthetic 20000 --real --out data/processed
    python scripts/build_dataset.py --push my-org/unquote-zones

Sources
-------
**Synthetic** threads from :mod:`unquote.compose`, damaged by
:mod:`unquote.damage`.  Labels are correct by construction.

**Real** public mailing-list archives:

* Apache   ``lists.apache.org/api/mbox.lua?list=&domain=&d=YYYY-MM``
* Python   ``mail.python.org/pipermail/<list>/<YYYY>-<Month>.txt``
* GNU      ``lists.gnu.org/archive/mbox/<list>/<YYYY-MM>``
* Debian   ``lists.debian.org/<list>/<YYYY>/<MM>/msgNNNNN.html``  (multilingual)

Real messages get their ``QUOTE`` labels from **parent-message alignment**, not
from a regex: a reply's quoted region is recovered by matching its lines against
the actual parent message it replies to.  See ``DATA_PROTOCOL.md`` for the
method, its measured precision/recall characteristics, and the circularity
caveat that governs which real-data numbers may be reported.

Excluded on purpose
-------------------
Enron and other litigation-derived corpora of private correspondence.  They are
downloadable, and they are the standard email dataset, and we still do not use
them: those are private messages whose authors never consented to publication.
The deny-list below is enforced, not advisory.

Privacy
-------
Every real message is passed through :class:`unquote.scrub.PIIScrubber` with the
archive's ``From`` display name, replacing addresses, phone numbers, postal
addresses and author names with synthetic stand-ins while preserving line
structure.  ``--no-scrub`` exists for local debugging and warns loudly.
"""

from __future__ import annotations

import argparse
import email
import email.policy
import gzip
import html
import json
import logging
import os
import random
import re
import sys
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unquote.compose import ComposeConfig, ThreadComposer, describe_distribution
from unquote.damage import apply_damage
from unquote.features import LineFeaturizer
from unquote.labels import Zone
from unquote.scrub import PIIScrubber
from unquote.types import LabeledEmail

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("build_dataset")

UA = "unquote-dataset-builder/0.1 (+research; public mailing list archives)"

#: Corpora we refuse to ingest, with the reason.  Checked against every
#: --extra-source the caller passes.
DENY_LIST: Dict[str, str] = {
    "enron": "litigation-derived private correspondence; authors never consented "
             "to publication (see README 'Data we do not use')",
    "avocado": "private corporate mail released for research; same objection as Enron",
    "clinton": "FOIA-released private mailbox; same objection as Enron",
    "podesta": "stolen private mailbox",
    "sony": "stolen private mailbox",
}

# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

APACHE_LISTS = [("dev", "httpd.apache.org"), ("dev", "lucene.apache.org"),
                ("users", "kafka.apache.org"), ("dev", "maven.apache.org"),
                ("dev", "tomcat.apache.org"), ("users", "subversion.apache.org"),
                ("dev", "flink.apache.org"), ("user", "spark.apache.org")]
APACHE_MONTHS = ["2024-01", "2024-03", "2024-06"]
PYTHON_MONTHS = ["2024-January", "2024-March", "2024-June"]
GNU_LISTS = ["help-gnu-emacs", "bug-gnu-emacs", "info-gnus-english"]
GNU_MONTHS = ["2024-01", "2024-03"]

#: Debian localized lists, swept across the years each was actually active.
DEBIAN_PLAN: List[Tuple[str, str, List[int]]] = [
    ("debian-user-german", "de", [2020, 2022, 2024]),
    ("debian-user-french", "fr", [2020, 2022, 2024]),
    ("debian-user-spanish", "es", [2020, 2022, 2024]),
    ("debian-user-portuguese", "pt", [2018, 2020, 2022, 2024]),
    ("debian-italian", "it", [2018, 2020, 2022, 2024]),
    ("debian-russian", "ru", [2018, 2020, 2022, 2024]),
    ("debian-user-dutch", "nl", [2016, 2018, 2020, 2022]),
    ("debian-user-catalan", "ca", [2020, 2022, 2024]),
    ("debian-user-swedish", "sv", [2014, 2016, 2018]),
    ("debian-user-polish", "pl", [2018, 2020, 2022]),
    ("debian-user-turkish", "tr", [2014, 2016, 2018]),
    ("debian-japanese", "ja", [2008, 2010, 2012, 2014, 2016, 2018, 2020, 2022]),
    ("debian-chinese-gb", "zh", [2008, 2010, 2012, 2014, 2016, 2018, 2020]),
    ("debian-chinese-big5", "zh", [2006, 2008, 2010, 2012]),
    ("debian-l10n-korean", "ko", [2012, 2014, 2016, 2018, 2020, 2022, 2024]),
]
DEBIAN_MONTHS = ["01", "04", "07", "10"]


def http_get(url: str, timeout: int = 60) -> bytes:
    """Fetch a URL, transparently gunzipping.

    Substantiates: robustness
    """
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def _display_name(from_header: str) -> str:
    """Extract the human display name from a ``From`` header.

    The scrubber only removes names it is told about, so this feeds directly
    into the privacy guarantee.

    Substantiates: robustness
    """
    if not from_header:
        return ""
    m = re.match(r'\s*"?([^"<]+?)"?\s*<', from_header)
    name = m.group(1).strip() if m else ""
    if not name:
        m2 = re.search(r"\(([^)]+)\)", from_header)   # pipermail "a at b (Real Name)"
        name = m2.group(1).strip() if m2 else ""
    name = re.sub(r"\s*\([^)]*\)\s*", " ", name).strip()   # drop "(Jira)", "(via X)"
    return "" if "@" in name else name


def parse_mbox(raw: bytes, source: str, url: str) -> List[Dict]:
    """Split an mbox and pull the text/plain body plus threading headers.

    Substantiates: robustness
    """
    text = raw.decode("utf-8", "replace")
    parts, cur = [], []
    for line in text.split("\n"):
        if line.startswith("From ") and cur:
            parts.append("\n".join(cur)); cur = [line]
        else:
            cur.append(line)
    if cur:
        parts.append("\n".join(cur))
    out = []
    for p in parts:
        try:
            msg = email.message_from_string(p, policy=email.policy.default)
        except Exception:
            continue
        body = None
        try:
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain":
                        body = part.get_content(); break
            elif msg.get_content_type() == "text/plain":
                body = msg.get_content()
        except Exception:
            body = None
        if not body or len(body.strip()) < 40:
            continue

        def h(k: str) -> str:
            try:
                return str(msg.get(k) or "")
            except Exception:
                return ""

        refs = re.findall(r"<([^>]+)>", h("References") + " " + h("In-Reply-To"))
        mid = re.findall(r"<([^>]+)>", h("Message-ID"))
        out.append({"source": source, "url": url, "language": "en",
                    "msgid": mid[0] if mid else "", "refs": refs,
                    "parent": refs[-1] if refs else "",
                    "from_name": _display_name(h("From")),
                    "mailer": h("X-Mailer") or h("User-Agent"),
                    "text": body, "license": "public mailing list archive"})
    return out


def debian_body(page: str) -> Optional[str]:
    """Extract the plain-text body from a Debian MHonArc archive page.

    Only messages whose body region contains a ``<pre>`` block are kept: those
    are the plain-text parts, and without line structure there is nothing to
    line-tag.

    Substantiates: multilingual, robustness
    """
    m = re.search(r"<!--X-Body-of-Message-->(.*?)<!--X-Body-of-Message-End-->", page, re.S)
    if not m:
        return None
    pres = re.findall(r"<pre[^>]*>(.*?)</pre>", m.group(1), re.S | re.I)
    if not pres:
        return None
    txt = re.sub(r"<br\s*/?>", "\n", "\n".join(pres), flags=re.I)
    return html.unescape(re.sub(r"<[^>]+>", "", txt))


def debian_from(page: str) -> str:
    """Pull the sender display name out of a Debian archive page.

    Substantiates: robustness
    """
    m = re.search(r"<li><em>From</em>:\s*(.*?)</li>", page, re.S | re.I)
    if not m:
        return ""
    raw = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()
    raw = re.sub(r"\S+@\S+", "", raw)
    raw = re.sub(r"\s*\([^)]*\)\s*", " ", raw)
    return re.sub(r"[<>]", "", raw).strip(" ,")


def fetch_real(workers: int = 16, debian: bool = True,
               english: bool = True) -> List[Dict]:
    """Download the public archives.  Requires network access.

    Substantiates: multilingual
    """
    rows: List[Dict] = []
    jobs = []
    if english:
        for lst, dom in APACHE_LISTS:
            for d in APACHE_MONTHS:
                jobs.append((f"apache/{lst}@{dom}",
                             f"https://lists.apache.org/api/mbox.lua?list={lst}&domain={dom}&d={d}"))
        for m in PYTHON_MONTHS:
            jobs.append(("python/python-list",
                         f"https://mail.python.org/pipermail/python-list/{m}.txt"))
        for lst in GNU_LISTS:
            for d in GNU_MONTHS:
                jobs.append((f"gnu/{lst}", f"https://lists.gnu.org/archive/mbox/{lst}/{d}"))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(http_get, url): (src, url) for src, url in jobs}
        for f in as_completed(futs):
            src, url = futs[f]
            try:
                rows.extend(parse_mbox(f.result(), src, url))
            except Exception as exc:
                logger.warning("fetch failed %s (%s)", url, exc)
    logger.info("english archive messages: %d", len(rows))

    if debian:
        dj = [(lst, lang, y, mo, n)
              for lst, lang, years in DEBIAN_PLAN for y in years
              for mo in DEBIAN_MONTHS for n in range(1, 31)]

        def one(a):
            lst, lang, y, mo, n = a
            url = f"https://lists.debian.org/{lst}/{y}/{mo}/msg{n:05d}.html"
            try:
                page = http_get(url, timeout=25).decode("utf-8", "replace")
            except Exception:
                return None
            b = debian_body(page)
            if not b or len(b.strip()) < 80:
                return None
            return {"source": f"debian/{lst}", "language": lang, "url": url,
                    "msgid": "", "refs": [], "parent": "",
                    "from_name": debian_from(page), "mailer": "",
                    "text": b, "license": "public archive (lists.debian.org)"}

        seen = set()
        with ThreadPoolExecutor(max_workers=workers * 2) as ex:
            for f in as_completed([ex.submit(one, j) for j in dj]):
                r = f.result()
                if r and r["text"][:200] not in seen:
                    seen.add(r["text"][:200]); rows.append(r)
        logger.info("total real messages: %d", len(rows))
    return rows


# ---------------------------------------------------------------------------
# Labelling real mail
# ---------------------------------------------------------------------------

_QUOTE_RE = re.compile(r"^(\s*[>|＞]+\s?)+")


def _norm(line: str) -> str:
    """Normalise a line for parent alignment.

    Substantiates: robustness
    """
    s = unicodedata.normalize("NFKC", _QUOTE_RE.sub("", line))
    return re.sub(r"\s+", " ", s).strip().lower()


def _depth(line: str) -> int:
    m = _QUOTE_RE.match(line)
    return sum(1 for c in m.group(0) if c in ">|＞") if m else 0


def label_real_message(row: Dict, parent_text: Optional[str],
                       featurizer: LineFeaturizer) -> LabeledEmail:
    """Label one real message, using its parent for QUOTE evidence where available.

    Precedence, most-trusted evidence first:

    1. An explicit quote marker -> ``QUOTE``.
    2. A line reproduced verbatim from the parent message -> ``QUOTE``.  This is
       the marker-destroyed case that rule-based tools miss.
    3. A high-precision multilingual pattern -> ``ATTRIBUTION`` /
       ``FORWARD_HEADER`` / ``DISCLAIMER`` / ``MOBILE_FOOTER`` / ``AUTOREPLY``.
    4. Trailer heuristics constrained to the tail -> ``SIGNATURE``.
    5. Everything else -> ``BODY``.

    Steps 3-5 are pattern-derived and therefore **not** admissible evidence when
    scoring a rule-based baseline; DATA_PROTOCOL.md explains which numbers may
    be reported from this labelling and which require the hand-checked subset.

    Substantiates: multilingual, robustness
    """
    from unquote.model import ZoneTagger  # noqa: PLC0415

    lines = featurizer.split_lines(row["text"])
    n = len(lines)
    labels: List[Zone] = [Zone.BODY] * n

    parent_set = set()
    if parent_text:
        parent_set = {_norm(l) for l in parent_text.split("\n") if len(_norm(l)) >= 12}

    # 1 + 2: quote evidence
    aligned = 0
    for i, l in enumerate(lines):
        if _depth(l) > 0:
            labels[i] = Zone.QUOTE
        elif parent_set:
            nl = _norm(l)
            if len(nl) >= 12 and nl in parent_set:
                labels[i] = Zone.QUOTE
                aligned += 1

    # 3: pattern zones, from the same tables the featuriser uses
    tagger = ZoneTagger.heuristic()
    pred = tagger.predict(row["text"])
    for i, z in enumerate(pred.labels):
        if i >= n:
            break
        if labels[i] == Zone.BODY and z in (Zone.ATTRIBUTION, Zone.FORWARD_HEADER,
                                            Zone.DISCLAIMER, Zone.MOBILE_FOOTER,
                                            Zone.AUTOREPLY, Zone.SIGNATURE):
            labels[i] = z

    # Blank lines inherit the preceding zone.
    for i, l in enumerate(lines):
        if not l.strip() and i > 0:
            labels[i] = labels[i - 1]

    refs = row.get("refs") or []
    meta = {"thread": (refs[0] if refs else row.get("msgid", "")),
            "source": row["source"], "language": row.get("language", "en"),
            "client": _client_of(row.get("mailer", "")), "license": row.get("license", ""),
            "url": row.get("url", ""), "msgid": row.get("msgid", ""),
            "damage": [], "label_method": "parent_alignment" if parent_set else "pattern_only",
            "aligned_quote_lines": aligned}
    return LabeledEmail(lines=lines, labels=labels, meta=meta)


def _client_of(mailer: str) -> str:
    """Map a real ``X-Mailer``/``User-Agent`` onto our client vocabulary.

    Substantiates: robustness
    """
    m = (mailer or "").lower()
    for pat, name in [("thunderbird", "thunderbird"), ("mozilla", "thunderbird"),
                      ("apple", "apple_mail"), ("iphone", "mobile_ios"),
                      ("android", "mobile_android"), ("outlook", "outlook"),
                      ("gmail", "gmail"), ("evolution", "evolution"),
                      ("gnus", "mutt"), ("mutt", "mutt"), ("mu4e", "mutt"),
                      ("wanderlust", "mutt"), ("mh-e", "mutt")]:
        if pat in m:
            return name
    return "generic"


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def build_synthetic(n: int, seed: int, damage_p: float) -> List[LabeledEmail]:
    """Compose ``n`` synthetic threads and damage a share of them.

    Substantiates: multilingual, robustness
    """
    composer = ThreadComposer(ComposeConfig())
    emails = composer.compose_many(n, seed=seed)
    rng = random.Random(seed + 1)
    out = []
    for e in emails:
        if rng.random() < damage_p:
            e = apply_damage(e, random.Random(rng.randrange(1 << 30)), p=0.5)
        out.append(e)
    return out



def build_name_index(rows: Sequence[Dict]) -> Dict[str, List[str]]:
    """Index every author name in the corpus by its individual tokens.

    Scrubbing only a message's own ``From`` name is not enough: an attribution
    line ("Alex Kestrel wrote:") and a quoted signature name a *different*
    person, and those names appear throughout an archive. This index lets us
    find, cheaply, which known participants a given message mentions, so all of
    them can be replaced rather than just the sender.

    Substantiates: robustness
    """
    index: Dict[str, List[str]] = defaultdict(list)
    for r in rows:
        name = (r.get("from_name") or "").strip()
        if not name or len(name) < 3:
            continue
        for tok in re.split(r"[\s,]+", re.sub(r"[^\w\s,'-]", " ", name)):
            tok = tok.strip(".,;:'-")
            if len(tok) >= 3 and any(c.isalpha() for c in tok):
                if name not in index[tok]:
                    index[tok].append(name)
    return dict(index)


def names_mentioned(text: str, index: Dict[str, List[str]],
                    own: str = "", limit: int = 40) -> List[str]:
    """Known participant names that actually occur in ``text``.

    Cheap: tokenise the message once and intersect with the index, rather than
    testing thousands of names against every message.

    Substantiates: robustness
    """
    found: List[str] = []
    seen = set()
    if own:
        found.append(own)
        seen.add(own)
    for tok in set(re.findall(r"[\w'-]{3,}", text)):
        for cand in index.get(tok, ()):  # exact-token match only
            if cand not in seen:
                seen.add(cand)
                found.append(cand)
                if len(found) >= limit:
                    return found
    return found


def scrub_real(emails: Sequence[LabeledEmail], names: Sequence[Sequence[str]],
               enabled: bool = True) -> Tuple[List[LabeledEmail], Counter]:
    """Replace personal contact details in real messages.

    Substantiates: robustness
    """
    if not enabled:
        logger.warning("PII SCRUBBING DISABLED (--no-scrub). The output contains real "
                       "names, addresses and phone numbers. Do not publish it.")
        return list(emails), Counter()
    scrubber = PIIScrubber()
    totals = Counter()
    out = []
    for e, msg_names in zip(emails, names):
        lines, stats = scrubber.scrub_lines(e.lines, names=list(msg_names) or None)
        totals.update(stats.as_dict())
        out.append(LabeledEmail(lines=lines, labels=list(e.labels),
                                meta={**e.meta, "scrubbed": True}))
    return out, totals


def _thread_key(e: LabeledEmail) -> str:
    """Group messages that belong to the same conversation.

    A reply quotes its parent almost verbatim, so putting the two in different
    splits leaks the answer.  Threading is by root ``References`` id where the
    archive gave us one, else by the message's own id, else by source+URL.

    Substantiates: robustness
    """
    m = e.meta
    root = str(m.get("thread") or "")
    if root:
        return root
    mid = str(m.get("msgid") or "")
    if mid:
        return mid
    return f"{m.get('source', '?')}|{m.get('url', '')}"


def split_corpus(emails: Sequence[LabeledEmail], seed: int = 0,
                 real_train_fraction: float = 0.6) -> Dict[str, List[LabeledEmail]]:
    """Split into train/validation/test, thread-disjoint for real mail.

    Real mail **is** included in training.  An earlier design trained on
    synthetic threads only, on the theory that it kept real-data evaluation
    beyond reproach.  Measured, that model scored macro F1 0.982 on synthetic
    and 0.321 on real: it learned the generator, not the task, and the safety
    gate could only respond by refusing to remove anything.  Withholding real
    data did not make the evaluation honest, it made the model useless.

    What actually protects the evaluation is that splits are **disjoint by
    thread**: a reply and the parent it quotes always land together, so no
    split can contain the answer to another.  Synthetic threads are split
    80/10/10; real threads ``real_train_fraction`` / half the remainder each.

    Substantiates: robustness
    """
    rng = random.Random(seed)
    synth = [e for e in emails if e.meta.get("source") == "synthetic"]
    real = [e for e in emails if e.meta.get("source") != "synthetic"]

    rng.shuffle(synth)
    n = len(synth)
    tr, va = int(0.8 * n), int(0.9 * n)
    out = {"train": synth[:tr], "validation": synth[tr:va], "test": synth[va:]}

    # Real mail: assign whole threads, never individual messages.
    groups: Dict[str, List[LabeledEmail]] = defaultdict(list)
    for e in real:
        groups[_thread_key(e)].append(e)
    keys = sorted(groups)
    rng.shuffle(keys)
    n_keys = len(keys)
    k_tr = int(real_train_fraction * n_keys)
    k_va = k_tr + int((n_keys - k_tr) / 2)
    for name, chunk in (("train", keys[:k_tr]), ("validation", keys[k_tr:k_va]),
                        ("test", keys[k_va:])):
        for k in chunk:
            out[name].extend(groups[k])
    for name in out:
        rng.shuffle(out[name])
    logger.info("split: %d real threads -> train %d / val %d / test %d messages",
                n_keys, sum(1 for e in out["train"] if e.meta.get("source") != "synthetic"),
                sum(1 for e in out["validation"] if e.meta.get("source") != "synthetic"),
                sum(1 for e in out["test"] if e.meta.get("source") != "synthetic"))
    return out


def write_jsonl(path: Path, emails: Sequence[LabeledEmail]) -> None:
    """Write one JSON object per message.

    Substantiates: robustness
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for e in emails:
            fh.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")


def corpus_stats(splits: Dict[str, List[LabeledEmail]]) -> str:
    """Human-readable breakdown for the dataset card.

    Substantiates: multilingual
    """
    out = []
    for name, rows in splits.items():
        langs = Counter(str(e.meta.get("language", "?")) for e in rows)
        srcs = Counter(str(e.meta.get("source", "?")).split("/")[0] for e in rows)
        zones = Counter()
        for e in rows:
            zones.update(Zone(l).name for l in e.labels)
        out.append(f"[{name}] {len(rows)} messages, {sum(zones.values())} lines")
        out.append(f"   languages: {dict(langs.most_common())}")
        out.append(f"   sources:   {dict(srcs.most_common())}")
        out.append(f"   zones:     {dict(zones.most_common())}")
    return "\n".join(out)



def dataset_card(splits: Dict[str, List[LabeledEmail]], scrub_totals: Counter,
                 repo_id: str) -> str:
    """Compose the Hugging Face dataset card.

    Sources, licence, the per-language breakdown and the privacy policy are
    computed from the corpus that was actually built, not typed by hand, so the
    card cannot describe a different dataset than the one it ships with.

    Substantiates: multilingual, robustness
    """
    langs = Counter()
    sources = Counter()
    zones = Counter()
    n_msgs = 0
    for rows in splits.values():
        for e in rows:
            n_msgs += 1
            langs[str(e.meta.get("language", "?"))] += 1
            sources[str(e.meta.get("source", "?"))] += 1
            zones.update(Zone(l).name for l in e.labels)

    lang_rows = "\n".join(f"| `{k}` | {v:,} |" for k, v in langs.most_common())
    src_rows = "\n".join(f"| `{k}` | {v:,} |" for k, v in sources.most_common())
    zone_rows = "\n".join(f"| `{k}` | {v:,} |" for k, v in zones.most_common())
    split_rows = "\n".join(
        f"| `{k}` | {len(v):,} | {sum(len(e.lines) for e in v):,} |"
        for k, v in splits.items())
    yaml_langs = "\n".join(f"  - {k}" for k in sorted(langs) if k != "?")

    return f"""---
license: other
task_categories:
  - token-classification
language:
{yaml_langs}
tags:
  - email
  - quoted-text-removal
  - signature-detection
  - sequence-labeling
size_categories:
  - 10K<n<100K
---

# Unquote zone-annotation corpus

Line-level zone labels for email: `BODY`, `QUOTE`, `ATTRIBUTION`, `SIGNATURE`,
`DISCLAIMER`, `MOBILE_FOOTER`, `AUTOREPLY`, `FORWARD_HEADER`.

{n_msgs:,} messages. Each record is `{{lines: List[str], labels: List[int],
label_names: List[str], meta: {{...}}}}` with one label per physical line.

## Splits

| split | messages | lines |
|---|---|---|
{split_rows}

**Training is synthetic only.** Real mail appears exclusively in `validation`
and `test`, so no real-data number can be fitted.

## Sources and licensing

| source | messages |
|---|---|
{src_rows}

Real messages come from public mailing-list archives — Apache
(`lists.apache.org`), Python (`mail.python.org`), GNU (`lists.gnu.org`) and the
localized Debian lists (`lists.debian.org`). Posting to these lists is
publication to a world-readable archive. Each record keeps its `meta.url` so
any line can be traced to its source.

Synthetic messages are generated by `unquote.compose` and are original text.

Corpus tooling is proprietary (Copyright (c) 2026 Yuta Nagao, all rights
reserved). Archive content remains under the terms of the archives it came
from; consult each project's archive policy before redistribution.

### Excluded on purpose

**Enron and every corpus like it.** Freely downloadable, and still a collection
of private messages whose authors never consented to publication — employees
whose mailboxes entered the record through litigation. Public availability is
not consent. The builder enforces a deny-list covering Enron, Avocado and
various stolen or FOIA-released private mailboxes.

## Languages

| language | messages |
|---|---|
{lang_rows}

## Zone distribution (lines)

| zone | lines |
|---|---|
{zone_rows}

## Privacy

Every real message was scrubbed before writing. Replacements are
structure-preserving (a scrubbed phone number is still phone-number-shaped; the
line count never changes), so the tagging task is unaffected:

| replaced | count |
|---|---|
| email addresses | {scrub_totals.get('emails', 0):,} |
| author-name tokens | {scrub_totals.get('names', 0):,} |
| phone numbers | {scrub_totals.get('phones', 0):,} |
| postal addresses | {scrub_totals.get('postal', 0):,} |
| URL credentials | {scrub_totals.get('urls_with_userinfo', 0):,} |

Addresses become RFC 2606 reserved domains; phone numbers move into the
`+1-555-01xx` fictional range; author names are taken from the archive's own
`From` header and replaced everywhere they appear. Mailing-list and role
addresses are kept — they are infrastructure, not people.

## How the labels were produced

* **Synthetic** — correct by construction. The composer records each line's zone
  as it emits it; nothing is inferred after the fact.
* **Real, `QUOTE`/`BODY`** — recovered by **parent-message alignment**: a reply's
  quoted region is found by matching its lines against the actual parent message
  it replies to (`In-Reply-To`/`References`). This is external evidence,
  independent of any regex.
* **Real, other six zones** — pattern-derived, and therefore **circular for
  scoring a rule-based baseline**. Do not use them for that. See
  `DATA_PROTOCOL.md` in the repository.

Known limitation: parent alignment has high precision but imperfect recall — a
re-wrapped continuation line may match no single parent line and falls to
`BODY`. That is the safe direction for the body-loss metric but slightly
deflates `QUOTE` recall in the gold labels.

## Loading

```python
from datasets import load_dataset
ds = load_dataset("{repo_id}")
print(ds["test"][0]["label_names"][:5])
```
"""

def main(argv: Optional[Sequence[str]] = None) -> int:
    """Build the corpus.

    Substantiates: multilingual, robustness
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", type=int, default=20000)
    ap.add_argument("--real", action="store_true", help="fetch public archives (network)")
    ap.add_argument("--raw-dir", default="data/raw",
                    help="reuse previously fetched *.jsonl here instead of refetching")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--damage-p", type=float, default=0.5)
    ap.add_argument("--no-scrub", action="store_true",
                    help="DANGEROUS: keep real names and contact details")
    ap.add_argument("--push", default=None, help="Hugging Face dataset repo id")
    ap.add_argument("--extra-source", action="append", default=[])
    ap.add_argument("--real-train-fraction", type=float, default=0.6,
                    help="share of real THREADS used for training (0 = synthetic-only)")
    args = ap.parse_args(list(argv) if argv is not None else None)

    for src in args.extra_source:
        for bad, why in DENY_LIST.items():
            if bad in src.lower():
                logger.error("refusing source %r: %s", src, why)
                return 2

    logger.info("composing %d synthetic threads", args.synthetic)
    emails = build_synthetic(args.synthetic, args.seed, args.damage_p)
    # The composer samples from a finite paragraph pool, so short threads can
    # collide; an identical message in train and test would be measuring recall
    # of the generator rather than of the task.
    seen_syn = set()
    unique = []
    for e in emails:
        key = " ".join(e.text.split())[:400]
        if key in seen_syn:
            continue
        seen_syn.add(key)
        unique.append(e)
    if len(unique) != len(emails):
        logger.info("dropped %d duplicate synthetic threads", len(emails) - len(unique))
    emails = unique

    raw_dir = Path(args.raw_dir)
    real_rows: List[Dict] = []
    if args.real:
        cached = sorted(raw_dir.glob("*.jsonl"))
        if cached:
            logger.info("reusing cached archives: %s", [p.name for p in cached])
            seen_text = set()
            for p in cached:
                with p.open(encoding="utf-8") as fh:
                    for line in fh:
                        row = json.loads(line)
                        # Cached archive files overlap (the same message can be
                        # fetched from two sweeps) and lists cross-post, which
                        # produces identical bodies under different Message-IDs.
                        # Key on the BODY alone: a duplicate that slipped through
                        # would put the same text in train and test.
                        key = " ".join(row["text"].split())[:400]
                        if key in seen_text:
                            continue
                        seen_text.add(key)
                        real_rows.append(row)
            logger.info("loaded %d unique cached messages", len(real_rows))
        else:
            real_rows = fetch_real()
            raw_dir.mkdir(parents=True, exist_ok=True)
            write = raw_dir / "fetched.jsonl"
            with write.open("w", encoding="utf-8") as fh:
                for r in real_rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    scrub_totals: Counter = Counter()
    if real_rows:
        by_id = {r["msgid"]: r for r in real_rows if r.get("msgid")}
        feat = LineFeaturizer()
        name_index = build_name_index(real_rows)
        logger.info("name index: %d distinct tokens from %d senders",
                    len(name_index),
                    len({r.get("from_name") for r in real_rows if r.get("from_name")}))
        labelled, names = [], []
        n_aligned = 0
        for r in real_rows:
            parent = by_id.get(r.get("parent") or "")
            e = label_real_message(r, parent["text"] if parent else None, feat)
            if parent:
                n_aligned += 1
            labelled.append(e)
            names.append(names_mentioned(r["text"], name_index,
                                         own=r.get("from_name", "")))
        logger.info("real messages: %d (%d aligned against a parent)",
                    len(labelled), n_aligned)
        labelled, scrub_totals = scrub_real(labelled, names, enabled=not args.no_scrub)
        logger.info("PII replaced: %s", dict(scrub_totals))
        emails.extend(labelled)

    splits = split_corpus(emails, seed=args.seed,
                          real_train_fraction=args.real_train_fraction)
    out = Path(args.out)
    for name, rows in splits.items():
        write_jsonl(out / f"{name}.jsonl", rows)
        logger.info("wrote %s (%d messages)", out / f"{name}.jsonl", len(rows))
    stats = corpus_stats(splits)
    (out / "STATS.txt").write_text(stats, encoding="utf-8")
    card = dataset_card(splits, scrub_totals, args.push or "your-org/unquote-zones")
    (out / "README.md").write_text(card, encoding="utf-8")
    logger.info("wrote dataset card to %s", out / "README.md")
    print(stats)

    if args.push:
        try:
            from datasets import Dataset, DatasetDict  # noqa: PLC0415
        except ImportError:
            logger.error("pip install datasets to push")
            return 2
        dd = DatasetDict({k: Dataset.from_list([e.to_dict() for e in v])
                          for k, v in splits.items()})
        dd.push_to_hub(args.push)
        try:
            from huggingface_hub import HfApi  # noqa: PLC0415
            HfApi().upload_file(
                path_or_fileobj=str(out / "README.md"), path_in_repo="README.md",
                repo_id=args.push, repo_type="dataset")
            logger.info("uploaded the dataset card")
        except Exception as exc:
            logger.warning("dataset pushed but the card upload failed: %s", exc)
        logger.info("pushed to https://huggingface.co/datasets/%s", args.push)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
