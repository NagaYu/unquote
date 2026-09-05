"""Splits must be disjoint by thread, or the evaluation is measuring memory.

Substantiated claim: robustness.

A reply quotes its parent almost verbatim. If the two land in different splits,
the test set contains the answer to itself. Grouping by thread is what makes
real-data numbers mean anything, now that real mail is in training.
"""

from __future__ import annotations

import json
import pathlib

import pytest

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed"
SPLITS = ("train", "validation", "test")

pytestmark = pytest.mark.skipif(
    not (DATA / "train.jsonl").exists(),
    reason="corpus not built; run scripts/build_dataset.py")


def _rows(split):
    with (DATA / f"{split}.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def _thread_key(meta):
    return (meta.get("thread") or meta.get("msgid")
            or f"{meta.get('source', '?')}|{meta.get('url', '')}")


def _real_keys(split):
    return {_thread_key(d["meta"]) for d in _rows(split)
            if d["meta"].get("source") != "synthetic"}


def _bodies(split):
    return {" ".join("\n".join(d["lines"]).split())[:400] for d in _rows(split)}


@pytest.mark.parametrize("a,b", [("train", "validation"), ("train", "test"),
                                 ("validation", "test")])
def test_real_threads_are_disjoint(a, b):
    overlap = _real_keys(a) & _real_keys(b)
    assert not overlap, f"{len(overlap)} real threads appear in both {a} and {b}"


@pytest.mark.parametrize("a,b", [("train", "validation"), ("train", "test")])
def test_no_verbatim_message_appears_in_two_splits(a, b):
    """Cross-posted mail has identical bodies under different Message-IDs."""
    overlap = _bodies(a) & _bodies(b)
    assert not overlap, f"{len(overlap)} identical message bodies in both {a} and {b}"


def test_every_split_contains_both_real_and_synthetic():
    """Train needs real mail to transfer; eval needs synthetic for clean labels."""
    for split in SPLITS:
        sources = {d["meta"].get("source", "?") for d in _rows(split)}
        assert "synthetic" in sources, f"{split} has no synthetic messages"
        assert any(s != "synthetic" for s in sources), f"{split} has no real messages"


def test_labels_and_lines_stay_aligned_on_disk():
    for split in SPLITS:
        for d in _rows(split):
            assert len(d["lines"]) == len(d["labels"]), f"{split}: length mismatch"


def test_real_messages_are_scrubbed():
    """No real message may reach disk carrying a non-reserved address."""
    import re
    email_re = re.compile(r"[\w.+-]+@[\w.-]+\.\w{2,}")
    leaks = []
    for split in SPLITS:
        for d in _rows(split):
            if d["meta"].get("source") == "synthetic":
                continue
            assert d["meta"].get("scrubbed") is True, "real message not marked scrubbed"
            for line in d["lines"]:
                for addr in email_re.findall(line):
                    low = addr.lower()
                    if low.endswith(("example.com", "example.org", "example.net")):
                        continue
                    if re.search(r"@(?:lists?|mail|groups?)\.", low):
                        continue          # list infrastructure, kept on purpose
                    if re.match(r"^(?:.*-)?(?:list|devel|dev|users?|announce|bugs?|"
                                r"commits?|noreply|no-reply|postmaster|mailer-daemon|"
                                r"owner|request)(?:-.*)?@", low):
                        continue          # role address, kept on purpose
                    leaks.append(addr)
    assert not leaks, f"{len(leaks)} unscrubbed addresses on disk, e.g. {leaks[:5]}"
