#!/usr/bin/env python3
"""Train the ByteLevel-BPE tokenizer on the corpus.

    python scripts/train_tokenizer.py --data data/processed/train.jsonl \
        --vocab-size 32000 --out models/unquote-small

Trained from our own corpus rather than downloaded, so the package stays
self-contained and the vocabulary actually covers the scripts we care about --
a general-purpose English tokenizer spends its vocabulary badly on CJK, and
every wasted token is throughput lost.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unquote.tokenization import ZoneTokenizer

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("train_tokenizer")


def iter_lines(paths: Sequence[Path]) -> Iterator[str]:
    """Yield every line of every message in the given JSONL corpora.

    Substantiates: multilingual
    """
    for p in paths:
        with p.open(encoding="utf-8") as fh:
            for row in fh:
                try:
                    d = json.loads(row)
                except json.JSONDecodeError:
                    continue
                for line in d.get("lines", []):
                    if line.strip():
                        yield line


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Train and save the tokenizer.

    Substantiates: multilingual, speed
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=["data/processed/train.jsonl"])
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--out", default="models/unquote-small")
    args = ap.parse_args(list(argv) if argv is not None else None)

    paths = [Path(p) for p in args.data]
    missing = [p for p in paths if not p.exists()]
    if missing:
        logger.error("missing corpus files: %s (run scripts/build_dataset.py first)", missing)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logger.info("training vocab=%d from %s", args.vocab_size, [str(p) for p in paths])
    tok = ZoneTokenizer.train(iter_lines(paths), vocab_size=args.vocab_size)
    saved = tok.save(out)
    logger.info("saved tokenizer (vocab=%d) to %s", tok.vocab_size, saved)

    probe = ["On Mon, Jan 1, 2024 at 10:00 AM Alice <a@example.com> wrote:",
             "Am 01.01.2024 um 10:00 schrieb Max Muster:",
             "2024年1月1日(月) 10:00 田中太郎さんは書きました:",
             "> 了解しました。ありがとうございます。",
             "본 이메일은 기밀 정보를 포함하고 있습니다."]
    ids, mask = tok.encode_lines(probe, 32)
    for line, row, m in zip(probe, ids, mask):
        logger.info("%2d tok | %s", int(m.sum()), line[:60])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
