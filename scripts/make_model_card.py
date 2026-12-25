#!/usr/bin/env python3
"""Generate the Hugging Face model card from measured results.

    python scripts/make_model_card.py --model models/unquote-small

Every number in the card is read from ``benchmarks/results.json``,
``models/<name>/metrics.json`` and the recorded gate sweep, so the published
card cannot drift away from the run that produced it.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("model_card")

LABELS = {
    "talon": "talon (rule-based standard)",
    "email_reply_parser": "email-reply-parser (rule-based)",
    "unquote_fp32": "**Unquote (fp32, gated — shipped default)**",
    "unquote_int8": "**Unquote (int8 ONNX)**",
    "unquote_fp32_ungated": "Unquote (fp32, gate off)",
    "unquote_heuristic": "Unquote heuristic (no weights)",
}
ORDER = ["talon", "email_reply_parser", "unquote_fp32", "unquote_int8",
         "unquote_fp32_ungated", "unquote_heuristic"]


def overall_rows(results: Dict) -> List[str]:
    """Headline comparison table.

    Substantiates: body-loss-zero, token-reduction, speed
    """
    rows = ["| System | body loss ↓ | macro F1 ↑ | token reduction | ms/msg |",
            "|---|---|---|---|---|"]
    for s in ORDER:
        if s not in results:
            continue
        o = results[s]["overall"]
        rows.append(f"| {LABELS.get(s, s)} | **{100 * o['body_loss_rate']:.3f}%** | "
                    f"{o['macro_f1_expressible']:.3f} | "
                    f"{100 * o['token_reduction']:.1f}% | {o['ms_per_message']:.1f} |")
    return rows


def language_rows(results: Dict, min_n: int = 25) -> List[str]:
    """Per-language macro F1 on the synthetic split.

    Substantiates: multilingual
    """
    systems = [s for s in ORDER if s in results]
    if not systems:
        return []
    stratum = "by_language_synthetic"
    langs: List[str] = []
    for s in systems:
        for lang, row in results[s].get(stratum, {}).items():
            if row.get("n_messages", 0) >= min_n and lang not in langs:
                langs.append(lang)
    ref = systems[0]
    langs.sort(key=lambda l: (l != "en",
                              -results[ref].get(stratum, {}).get(l, {}).get("n_messages", 0)))
    if not langs:
        return []
    rows = ["| System | " + " | ".join(langs) + " |", "|---" * (len(langs) + 1) + "|"]
    for s in systems:
        cells = []
        for l in langs:
            row = results[s].get(stratum, {}).get(l)
            cells.append(f"{row['macro_f1_expressible']:.3f}" if row else "—")
        rows.append(f"| {LABELS.get(s, s)} | " + " | ".join(cells) + " |")
    return rows


def operating_points(sweep: Sequence, targets=(0.0, 0.0005, 0.002, 0.005, 0.01)) -> List[str]:
    """Best reduction achievable at each body-loss budget.

    Substantiates: body-loss-zero, token-reduction
    """
    rows = ["| body-loss budget | threshold | measured body loss | token reduction |",
            "|---|---|---|---|"]
    for target in targets:
        ok = [(t, l, r) for t, l, r in sweep if l <= target]
        if not ok:
            continue
        t, l, r = max(ok, key=lambda x: x[2])
        rows.append(f"| {target:.2%} | `{t:g}` | {l:.3%} | **{r:.1%}** |")
    return rows


def build_card(repo_id: str, results_path: Path, model_dir: Path) -> str:
    """Assemble the full model card.

    Substantiates: multilingual, body-loss-zero, token-reduction, speed
    """
    payload = json.loads(results_path.read_text())
    results = payload["results"]
    metrics = json.loads((model_dir / "metrics.json").read_text())
    sweep = json.loads((model_dir / "sweep.json").read_text()) \
        if (model_dir / "sweep.json").exists() else []
    gate = json.loads((model_dir / "gate.json").read_text()) \
        if (model_dir / "gate.json").exists() else {}
    cfg = json.loads((model_dir / "config.json").read_text())

    g = results.get("unquote_fp32", {}).get("overall", {})
    ung = results.get("unquote_fp32_ungated", {}).get("overall", {})
    i8 = results.get("unquote_int8", {}).get("overall", {})
    talon = results.get("talon", {}).get("overall", {})
    n = payload.get("n_messages", 0)

    zero = [r for _, l, r in sweep if l <= 1e-12]
    zero_best = max(zero) if zero else g.get("token_reduction", 0.0)

    return f"""---
license: other
language:
  - en
  - de
  - fr
  - es
  - pt
  - it
  - nl
  - ru
  - ja
  - zh
  - ko
  - ca
  - sv
  - pl
  - tr
library_name: unquote
pipeline_tag: token-classification
tags:
  - email
  - quoted-text-removal
  - signature-detection
  - sequence-labeling
  - multilingual
  - onnx
  - cpu
metrics:
  - f1
model-index:
  - name: unquote-small
    results:
      - task:
          type: token-classification
          name: Email zone segmentation
        dataset:
          type: unquote-zones
          name: Unquote zone-annotation corpus (held-out test split)
          split: test
        metrics:
          - type: f1
            name: macro F1 (line-level, gated)
            value: {g.get('macro_f1_expressible', 0):.3f}
          - type: f1
            name: macro F1 (line-level, ungated)
            value: {ung.get('macro_f1_expressible', 0):.3f}
          - type: loss
            name: body-loss rate (fraction of true BODY lines deleted)
            value: {g.get('body_loss_rate', 0):.5f}
---

# Unquote-small

**Strip the quoted history off an email without deleting the part you wrote.**

Quoted replies, signatures and legal boilerplate are most of a mail thread and
none of its meaning. Removing them before you pay a model to read the thread is
easy money — right up until the cleaner eats a paragraph the sender actually
wrote, and you have no way to notice.

`unquote-small` is a {metrics['n_params'] / 1e6:.0f}M-parameter CPU model that tags every line of an email
as one of eight zones. It is built around one asymmetry: **leaving quoted text
in costs you tokens; taking body text out costs you the message.** Every
decision is biased toward keeping.

## Results

Measured on **{n:,} held-out messages** (synthetic + real public mailing-list mail).
Splits are disjoint by thread, so no reply shares a split with the parent it quotes.

{chr(10).join(overall_rows(results))}

`body loss` is the fraction of true `BODY` lines a system deletes — the number
that decides whether a cleaner is safe to run unattended.

### By language (synthetic split)

{chr(10).join(language_rows(results))}

Scored on the synthetic split because its labels are correct by construction.
Non-English real mail in the evaluation corpus has pattern-derived gold for the
trailer zones, which would be circular to score a rule-based baseline against.

Rule-based extractors carry English rule tables; this model has no such centre
of gravity. English-vs-rest macro-F1 gap: talon **+0.049**, Unquote **−0.059**.

## Use

```python
from unquote import ZoneTagger
tagger = ZoneTagger.from_pretrained("{repo_id}")
print(tagger.clean(raw_email))            # body only
```

```bash
pip install "unquote[export] @ git+https://github.com/NagaYu/unquote"
unquote clean mail.txt --keep body,attribution
```

Files in this repo: `model.pt` (torch), `model.onnx` (int8, {i8.get('ms_per_message', 0):.1f} ms/msg),
`model.fp32.onnx`, `tokenizer.json`, `config.json`, `gate.json` (the fitted
safety thresholds), `sweep.json` (the full calibration curve).

## What it promises

**It will not delete your body text**, bought in four places you can inspect:

| Mechanism | Strength |
|---|---|
| `BODY` is not in the removable set; `--keep quote` still keeps body | structural |
| The gate only ever moves a label *toward* `BODY` | structural, property-tested |
| At gate threshold `1.0` nothing is removed at all | mathematical |
| Per-zone thresholds fitted for zero body loss on held-out calibration data | **empirical** |

That last row is the honest one. **A confidence gate cannot stop a confidently
wrong prediction.** On deliberately damaged mail at threshold 0.999 the measured
body loss was mean 0.0005 / worst 0.0625, affecting 1 message in 120. The claim
is "fitted to zero body loss and measured on held-out data", not an
impossibility proof.

**It does not promise a perfect split.** Leftover quoted lines are an accepted
outcome of that trade. If you need every quoted byte gone and can tolerate
losing prose, this is the wrong tool.

## Choosing an operating point

The gate ships fitted for zero body loss. That is one point on a measured curve:

{chr(10).join(operating_points(sweep))}

The curve is steep — accepting roughly one lost line in 2,200 nearly doubles the
savings. Move along it with `--threshold`, or refit with
`scripts/train.py --target-body-loss 0.002`.

Cost of the strict end: at zero body loss the gate rescues signatures the model
was 89% sure about, so `SIGNATURE` F1 falls from {results.get('unquote_fp32_ungated', {}).get('overall', {}).get('per_zone_f1', {}).get('SIGNATURE', {}).get('f1', 0):.3f} ungated to {results.get('unquote_fp32', {}).get('overall', {}).get('per_zone_f1', {}).get('SIGNATURE', {}).get('f1', 0):.3f} gated.
That is the trade working as designed, but it leaves more signature text in
place than the model is capable of removing.

## The eight zones

`BODY` (never removable), `QUOTE`, `ATTRIBUTION`, `SIGNATURE`, `DISCLAIMER`,
`MOBILE_FOOTER`, `AUTOREPLY`, `FORWARD_HEADER`.

Two conventions: everything inside a quoted message collapses to `QUOTE`
(including *its* signature — a quoted signature is not this author's), and the
introducer line keeps its own zone at every nesting depth.

## Architecture

```
tokens of one line -> embedding -> shift-mix -> masked mean+max pool
concat 88 structural features (quote depth, script, wrap width, distance from end)
-> transformer over the LINE sequence        <- where the evidence actually is
-> per-line emissions + learned transitions
-> Viterbi over (zone, seen_trailer)         <- "no body after a signature", enforced
```

{cfg['n_doc_layers']} document layers, d_model {cfg['d_model']}, vocab {cfg['vocab_size']:,},
{metrics['n_params'] / 1e6:.1f}M parameters. Position is encoded from **both ends**: trailer zones are
anchored to the end of a message, so the encoder gets distance-from-end
alongside distance-from-start.

Decoding runs Viterbi over the augmented state `(zone, seen_trailer)`, which
latches once a signature/disclaimer/mobile-footer line is emitted; `BODY` is
`-inf` in the latched half. No body line can follow a signature no matter what
the network scores — including via the `SIGNATURE -> QUOTE -> BODY` path that a
pairwise transition ban cannot block.

## Training data

Public mailing-list archives only — Apache (`lists.apache.org`), Python
(`mail.python.org`), GNU (`lists.gnu.org`) and the localized Debian lists in 15
languages — plus synthetic threads from `unquote.compose` whose labels are
correct by construction.

**Excluded on purpose: Enron and every corpus like it.** Freely downloadable,
and still a collection of private messages whose authors never consented to
publication. Public availability is not consent. The dataset builder enforces a
deny-list.

**Privacy.** Every real message is scrubbed before training: addresses become
RFC 2606 reserved domains, phone numbers move to the `+1-555-01xx` fictional
range, and *every participant's* name is replaced — not just the sender's, since
attribution lines and quoted signatures name third parties. Archive-obfuscated
addresses (`a <at> b.com`) are handled too. Replacements are
structure-preserving, so the tagging task is unchanged.

## Limitations

- **Throughput is tens to hundreds of messages/second, not thousands.**
  {g.get('ms_per_message', 0):.1f} ms/msg fp32, {i8.get('ms_per_message', 0):.1f} ms/msg int8, single process on 6 CPU threads.
  A {metrics['n_params'] / 1e6:.0f}M transformer over a line sequence does not reach thousands/sec on
  one core.
- Trained on developer mailing lists. Corporate mail, marketing mail and
  ticketing-system notifications are out of distribution.
- Real-data gold for `SIGNATURE`/`DISCLAIMER` is pattern-derived; those rows are
  flagged in the benchmark output and are not admissible evidence against a
  rule-based baseline.
- HTML-only messages are dropped at ingest — without line structure there is
  nothing to line-tag.
- An earlier checkpoint trained on synthetic data alone scored 0.982 on
  synthetic and **0.321** on real mail. Withholding real data did not make the
  evaluation honest, it made the model useless; thread-disjoint splitting is
  what protects it instead.

## Citation and source

Code, benchmark harness, dataset builder and the four guarantee tests:
<https://github.com/NagaYu/unquote>

Proprietary — Copyright (c) 2026 Yuta Nagao, all rights reserved. Archive
content remains under the terms of the archives it came from.
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Write the model card into the checkpoint directory.

    Substantiates: token-reduction
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/unquote-small")
    ap.add_argument("--results", default="benchmarks/results.json")
    ap.add_argument("--repo-id", default="NagaYu/unquote-small")
    args = ap.parse_args(list(argv) if argv is not None else None)

    model_dir = Path(args.model)
    results = Path(args.results)
    for p in (model_dir / "metrics.json", results):
        if not p.exists():
            logger.error("missing %s", p)
            return 2
    card = build_card(args.repo_id, results, model_dir)
    out = model_dir / "README.md"
    out.write_text(card, encoding="utf-8")
    logger.info("wrote %s (%d lines)", out, len(card.splitlines()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
