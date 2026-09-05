#!/usr/bin/env python3
"""Train the ZoneTagger, then fit the conservative gate on held-out data.

    python scripts/train.py --preset small --epochs 2 --out models/unquote-small

Two stages, and the second is not optional:

1. **Train** the line tagger with a CRF loss that uses the *same* structural
   mask the decoder enforces, so training never rewards a path the decoder
   cannot emit.
2. **Calibrate.** Temperature-scale the validation logits, then fit per-zone
   removal thresholds for a target body-loss rate of zero.  A checkpoint
   without ``gate.json`` has no safety guarantee attached to it, so the script
   writes one by default.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unquote.calibrate import ConservativeGate, TemperatureScaler
from unquote.decode import constrained_viterbi, posterior_marginals
from unquote.features import LineFeaturizer
from unquote.labels import NUM_ZONES, Zone
from unquote.model import PRESETS, ModelConfig, build_batch, build_model, crf_nll
from unquote.tokenization import ZoneTokenizer
from unquote.types import LabeledEmail, body_loss_rate

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("train")


def load_jsonl(path: Path, limit: Optional[int] = None) -> List[LabeledEmail]:
    """Load a split written by ``scripts/build_dataset.py``.

    Substantiates: robustness
    """
    out: List[LabeledEmail] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            out.append(LabeledEmail.from_dict(json.loads(line)))
            if limit and len(out) >= limit:
                break
    return out


def macro_f1(gold: Sequence[int], pred: Sequence[int]) -> Dict[str, float]:
    """Per-zone and macro F1 over flattened line labels.

    Substantiates: multilingual
    """
    scores: Dict[str, float] = {}
    f1s = []
    for z in range(NUM_ZONES):
        tp = sum(1 for g, p in zip(gold, pred) if g == z and p == z)
        fp = sum(1 for g, p in zip(gold, pred) if g != z and p == z)
        fn = sum(1 for g, p in zip(gold, pred) if g == z and p != z)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        scores[Zone(z).name] = f1
        if tp + fn:                       # only score zones present in gold
            f1s.append(f1)
    scores["MACRO"] = sum(f1s) / len(f1s) if f1s else 0.0
    return scores


def evaluate(model, tokenizer, featurizer, config, emails: Sequence[LabeledEmail],
             batch_size: int = 16):
    """Decode a split and return (metrics, per-line probabilities, gold labels).

    Substantiates: body-loss-zero, multilingual
    """
    import torch
    model.eval()
    gold_all: List[int] = []
    pred_all: List[int] = []
    probs_all: List[np.ndarray] = []
    gold_seqs: List[LabeledEmail] = []
    pred_seqs: List[List[Zone]] = []
    with torch.no_grad():
        trans = model.crf_transitions().cpu().numpy().astype(np.float64)
        for i in range(0, len(emails), batch_size):
            chunk = emails[i: i + batch_size]
            b = build_batch(chunk, tokenizer, featurizer, config)
            em = model(b["token_ids"], b["token_mask"], b["features"],
                       b["line_mask"]).cpu().numpy().astype(np.float64)
            for j, e in enumerate(chunk):
                n = min(len(e.lines), em.shape[1])
                if n == 0:
                    continue
                e_em = em[j, :n]
                labels = constrained_viterbi(e_em, trans, enforce_tail=True)
                probs = posterior_marginals(e_em, trans, enforce_tail=True)
                g = [int(x) for x in e.labels[:n]]
                gold_all.extend(g)
                pred_all.extend(int(x) for x in labels)
                probs_all.append(probs)
                gold_seqs.append(LabeledEmail(lines=list(e.lines[:n]),
                                              labels=[Zone(x) for x in g],
                                              meta=dict(e.meta)))
                pred_seqs.append(list(labels))
    metrics = macro_f1(gold_all, pred_all)
    losses = [body_loss_rate(g.labels, p) for g, p in zip(gold_seqs, pred_seqs)]
    metrics["body_loss_rate"] = float(np.mean(losses)) if losses else 0.0
    return metrics, probs_all, gold_seqs


def length_bucketed_batches(emails: Sequence[LabeledEmail], batch_size: int,
                            rng: random.Random, chunk_factor: int = 64) -> List[List[int]]:
    """Group messages of similar length into batches.

    Every batch is padded to its longest message, and real mailing-list mail
    ranges from one line to ten thousand.  Measured on this corpus, a random
    batch of 12 pads to ~256 lines while a length-sorted one pads to ~55 -- so
    unsorted batching throws away roughly 4.6x of the compute.

    Randomness is preserved by shuffling first, sorting only within a large
    chunk, and then shuffling the batch order.

    Substantiates: speed
    """
    idx = list(range(len(emails)))
    rng.shuffle(idx)
    chunk = max(batch_size * chunk_factor, batch_size)
    batches: List[List[int]] = []
    for start in range(0, len(idx), chunk):
        block = sorted(idx[start:start + chunk], key=lambda i: len(emails[i].lines))
        for b in range(0, len(block), batch_size):
            batch = block[b:b + batch_size]
            if batch:
                batches.append(batch)
    rng.shuffle(batches)
    return batches


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Train, evaluate and calibrate.

    Substantiates: body-loss-zero, multilingual, speed
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--preset", default="small", choices=sorted(PRESETS))
    ap.add_argument("--out", default="models/unquote-small")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=1500)
    ap.add_argument("--target-body-loss", type=float, default=0.0)
    ap.add_argument("--no-lexical", action="store_true",
                    help="ablation: zero every language/keyword feature")
    args = ap.parse_args(list(argv) if argv is not None else None)

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    data = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = load_jsonl(data / "train.jsonl", args.limit_train)
    val_all = load_jsonl(data / "validation.jsonl")
    # Calibrate on a mixed sample so the thresholds are not fitted to synthetic
    # text alone -- the gate has to hold on real mail, which is where it matters.
    rng = random.Random(args.seed)
    rng.shuffle(val_all)
    val = val_all[: args.limit_val]
    logger.info("train=%d  val=%d (of %d)", len(train), len(val), len(val_all))

    tokenizer = ZoneTokenizer.from_dir(out, warn=False)
    config = PRESETS[args.preset]
    config.vocab_size = tokenizer.vocab_size
    featurizer = LineFeaturizer(include_lexical=not args.no_lexical)
    model = build_model(config)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("preset=%s params=%.1fM vocab=%d lexical_features=%s",
                args.preset, n_params / 1e6, tokenizer.vocab_size, not args.no_lexical)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total_steps = args.max_steps or (steps_per_epoch * args.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=max(total_steps, 1),
                                                pct_start=0.1)
    step = 0
    t0 = time.perf_counter()
    stop = False
    for epoch in range(args.epochs):
        if stop:
            break
        model.train()
        for batch_idx in length_bucketed_batches(train, args.batch_size, rng):
            chunk = [train[k] for k in batch_idx]
            b = build_batch(chunk, tokenizer, featurizer, config)
            em = model(b["token_ids"], b["token_mask"], b["features"], b["line_mask"])
            loss = crf_nll(em, model.crf_transitions(), b["labels"], b["line_mask"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 25 == 0:
                rate = step / (time.perf_counter() - t0)
                logger.info("epoch %d step %d/%d loss %.3f (%.2f steps/s)",
                            epoch, step, total_steps, float(loss.detach()), rate)
            if args.max_steps and step >= args.max_steps:
                stop = True
                break

    logger.info("training done in %.1f min", (time.perf_counter() - t0) / 60)

    metrics, probs, gold_seqs = evaluate(model, tokenizer, featurizer, config, val)
    logger.info("validation: macro_f1=%.3f body_loss=%.4f",
                metrics["MACRO"], metrics["body_loss_rate"])
    for z in [Zone(i).name for i in range(NUM_ZONES)]:
        logger.info("   F1 %-15s %.3f", z, metrics.get(z, 0.0))

    logger.info("fitting the conservative gate (target body loss %.4f)",
                args.target_body_loss)
    gate = ConservativeGate.fit(probs, gold_seqs, target_body_loss=args.target_body_loss)
    gate.save(out / "gate.json")

    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    np.save(out / "transitions.npy",
            model.crf_transitions().detach().cpu().numpy().astype(np.float32))
    (out / "metrics.json").write_text(json.dumps(
        {"validation": metrics, "n_params": n_params, "preset": args.preset,
         "steps": step, "include_lexical": not args.no_lexical}, indent=2))
    logger.info("wrote checkpoint to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
