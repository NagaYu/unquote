# Ablation: what happens if you never train on real mail

Two checkpoints, same architecture (`preset=small`, 31.1M params), same
tokenizer, same damage layers. The only difference is what was in the training
set.

| trained on | macro F1 (synthetic) | macro F1 (real) | body loss (real, ungated) |
|---|---|---|---|
| synthetic threads only | **0.982** | **0.321** | 0.550 |
| synthetic + real (thread-disjoint) | 0.96 (mixed val) | **0.961** (mixed val) | 0.011 |

The synthetic-only model learned the generator, not the task. It scored 0.982 on
data drawn from the same composer and collapsed to 0.321 on real
mailing-list mail — patch diffs, build logs, deep nesting and signature
conventions the composer does not reproduce.

## Why that also broke the safety gate

The conservative gate rescues low-confidence removals back to `BODY`. It cannot
rescue a model that is *confidently* wrong. With 55% ungated body loss on real
mail, fitting the gate for zero body loss drove every threshold to 1.0 — that
is, "remove nothing" — and yielded **1.15% token reduction**. A safety mechanism
faced with an unreliable model can only refuse to act.

With real mail in training, the same fitting procedure lands at per-zone
thresholds (QUOTE 0.999, SIGNATURE 0.9999, DISCLAIMER 0.52, AUTOREPLY 0.0) and
delivers **zero body loss at 47.4% token reduction** on 1,500 held-out
calibration messages.

## The design conclusion

Withholding real data from training does not make an evaluation honest; it makes
the artefact useless. What protects the evaluation is **thread-disjoint
splitting** plus body-level deduplication — a reply quotes its parent almost
verbatim, so whole threads are assigned to one split and no split can contain
another's answer (`tests/test_splits.py`).

This checkpoint is kept because it is the evidence for that decision, not
because it is useful.
