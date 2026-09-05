#!/usr/bin/env python3
"""Compare Unquote against the rule-based standards, stratified every way that matters.

    python benchmarks/evaluate.py --limit 2000 --out benchmarks/results.json

Systems compared
----------------
``talon``               the de-facto standard (quotations + bruteforce signature)
``email_reply_parser``  the other widely used rule-based extractor
``llm_prompt``          a large model prompted to segment (the expensive workaround);
                        runs only from a response cache, otherwise recorded "not run"
``unquote_fp32``        our tagger, full precision
``unquote_int8``        our tagger, dynamically quantised ONNX
``unquote_heuristic``   our weight-free fallback -- reported separately and never
                        presented as the trained model

Metrics, per system and per stratum
-----------------------------------
line-level F1 per zone, macro F1, **body-loss rate** (the headline safety
number), token reduction, estimated cost saved, and milliseconds per message.

Honesty rules baked in
----------------------
* A system that cannot express a zone is scored on what it *does* emit; the
  ``expressible_zones`` field records the handicap explicitly instead of
  quietly counting every miss as an error.
* Real-data ``SIGNATURE``/``DISCLAIMER`` labels are pattern-derived (see
  DATA_PROTOCOL.md), so those rows are flagged ``circular: true`` and must not
  be quoted as evidence against a rule-based baseline. ``QUOTE``/``BODY`` on
  real data come from parent alignment and carry no such caveat.
* Nothing is imputed. A system that did not run is absent from the output, not
  zero.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unquote.labels import KEEP_BY_DEFAULT, NUM_ZONES, Zone
from unquote.savings import TokenSavingsReporter, count_tokens
from unquote.types import LabeledEmail, body_loss_rate

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("evaluate")

#: Zones each system is even capable of emitting.  Used to annotate results so
#: a rule-based tool is not silently blamed for a distinction it never claimed.
EXPRESSIBLE: Dict[str, List[str]] = {
    "talon": ["BODY", "QUOTE", "SIGNATURE"],
    "email_reply_parser": ["BODY", "QUOTE", "SIGNATURE"],
    "llm_prompt": [z.name for z in Zone],
    "unquote_fp32": [z.name for z in Zone],
    "unquote_fp32_ungated": [z.name for z in Zone],
    "unquote_int8": [z.name for z in Zone],
    "unquote_heuristic": [z.name for z in Zone],
}

#: Zones whose real-data gold labels are pattern-derived, hence circular to
#: score a rule-based system against.  See DATA_PROTOCOL.md section 3.
CIRCULAR_ON_REAL = {"SIGNATURE", "DISCLAIMER", "MOBILE_FOOTER",
                    "AUTOREPLY", "ATTRIBUTION", "FORWARD_HEADER"}


def load_split(path: Path, limit: Optional[int] = None) -> List[LabeledEmail]:
    """Load a JSONL split.

    Substantiates: robustness
    """
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            out.append(LabeledEmail.from_dict(json.loads(line)))
            if limit and len(out) >= limit:
                break
    return out


def prf(gold: Sequence[int], pred: Sequence[int], z: int) -> Tuple[float, float, float, int]:
    """Precision, recall, F1 and support for one zone.

    Substantiates: multilingual
    """
    tp = sum(1 for g, p in zip(gold, pred) if g == z and p == z)
    fp = sum(1 for g, p in zip(gold, pred) if g != z and p == z)
    fn = sum(1 for g, p in zip(gold, pred) if g == z and p != z)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1, tp + fn


def score(system: str, records: Sequence[Tuple[LabeledEmail, List[Zone], float]],
          tokenizer: str = "heuristic", price_model: str = "claude-sonnet-5") -> Dict:
    """Aggregate metrics for one system over one stratum.

    Substantiates: multilingual, body-loss-zero, token-reduction, speed
    """
    if not records:
        return {}
    gold_flat: List[int] = []
    pred_flat: List[int] = []
    losses: List[float] = []
    times: List[float] = []
    pairs: List[Tuple[str, str]] = []
    for email, pred, ms in records:
        n = min(len(email.labels), len(pred))
        gold_flat.extend(int(x) for x in email.labels[:n])
        pred_flat.extend(int(x) for x in pred[:n])
        losses.append(body_loss_rate(email.labels[:n], pred[:n]))
        times.append(ms)
        kept = "\n".join(t for t, l in zip(email.lines[:n], pred[:n])
                         if l in KEEP_BY_DEFAULT)
        pairs.append((email.text, kept))

    per_zone = {}
    f1s = []
    expressible = set(EXPRESSIBLE.get(system, [z.name for z in Zone]))
    for i in range(NUM_ZONES):
        name = Zone(i).name
        p, r, f, sup = prf(gold_flat, pred_flat, i)
        if sup == 0:
            continue
        per_zone[name] = {"precision": round(p, 4), "recall": round(r, 4),
                          "f1": round(f, 4), "support": sup,
                          "expressible": name in expressible}
        if name in expressible:
            f1s.append(f)

    reporter = TokenSavingsReporter(tokenizer=tokenizer, model=price_model)
    rep = reporter.report_corpus(pairs)
    return {
        "n_messages": len(records),
        "n_lines": len(gold_flat),
        "macro_f1_expressible": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "body_loss_rate": round(float(np.mean(losses)), 6),
        "body_loss_rate_max": round(float(np.max(losses)), 6),
        "messages_with_body_loss": int(sum(1 for l in losses if l > 0)),
        "token_reduction": round(rep.reduction_rate, 4),
        "tokens_removed": rep.removed_tokens,
        "cost_saved_usd": round(rep.cost_saved_usd, 6),
        "ms_per_message": round(float(statistics.median(times)), 3),
        "ms_per_message_mean": round(float(np.mean(times)), 3),
        "per_zone_f1": per_zone,
        "expressible_zones": sorted(expressible),
    }


def stratify(emails: Sequence[LabeledEmail]) -> Dict[str, Dict[str, List[int]]]:
    """Index message positions by language, client, source and damage.

    Substantiates: multilingual, robustness
    """
    out: Dict[str, Dict[str, List[int]]] = {
        "by_language": defaultdict(list),
        # Synthetic-only language strata. Non-English real mail in this corpus
        # is Debian-sourced and has no parent to align against, so its
        # ATTRIBUTION/SIGNATURE gold labels are pattern-derived -- circular for
        # a rule-based comparison. Synthetic labels are correct by
        # construction, which makes this the non-circular multilingual
        # evidence and therefore what the headline language figure plots.
        "by_language_synthetic": defaultdict(list),
        "by_client": defaultdict(list),
        "by_source": defaultdict(list), "by_damage": defaultdict(list),
        "by_realness": defaultdict(list),
    }
    for i, e in enumerate(emails):
        m = e.meta
        lang = str(m.get("language", "?"))
        out["by_language"][lang].append(i)
        if m.get("source") == "synthetic":
            out["by_language_synthetic"][lang].append(i)
        out["by_client"][str(m.get("client", "generic"))].append(i)
        out["by_source"][str(m.get("source", "?")).split("/")[0]].append(i)
        dmg = m.get("damage") or []
        out["by_damage"]["damaged" if dmg else "clean"].append(i)
        out["by_realness"]["synthetic" if m.get("source") == "synthetic" else "real"].append(i)
    return {k: dict(v) for k, v in out.items()}


def run_system(name: str, predict: Callable[[str], List[Zone]],
               emails: Sequence[LabeledEmail]) -> List[Tuple[LabeledEmail, List[Zone], float]]:
    """Run one system over the corpus, timing each message.

    Substantiates: speed
    """
    out = []
    errors = 0
    for e in emails:
        t0 = time.perf_counter()
        try:
            pred = predict(e.text)
        except Exception as exc:
            errors += 1
            if errors <= 3:
                logger.warning("%s failed on a message (%s); scoring it as all-BODY", name, exc)
            pred = [Zone.BODY] * len(e.lines)
        ms = (time.perf_counter() - t0) * 1000.0
        if len(pred) < len(e.lines):
            pred = list(pred) + [Zone.BODY] * (len(e.lines) - len(pred))
        out.append((e, list(pred[:len(e.lines)]), ms))
    if errors:
        logger.warning("%s: %d/%d messages raised and were scored as all-BODY",
                       name, errors, len(emails))
    return out


def build_systems(names: Sequence[str], model_path: Optional[str],
                  llm_cache: Optional[str]) -> Dict[str, Callable[[str], List[Zone]]]:
    """Instantiate the requested systems, skipping any that cannot run.

    A system that cannot be constructed is omitted from the results entirely --
    never recorded as a zero score.

    Substantiates: robustness
    """
    from unquote import baselines as B  # noqa: PLC0415
    systems: Dict[str, Callable[[str], List[Zone]]] = {}
    status: Dict[str, str] = {}
    objects: Dict[str, object] = {}

    B.install_talon_shims()
    if "talon" in names:
        try:
            t = B.TalonBaseline()
            systems["talon"] = t.predict
            objects["talon"] = t
            status["talon"] = t.notes
        except Exception as exc:
            status["talon"] = f"unavailable: {exc}"
    if "email_reply_parser" in names:
        try:
            e = B.EmailReplyParserBaseline()
            systems["email_reply_parser"] = e.predict
            objects["email_reply_parser"] = e
            status["email_reply_parser"] = "ok"
        except Exception as exc:
            status["email_reply_parser"] = f"unavailable: {exc}"
    if "llm_prompt" in names:
        try:
            l = B.LLMPromptBaseline(cache_path=llm_cache)
            l.predict("probe")
            systems["llm_prompt"] = l.predict
            status["llm_prompt"] = f"replaying cache {llm_cache}"
        except Exception as exc:
            status["llm_prompt"] = (f"NOT RUN: {exc}. Provide --llm-cache with cached "
                                    "responses to include this system.")

    from unquote.model import ZoneTagger  # noqa: PLC0415
    if "unquote_heuristic" in names:
        h = ZoneTagger.heuristic()
        systems["unquote_heuristic"] = lambda t: list(h.predict(t).labels)
        status["unquote_heuristic"] = "weight-free fallback (NOT the trained model)"
    if model_path and ("unquote_fp32" in names or "unquote_int8" in names):
        p = Path(model_path)
        if (p / "model.pt").exists() or (p / "model.onnx").exists():
            if "unquote_fp32" in names or "unquote_fp32_ungated" in names:
                m = ZoneTagger.from_pretrained(str(p), backend="torch")
                if m.backend.name != "heuristic":
                    if "unquote_fp32" in names:
                        systems["unquote_fp32"] = lambda t: list(m.predict(t).labels)
                        status["unquote_fp32"] = (
                            f"torch checkpoint {p}, WITH the fitted conservative gate "
                            f"(gate={'yes' if m.gate is not None else 'NONE FOUND'})")
                    if "unquote_fp32_ungated" in names:
                        # Same weights, gate disabled. Reported so that model
                        # quality and shipped-configuration safety are not
                        # confounded: the gate deliberately trades F1 for body
                        # safety, and comparing a gated system's F1 against an
                        # ungated one measures the gate, not the model.
                        ung = ZoneTagger(m.backend, gate=None, featurizer=m.featurizer)
                        systems["unquote_fp32_ungated"] = lambda t: list(ung.predict(t).labels)
                        status["unquote_fp32_ungated"] = (
                            f"torch checkpoint {p}, gate DISABLED (shows raw model "
                            f"quality; not the shipped configuration)")
                else:
                    status["unquote_fp32"] = "NOT RUN: checkpoint did not load"
            if "unquote_int8" in names and (p / "model.onnx").exists():
                q = ZoneTagger.from_pretrained(str(p), backend="onnx")
                if q.backend.name == "onnx":
                    systems["unquote_int8"] = lambda t: list(q.predict(t).labels)
                    status["unquote_int8"] = f"onnx graph {p}/model.onnx"
                else:
                    status["unquote_int8"] = "NOT RUN: onnx session failed"
            elif "unquote_int8" in names:
                status["unquote_int8"] = ("NOT RUN: no model.onnx "
                                          "(run scripts/export.py --onnx --quantize)")
        else:
            status["unquote_fp32"] = f"NOT RUN: no checkpoint at {p}"
    for k, v in status.items():
        logger.info("%-20s %s", k, v)
    return systems, status, objects


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the benchmark and write results.json.

    Substantiates: multilingual, body-loss-zero, token-reduction, speed
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/test.jsonl")
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--model", default="models/unquote-small")
    ap.add_argument("--llm-cache", default=None)
    ap.add_argument("--systems", default="talon,email_reply_parser,llm_prompt,"
                                         "unquote_fp32,unquote_fp32_ungated,"
                                         "unquote_int8,unquote_heuristic")
    ap.add_argument("--out", default="benchmarks/results.json")
    ap.add_argument("--price-model", default="claude-sonnet-5")
    ap.add_argument("--tokenizer", default="heuristic")
    ap.add_argument("--min-stratum", type=int, default=25,
                    help="omit strata smaller than this instead of reporting noise")
    args = ap.parse_args(list(argv) if argv is not None else None)

    path = Path(args.data)
    if not path.exists():
        logger.error("no corpus at %s (run scripts/build_dataset.py)", path)
        return 2
    emails = load_split(path, args.limit)
    logger.info("scoring %d messages from %s", len(emails), path)

    names = [s.strip() for s in args.systems.split(",") if s.strip()]
    systems, status, objects = build_systems(names, args.model, args.llm_cache)
    if not systems:
        logger.error("no systems could be constructed")
        return 2

    strata = stratify(emails)
    results: Dict[str, Dict] = {}
    for name, fn in systems.items():
        logger.info("running %s ...", name)
        recs = run_system(name, fn, emails)
        entry = {"overall": score(name, recs, args.tokenizer, args.price_model)}
        for sname, groups in strata.items():
            entry[sname] = {}
            for key, idxs in sorted(groups.items()):
                if len(idxs) < args.min_stratum:
                    continue
                sub = [recs[i] for i in idxs]
                s = score(name, sub, args.tokenizer, args.price_model)
                # Flag the rows whose gold labels are pattern-derived on real mail.
                if sname == "by_realness" and key == "real":
                    s["circular_zones"] = sorted(CIRCULAR_ON_REAL)
                entry[sname][key] = s
        # Surface any internal failures the baseline swallowed. A library that
        # crashes on 1% of messages and silently returns all-BODY looks safer
        # than it is, so the count belongs in the published status, not a log.
        obj = objects.get(name)
        n_err = int(getattr(obj, "n_errors", 0) or 0)
        if n_err:
            status[name] = (status.get(name, "") +
                            f" | RAISED on {n_err}/{len(recs)} messages "
                            f"({n_err / len(recs):.1%}); those were scored as all-BODY, "
                            f"which costs it reduction but not body loss")
            logger.warning("%s raised internally on %d/%d messages", name, n_err, len(recs))
        results[name] = entry
        o = entry["overall"]
        logger.info("  %-20s macroF1=%.3f body_loss=%.4f reduction=%.1f%% %.1f ms/msg",
                    name, o["macro_f1_expressible"], o["body_loss_rate"],
                    100 * o["token_reduction"], o["ms_per_message"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "corpus": str(path), "n_messages": len(emails),
        "price_model": args.price_model, "tokenizer": args.tokenizer,
        "system_status": status,
        "expressible_zones": EXPRESSIBLE,
        "notes": {
            "body_loss_rate": "fraction of gold BODY lines the system would delete; "
                              "the headline safety metric, lower is better",
            "macro_f1_expressible": "macro F1 over zones the system can actually emit",
            "real_data_caveat": "On real mail, SIGNATURE/DISCLAIMER/ATTRIBUTION/"
                                "MOBILE_FOOTER/AUTOREPLY/FORWARD_HEADER gold labels are "
                                "pattern-derived (DATA_PROTOCOL.md S3) and are therefore "
                                "circular for rule-based comparison. QUOTE/BODY on real "
                                "mail come from parent-message alignment and are not.",
        },
        "results": results,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
