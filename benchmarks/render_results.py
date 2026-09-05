#!/usr/bin/env python3
"""Render results.json into the README, between the RESULTS markers.

    python benchmarks/render_results.py

The README must never quote a number by hand.  Every figure in it is written
here from ``benchmarks/results.json``, so the document cannot drift away from
the measurement that produced it.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("render_results")

BEGIN = "<!-- RESULTS:BEGIN -->"
END = "<!-- RESULTS:END -->"

LABELS: Dict[str, str] = {
    "talon": "talon *(rule-based standard)*",
    "email_reply_parser": "email-reply-parser *(rule-based)*",
    "llm_prompt": "LLM prompt *(the expensive workaround)*",
    "unquote_fp32": "**Unquote (fp32, gated)**",
    "unquote_fp32_ungated": "Unquote (fp32, gate off)",
    "unquote_int8": "**Unquote (int8 ONNX)**",
    "unquote_heuristic": "Unquote heuristic *(no weights — not the model)*",
}
ORDER = ["talon", "email_reply_parser", "llm_prompt",
         "unquote_fp32", "unquote_int8", "unquote_fp32_ungated", "unquote_heuristic"]


def overall_table(payload: Dict) -> List[str]:
    """Headline table: safety first, then savings, then speed.

    Substantiates: body-loss-zero, token-reduction, speed
    """
    res = payload["results"]
    rows = ["| System | body loss ↓ | msgs w/ loss | macro F1 ↑ | SIGNATURE F1 | "
            "token reduction | ms/msg |",
            "|---|---|---|---|---|---|---|"]
    for s in ORDER:
        if s not in res:
            continue
        o = res[s]["overall"]
        sig = o["per_zone_f1"].get("SIGNATURE", {})
        sig_txt = (f"{sig['f1']:.3f}" if sig.get("expressible", True)
                   else f"{sig.get('f1', 0):.3f} ⚠︎") if sig else "—"
        rows.append(
            f"| {LABELS.get(s, s)} | **{100 * o['body_loss_rate']:.3f}%** | "
            f"{o['messages_with_body_loss']}/{o['n_messages']} | "
            f"{o['macro_f1_expressible']:.3f} | {sig_txt} | "
            f"{100 * o['token_reduction']:.1f}% | {o['ms_per_message']:.2f} |")
    return rows


def language_table(payload: Dict, min_n: int = 25,
                   stratum: str = "by_language_synthetic") -> List[str]:
    """Macro F1 per language: the result that motivates the whole project.

    Defaults to the synthetic stratum, whose labels are correct by
    construction. Real non-English mail here has pattern-derived gold for the
    trailer zones, which would be circular against a rule-based baseline.

    Substantiates: multilingual
    """
    res = payload["results"]
    systems = [s for s in ORDER if s in res]
    if not systems:
        return []
    langs: List[str] = []
    for s in systems:
        for lang, row in res[s].get(stratum, {}).items():
            if row.get("n_messages", 0) >= min_n and lang not in langs:
                langs.append(lang)
    ref = systems[0]
    langs.sort(key=lambda l: (l != "en",
                              -res[ref].get(stratum, {}).get(l, {}).get("n_messages", 0)))
    if not langs:
        return []
    head = "| System | " + " | ".join(langs) + " |"
    sep = "|---" * (len(langs) + 1) + "|"
    rows = [head, sep]
    for s in systems:
        cells = []
        for l in langs:
            row = res[s].get(stratum, {}).get(l)
            cells.append(f"{row['macro_f1_expressible']:.3f}" if row else "—")
        rows.append(f"| {LABELS.get(s, s)} | " + " | ".join(cells) + " |")
    counts = []
    for l in langs:
        row = res[ref].get(stratum, {}).get(l, {})
        counts.append(str(row.get("n_messages", 0)))
    rows.append("| *messages* | " + " | ".join(counts) + " |")
    return rows


def english_vs_rest(payload: Dict, stratum: str = "by_language_synthetic") -> List[str]:
    """Quantify the English/non-English gap per system.

    Substantiates: multilingual
    """
    res = payload["results"]
    rows = ["| System | English macro F1 | non-English macro F1 | gap |",
            "|---|---|---|---|"]
    any_row = False
    for s in ORDER:
        if s not in res:
            continue
        by = res[s].get(stratum, {})
        en = by.get("en", {}).get("macro_f1_expressible")
        others = [(v.get("macro_f1_expressible"), v.get("n_messages", 0))
                  for k, v in by.items() if k != "en" and v.get("n_messages")]
        if en is None or not others:
            continue
        tot = sum(n for _, n in others)
        rest = sum(f * n for f, n in others) / tot if tot else 0.0
        rows.append(f"| {LABELS.get(s, s)} | {en:.3f} | {rest:.3f} | "
                    f"{'**' if en - rest > 0.1 else ''}{en - rest:+.3f}"
                    f"{'**' if en - rest > 0.1 else ''} |")
        any_row = True
    return rows if any_row else []


def robustness_table(payload: Dict) -> List[str]:
    """Clean vs damaged, per system.

    Substantiates: robustness
    """
    res = payload["results"]
    rows = ["| System | clean macro F1 | damaged macro F1 | drop | damaged body loss |",
            "|---|---|---|---|---|"]
    any_row = False
    for s in ORDER:
        if s not in res:
            continue
        by = res[s].get("by_damage", {})
        c, d = by.get("clean"), by.get("damaged")
        if not c or not d:
            continue
        rows.append(f"| {LABELS.get(s, s)} | {c['macro_f1_expressible']:.3f} | "
                    f"{d['macro_f1_expressible']:.3f} | "
                    f"{c['macro_f1_expressible'] - d['macro_f1_expressible']:+.3f} | "
                    f"{100 * d['body_loss_rate']:.3f}% |")
        any_row = True
    return rows if any_row else []


def realness_table(payload: Dict) -> List[str]:
    """Synthetic vs real, with the circularity caveat attached.

    Substantiates: multilingual, robustness
    """
    res = payload["results"]
    rows = ["| System | synthetic macro F1 | real macro F1 | real body loss |",
            "|---|---|---|---|"]
    any_row = False
    for s in ORDER:
        if s not in res:
            continue
        by = res[s].get("by_realness", {})
        syn, real = by.get("synthetic"), by.get("real")
        if not syn or not real:
            continue
        rows.append(f"| {LABELS.get(s, s)} | {syn['macro_f1_expressible']:.3f} | "
                    f"{real['macro_f1_expressible']:.3f} | "
                    f"{100 * real['body_loss_rate']:.3f}% |")
        any_row = True
    return rows if any_row else []


def build_block(payload: Dict) -> str:
    """Assemble the whole results section.

    Substantiates: multilingual, body-loss-zero, token-reduction, speed
    """
    n = payload.get("n_messages", "?")
    corpus = payload.get("corpus", "?")
    price = payload.get("price_model", "?")
    out: List[str] = []
    out.append(f"Measured on **{n:,} held-out messages** from `{corpus}` "
               f"(synthetic + real public-archive mail). Cost figures use "
               f"`{price}` input pricing.")
    out.append("")
    out.append("### Overall")
    out.append("")
    out += overall_table(payload)
    out.append("")
    out.append("`body loss` is the fraction of true `BODY` lines a system would "
               "delete — the number that decides whether a cleaner is safe to run "
               "unattended. Everything else is secondary to it.")

    lang = language_table(payload)
    if lang:
        out += ["", "### By language *(synthetic split)*", "", *lang, "",
                "Rule-based extractors are tuned on English rule tables; the "
                "structural model has no such centre of gravity.",
                "",
                "Plotted on the synthetic split on purpose: its labels are correct "
                "by construction, whereas non-English real mail in this corpus has "
                "pattern-derived gold for the trailer zones, which would be "
                "circular to score a rule-based baseline against. The all-messages "
                "version is `figures/lang_bars_all.png`."]

    gap = english_vs_rest(payload)
    if len(gap) > 2:
        out += ["", "### The English gap", "", *gap]

    rob = robustness_table(payload)
    if len(rob) > 2:
        out += ["", "### Under damage", "",
                "Hard-wrapping at 72 columns, destroyed and multiplied quote "
                "markers, HTML-to-text artefacts, mojibake, Unicode confusables.",
                "", *rob]

    real = realness_table(payload)
    if len(real) > 2:
        out += ["", "### Synthetic vs real mail", "", *real, "",
                "⚠︎ On real mail, `SIGNATURE`/`DISCLAIMER`/`ATTRIBUTION`/"
                "`MOBILE_FOOTER`/`AUTOREPLY`/`FORWARD_HEADER` gold labels are "
                "pattern-derived and therefore circular for rule-based "
                "comparison; `QUOTE`/`BODY` come from parent-message alignment "
                "and are not. See `DATA_PROTOCOL.md`."]

    status = payload.get("system_status", {})
    if status:
        out += ["", "<details><summary><b>Exactly what ran for each system</b>"
                    "</summary>", ""]
        for k in ORDER:
            if k in status:
                out.append(f"- **`{k}`** — {status[k]}")
        for k, v in status.items():
            if k not in ORDER:
                out.append(f"- **`{k}`** — {v}")
        out += ["", "</details>"]
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Inject the results block into the README.

    Substantiates: token-reduction
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="benchmarks/results.json")
    ap.add_argument("--readme", default="README.md")
    args = ap.parse_args(list(argv) if argv is not None else None)

    src = Path(args.results)
    if not src.exists():
        logger.error("no results at %s (run benchmarks/evaluate.py first)", src)
        return 2
    payload = json.loads(src.read_text())
    readme = Path(args.readme)
    text = readme.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        logger.error("README is missing the %s / %s markers", BEGIN, END)
        return 2
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(head + BEGIN + "\n" + build_block(payload) + "\n" + END + tail,
                      encoding="utf-8")
    logger.info("updated %s from %s", readme, src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
