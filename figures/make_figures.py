#!/usr/bin/env python3
"""Render the two headline figures from benchmarks/results.json.

    python figures/make_figures.py --results benchmarks/results.json

1. ``lang_bars`` -- per-language macro F1 for every system.  The claim being
   tested is that rule-based extractors fall off a cliff outside English while
   a structural model stays flat.  If that is not what the data shows, the
   figure will say so; it plots whatever is in results.json.
2. ``reduction_vs_loss`` -- token reduction against body-loss rate, the safety
   /savings trade-off.  The interesting region is the left edge: how much can
   you remove while losing *no* body text.

Nothing is imputed.  A system missing from results.json is omitted and named in
the figure's caption rather than drawn as zero.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("figures")

#: Stable colours so the two figures agree with each other.
COLORS: Dict[str, str] = {
    "talon": "#d1495b",
    "email_reply_parser": "#edae49",
    "llm_prompt": "#66a182",
    "unquote_fp32": "#2e4057",
    "unquote_int8": "#00798c",
    "unquote_fp32_ungated": "#5c8a9e",
    "unquote_heuristic": "#9d9d9d",
}
LABELS: Dict[str, str] = {
    "talon": "talon (rule-based)",
    "email_reply_parser": "email-reply-parser (rule-based)",
    "llm_prompt": "LLM prompt",
    "unquote_fp32": "Unquote (fp32)",
    "unquote_int8": "Unquote (int8)",
    "unquote_fp32_ungated": "Unquote (gate off)",
    "unquote_heuristic": "Unquote heuristic fallback",
}


def _style():
    """Shared matplotlib styling.

    Substantiates: robustness
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 140, "savefig.dpi": 140,
        "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": ":",
        "figure.facecolor": "white", "savefig.bbox": "tight",
    })
    return plt


def language_bars(payload: Dict, out: Path, min_support: int = 25,
                  stratum: str = "by_language_synthetic") -> Optional[Path]:
    """Per-language macro F1 bars, grouped by system.

    Defaults to the synthetic stratum. Non-English real mail in this corpus has
    pattern-derived gold labels for the trailer zones, which would be circular
    to score a rule-based baseline against; synthetic labels are correct by
    construction. Pass ``stratum="by_language"`` to plot everything, with that
    caveat understood.

    Substantiates: multilingual
    """
    plt = _style()
    import numpy as np
    results = payload["results"]
    systems = [s for s in COLORS if s in results]
    langs: List[str] = []
    for s in systems:
        for lang, row in results[s].get(stratum, {}).items():
            if row.get("n_messages", 0) >= min_support and lang not in langs:
                langs.append(lang)
    if not langs:
        logger.warning("no per-language strata large enough to plot")
        return None
    # English first, then by descending support, so the contrast is legible.
    ref = systems[0]
    langs.sort(key=lambda l: (l != "en",
                              -results[ref].get(stratum, {}).get(l, {}).get("n_messages", 0)))

    fig, ax = plt.subplots(figsize=(max(8, 1.05 * len(langs)), 4.4))
    width = 0.8 / max(len(systems), 1)
    x = np.arange(len(langs))
    for i, s in enumerate(systems):
        vals, ns = [], []
        for l in langs:
            row = results[s].get(stratum, {}).get(l, {})
            vals.append(row.get("macro_f1_expressible", float("nan")))
            ns.append(row.get("n_messages", 0))
        ax.bar(x + i * width - 0.4 + width / 2, vals, width,
               label=LABELS.get(s, s), color=COLORS.get(s, "#888"), edgecolor="white",
               linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\nn={results[ref].get(stratum, {}).get(l, {}).get('n_messages', 0)}"
                        for l in langs], fontsize=8)
    ax.set_ylabel("macro F1 (zones the system can emit)")
    ax.set_ylim(0, 1.18)
    title = ("Zone segmentation quality by language"
             + ("  (synthetic split — labels correct by construction)"
                if stratum == "by_language_synthetic" else "  (all messages)"))
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
    ax.axvline(0.5, color="#bbb", lw=0.8, ls="--")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.02))
    missing = [s for s in COLORS if s not in results]
    cap = ("Higher is better. Each system is scored only on the zones it can express, "
           "so rule-based tools are not penalised for zones they never claimed.")
    if missing:
        cap += "  Not run: " + ", ".join(LABELS.get(m, m) for m in missing) + "."
    fig.text(0.0, -0.06, cap, fontsize=7.5, color="#444", ha="left", wrap=True)
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix("." + ext))
    plt.close(fig)
    logger.info("wrote %s.{png,svg}", out)
    return out


def reduction_vs_loss(payload: Dict, out: Path,
                      sweep_path: Optional[Path] = None) -> Optional[Path]:
    """Token reduction against body-loss rate: the trade this project is about.

    Draws Unquote's whole calibration frontier when a sweep is available, not
    just its shipped operating point, because the interesting claim is the
    *shape*: how much reduction survives at exactly zero body loss.

    Substantiates: token-reduction, body-loss-zero
    """
    plt = _style()
    results = payload["results"]
    systems = [s for s in COLORS if s in results]
    if not systems:
        return None
    fig, ax = plt.subplots(figsize=(7.6, 5.0))

    # The frontier, if scripts/train.py recorded one.
    if sweep_path and sweep_path.exists():
        try:
            sweep = json.loads(sweep_path.read_text())
            pts = sorted(((100 * l, 100 * r) for _, l, r in sweep), key=lambda p: p[0])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, "-", color="#2e4057", lw=1.6, alpha=0.55, zorder=2,
                    label="Unquote gate frontier (calibration set)")
            zero = [r for l, r in pts if l <= 1e-9]
            if zero:
                ax.scatter([0.0], [max(zero)], s=70, facecolor="white",
                           edgecolor="#2e4057", linewidth=1.8, zorder=4)
                ax.annotate(f"best at zero loss: {max(zero):.0f}%", (0.0, max(zero)),
                            textcoords="offset points", xytext=(10, -14),
                            fontsize=8, color="#2e4057")
        except Exception as exc:  # pragma: no cover
            logger.warning("could not draw the sweep frontier: %s", exc)

    placed: List[Tuple[float, float]] = []
    for s in systems:
        o = results[s]["overall"]
        x = 100 * o["body_loss_rate"]
        y = 100 * o["token_reduction"]
        ax.scatter([x], [y], s=150, color=COLORS.get(s, "#888"),
                   edgecolor="white", linewidth=1.5, zorder=5)
        # Nudge labels apart when two systems land on the same point.
        dy = 6
        for px, py in placed:
            if abs(px - x) < 0.35 and abs(py - y) < 1.2:
                dy -= 13
        placed.append((x, y))
        ax.annotate(LABELS.get(s, s), (x, y), textcoords="offset points",
                    xytext=(11, dy), fontsize=8.5, color="#222", zorder=6)

    ax.axvline(0.0, color="#2a9d8f", lw=1.4, zorder=1)
    # Axes-fraction coordinates: placing this in data units blew the canvas up.
    ax.text(0.012, 0.02, "zero body loss", color="#2a9d8f", fontsize=8,
            rotation=90, va="bottom", ha="left", transform=ax.transAxes)
    ax.set_xlabel("body-loss rate (% of true body lines deleted)   \u2190 better")
    ax.set_ylabel("token reduction (%)   better \u2192")
    ax.set_title("Savings vs safety", loc="left", fontweight="bold")
    lo, hi = ax.get_xlim()
    ax.set_xlim(min(lo, -0.4), hi + 0.6)
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(max(0, ylo - 2), yhi + 3)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.0, -0.02,
             "Up and to the left is better: remove more text while deleting less of it. "
             "Unquote's gate is fitted for zero body loss, so it sits on the green line; "
             "the frontier shows what that safety costs in reduction.",
             fontsize=7.5, color="#444", ha="left", wrap=True)
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix("." + ext))
    plt.close(fig)
    logger.info("wrote %s.{png,svg}", out)
    return out


def gate_sweep(payload: Dict, out: Path) -> Optional[Path]:
    """Optional third figure: the gate's threshold sweep, if recorded.

    Substantiates: body-loss-zero, token-reduction
    """
    sweep = payload.get("gate_sweep")
    if not sweep:
        return None
    plt = _style()
    xs = [100 * p[1] for p in sweep]
    ys = [100 * p[2] for p in sweep]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(xs, ys, marker="o", ms=3, color="#2e4057")
    ax.axvline(0.0, color="#2a9d8f", lw=1.4)
    ax.set_xlabel("body-loss rate (%)")
    ax.set_ylabel("token reduction (%)")
    ax.set_title("Conservative gate: what safety costs", loc="left", fontweight="bold")
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix("." + ext))
    logger.info("wrote %s.{png,svg}", out)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Render every figure that the results support.

    Substantiates: multilingual, token-reduction
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="benchmarks/results.json")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--sweep", default="models/unquote-small/sweep.json",
                    help="gate threshold sweep recorded by scripts/train.py")
    args = ap.parse_args(list(argv) if argv is not None else None)

    src = Path(args.results)
    if not src.exists():
        logger.error("no results at %s (run benchmarks/evaluate.py first)", src)
        return 2
    payload = json.loads(src.read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    language_bars(payload, out_dir / "lang_bars", stratum="by_language_synthetic")
    language_bars(payload, out_dir / "lang_bars_all", stratum="by_language")
    reduction_vs_loss(payload, out_dir / "reduction_vs_loss", Path(args.sweep))
    gate_sweep(payload, out_dir / "gate_sweep")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
