"""Command-line interface.

    unquote clean mail.txt --keep body,attribution
    unquote tag mail.txt --json
    unquote savings mail.txt --model claude-sonnet-5
    unquote bench --systems talon,unquote
    unquote serve

``clean`` is the workhorse: it prints the message with removable zones
stripped.  ``--keep`` always keeps ``BODY`` no matter what the caller passes,
which is where the "never delete body text" promise is enforced at the
interface boundary rather than left to the model.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from .labels import ZONE_COLORS, Zone, parse_keep_spec
from .types import LabeledEmail

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_USAGE = 2

#: 8-bit terminal colours per zone, mirroring ZONE_COLORS for the web UI.
_ANSI = {
    Zone.BODY: "\033[0m",
    Zone.QUOTE: "\033[90m",
    Zone.ATTRIBUTION: "\033[35m",
    Zone.SIGNATURE: "\033[33m",
    Zone.DISCLAIMER: "\033[31m",
    Zone.MOBILE_FOOTER: "\033[38;5;208m",
    Zone.AUTOREPLY: "\033[36m",
    Zone.FORWARD_HEADER: "\033[34m",
}
_RESET = "\033[0m"


def _read_input(path: str) -> str:
    """Read a message from a file, or from stdin when ``path`` is ``-``.

    Substantiates: robustness
    """
    if path == "-":
        return sys.stdin.read()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no such file: {path}")
    return p.read_text(encoding="utf-8", errors="replace")


def _load_tagger(args):
    """Build a ZoneTagger from the global flags.

    Substantiates: robustness
    """
    from .model import ZoneTagger  # noqa: PLC0415
    if args.model:
        tagger = ZoneTagger.from_pretrained(args.model, backend=args.backend)
    else:
        tagger = ZoneTagger.heuristic()
    if args.threshold is not None:
        from .calibrate import ConservativeGate, GateConfig  # noqa: PLC0415
        tagger.gate = ConservativeGate(GateConfig(thresholds={},
                                                  default_threshold=args.threshold))
    return tagger


def _use_color(args) -> bool:
    """Colour only when attached to a TTY and not disabled.

    Substantiates: robustness
    """
    if args.no_color or os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def cmd_clean(args) -> int:
    """Print the message with removable zones stripped.

    Substantiates: body-loss-zero, token-reduction
    """
    text = _read_input(args.path)
    keep = parse_keep_spec(args.keep)
    tagger = _load_tagger(args)
    tagged = tagger.tag(text)
    out = tagged.render(keep=keep)
    if args.json:
        print(json.dumps({"cleaned": out, "kept_zones": sorted(z.name for z in keep),
                          "backend": tagged.meta.get("backend")}, ensure_ascii=False))
    else:
        print(out)
    return EXIT_OK


def cmd_tag(args) -> int:
    """Show every line with its zone, coloured or as JSON.

    Substantiates: multilingual, structure
    """
    text = _read_input(args.path)
    tagger = _load_tagger(args)
    pred = tagger.predict(text)
    lines = tagger.featurizer.split_lines(text)
    if args.json:
        print(json.dumps({
            "backend": pred.meta.get("backend"),
            "lines": [{"i": i, "zone": z.name, "confidence": round(c, 4), "text": t}
                      for i, (t, z, c) in enumerate(zip(lines, pred.labels, pred.confidence))],
            "gated": pred.gated,
        }, ensure_ascii=False, indent=2))
        return EXIT_OK
    color = _use_color(args)
    width = max((len(z.name) for z in Zone), default=14)
    gated = set(pred.gated or ())
    raw = pred.raw_labels or pred.labels
    for i, (t, z, c) in enumerate(zip(lines, pred.labels, pred.confidence)):
        if i in gated:
            # After gating, `confidence` is P(final label) -- i.e. P(BODY) --
            # so a rescued line legitimately shows a low number. Name the label
            # the model wanted, or "BODY 0.00" reads as a bug rather than as
            # "kept despite the model being sure it was a signature".
            note = f"rescued from {Zone(raw[i]).name}"
            prefix = f"{z.name:<{width}} {c:4.2f} {note:<26} | "
        else:
            prefix = f"{z.name:<{width}} {c:4.2f} {'':<26} | "
        if color:
            print(f"{_ANSI.get(z, '')}{prefix}{t}{_RESET}")
        else:
            print(prefix + t)
    if gated:
        print(f"\n{len(gated)} line(s) were rescued to BODY by the conservative "
              f"gate: the model wanted to remove them but was below its "
              f"per-zone threshold. The number shown is P(BODY) for the kept "
              f"label, so it is low by construction on a rescued line.",
              file=sys.stderr)
    return EXIT_OK


def cmd_savings(args) -> int:
    """Report tokens and cost removed for one message or a directory of them.

    Substantiates: token-reduction
    """
    from .savings import TokenSavingsReporter  # noqa: PLC0415
    tagger = _load_tagger(args)
    keep = parse_keep_spec(args.keep)
    paths: List[str]
    p = Path(args.path)
    if args.path != "-" and p.is_dir():
        paths = [str(x) for x in sorted(p.rglob("*")) if x.is_file()]
    else:
        paths = [args.path]
    pairs = []
    for path in paths:
        try:
            text = _read_input(path)
        except Exception as exc:
            logger.warning("skipping %s (%s)", path, exc)
            continue
        pairs.append((text, tagger.tag(text).render(keep=keep)))
    if not pairs:
        print("no readable input", file=sys.stderr)
        return EXIT_USAGE
    reporter = TokenSavingsReporter(tokenizer=args.tokenizer, model=args.price_model,
                                    price_per_mtok_usd=args.price)
    report = reporter.report_corpus(pairs)
    if args.json:
        print(json.dumps({
            "model": report.model, "tokenizer": report.tokenizer,
            "n_messages": report.n_messages,
            "original_tokens": report.original_tokens,
            "kept_tokens": report.kept_tokens,
            "removed_tokens": report.removed_tokens,
            "reduction_rate": round(report.reduction_rate, 6),
            "cost_saved_usd": round(report.cost_saved_usd, 8),
        }, ensure_ascii=False, indent=2))
    else:
        print(reporter.format_report(report))
        print()
        print(reporter.compare_models(report))
    return EXIT_OK


def cmd_bench(args) -> int:
    """Run the benchmark harness (see benchmarks/evaluate.py).

    Substantiates: multilingual, body-loss-zero, speed
    """
    try:
        from benchmarks.evaluate import main as bench_main  # noqa: PLC0415
    except Exception as exc:
        print(f"benchmark harness unavailable: {exc}", file=sys.stderr)
        print("run it directly:  python benchmarks/evaluate.py --help", file=sys.stderr)
        return EXIT_USAGE
    argv = []
    if args.systems:
        argv += ["--systems", args.systems]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    return int(bench_main(argv) or EXIT_OK)


def cmd_serve(args) -> int:
    """Launch the Gradio demo.

    Substantiates: token-reduction
    """
    try:
        import app  # noqa: PLC0415
    except Exception as exc:
        print(f"cannot import app.py: {exc}", file=sys.stderr)
        return EXIT_USAGE
    app.build_demo().launch(server_port=args.port, share=False)
    return EXIT_OK


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser.

    Substantiates: robustness
    """
    # Global flags live on a parent parser attached to BOTH the top-level
    # parser and every subparser, so `unquote tag mail.txt --json` works as
    # well as `unquote --json tag mail.txt`.  SUPPRESS keeps an unspecified
    # copy from clobbering a value given on the other side.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default=argparse.SUPPRESS,
                        help="checkpoint directory or Hub id (default: heuristic backend)")
    common.add_argument("--backend", default=argparse.SUPPRESS,
                        choices=["auto", "torch", "onnx", "heuristic"])
    common.add_argument("--threshold", type=float, default=argparse.SUPPRESS,
                        help="minimum confidence required to REMOVE a line (higher = safer)")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="machine-readable output")
    common.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS)
    common.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS)

    p = argparse.ArgumentParser(
        prog="unquote", parents=[common],
        description="Email zone segmentation that never deletes body text.")

    sub = p.add_subparsers(dest="command")

    c = sub.add_parser("clean", parents=[common], help="strip quoted history and boilerplate")
    c.add_argument("path", help="message file, or - for stdin")
    c.add_argument("--keep", default="body",
                   help="comma-separated zones to keep; BODY is always kept")
    c.set_defaults(func=cmd_clean)

    t = sub.add_parser("tag", parents=[common], help="show the zone of every line")
    t.add_argument("path")
    t.set_defaults(func=cmd_tag)

    s = sub.add_parser("savings", parents=[common], help="estimate tokens and cost removed")
    s.add_argument("path", help="message file, directory, or - for stdin")
    s.add_argument("--keep", default="body")
    s.add_argument("--tokenizer", default="heuristic",
                   help="heuristic | tiktoken | hf:<id>")
    s.add_argument("--price-model", default="claude-sonnet-5",
                   help="model whose input price to use")
    s.add_argument("--price", type=float, default=None,
                   help="USD per 1M input tokens, overriding the built-in table")
    s.set_defaults(func=cmd_savings)

    b = sub.add_parser("bench", parents=[common], help="run the comparison benchmark")
    b.add_argument("--systems", default=None)
    b.add_argument("--limit", type=int, default=None)
    b.set_defaults(func=cmd_bench)

    v = sub.add_parser("serve", parents=[common], help="launch the Gradio demo")
    v.add_argument("--port", type=int, default=7860)
    v.set_defaults(func=cmd_serve)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point.  Returns 0 on success, 2 on usage error.

    Substantiates: body-loss-zero, token-reduction
    """
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    for name, default in (("model", os.environ.get("UNQUOTE_MODEL")),
                          ("backend", "auto"), ("threshold", None),
                          ("json", False), ("no_color", False), ("verbose", False)):
        if not hasattr(args, name):
            setattr(args, name, default)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    if not getattr(args, "command", None):
        parser.print_help()
        return EXIT_USAGE
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    except BrokenPipeError:  # pragma: no cover - piping into head
        return EXIT_OK
    except KeyboardInterrupt:  # pragma: no cover
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
