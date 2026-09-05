#!/usr/bin/env python3
"""Export a trained checkpoint to ONNX (optionally int8) and push to the Hub.

    python scripts/export.py --model models/unquote-small --onnx --quantize dynamic-int8
    python scripts/export.py --model models/unquote-small --push my-org/unquote-small

On GGUF
-------
``--gguf`` is deliberately **not** implemented, and the script says so rather
than writing a file that does not work.  GGUF is llama.cpp's container, and
llama.cpp loads a fixed set of decoder-only LLM architectures.  Unquote is a
hierarchical *encoder* -- a line encoder feeding a document transformer with a
CRF head, plus an 88-dimensional hand-built feature vector per line -- which
llama.cpp has no graph for.  A ``.gguf`` file containing these tensors would be
loadable by nothing.  ONNX (int8-quantised) is the portable CPU format that
actually runs this model, so that is what we ship.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unquote.features import LineFeaturizer
from unquote.model import ModelConfig, build_model
from unquote.tokenization import ZoneTokenizer

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("export")


def export_onnx(model_dir: Path, opset: int = 17, max_lines: int = 64,
                max_tokens: int = 32) -> Path:
    """Trace the model to ONNX with dynamic batch and line axes.

    Substantiates: speed
    """
    import torch
    config = ModelConfig.from_dict(json.loads((model_dir / "config.json").read_text()))
    model = build_model(config)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()

    B, L, T = 1, max_lines, config.max_tokens_per_line
    dummy = (
        torch.zeros(B, L, T, dtype=torch.int64),
        torch.ones(B, L, T, dtype=torch.bool),
        torch.zeros(B, L, config.n_features, dtype=torch.float32),
        torch.ones(B, L, dtype=torch.bool),
    )
    # Export under its own name: a large model's weights go to a sibling
    # "<name>.data" file, and reusing "model.onnx" for both precisions leaves
    # the fp32 data file orphaned next to an int8 graph.
    out = model_dir / "model.fp32.onnx"
    torch.onnx.export(
        model, dummy, str(out),
        input_names=["token_ids", "token_mask", "features", "line_mask"],
        output_names=["emissions"],
        dynamic_axes={"token_ids": {0: "batch", 1: "lines"},
                      "token_mask": {0: "batch", 1: "lines"},
                      "features": {0: "batch", 1: "lines"},
                      "line_mask": {0: "batch", 1: "lines"},
                      "emissions": {0: "batch", 1: "lines"}},
        opset_version=opset, do_constant_folding=True,
    )
    logger.info("wrote %s (%.1f MB)", out, out.stat().st_size / 1e6)
    return out


def quantize_onnx(src: Path, mode: str = "dynamic-int8") -> Path:
    """Dynamically quantise the ONNX graph to int8.

    Dynamic quantisation is the right choice here: it needs no calibration set,
    and the weights (not the activations) dominate this model's memory traffic.

    Substantiates: speed
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic
    dst = src.with_name("model.int8.onnx")
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    logger.info("wrote %s (%.1f MB, was %.1f MB)", dst,
                dst.stat().st_size / 1e6, src.stat().st_size / 1e6)
    return dst


def verify(model_dir: Path, onnx_path: Path, n: int = 8) -> dict:
    """Check the ONNX graph agrees with torch, and time both.

    An export that silently diverges from the checkpoint would invalidate every
    number measured against it, so this runs by default.

    Substantiates: speed, robustness
    """
    import torch
    import onnxruntime as ort
    from unquote.compose import ThreadComposer

    config = ModelConfig.from_dict(json.loads((model_dir / "config.json").read_text()))
    model = build_model(config)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()
    tok = ZoneTokenizer.from_dir(model_dir, warn=False)
    feat = LineFeaturizer()
    emails = ThreadComposer().compose_many(n, seed=99)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    t_torch = t_onnx = 0.0
    for e in emails:
        lines = e.lines[: config.max_lines]
        ids, tmask = tok.encode_lines(lines, config.max_tokens_per_line)
        feats = feat.featurize(lines)
        ids = ids[None, ...]
        tmask = tmask[None, ...]
        feats = feats[None, ...]
        lmask = np.ones((1, len(lines)), dtype=bool)

        t0 = time.perf_counter()
        with torch.no_grad():
            ref = model(torch.from_numpy(ids), torch.from_numpy(tmask),
                        torch.from_numpy(feats), torch.from_numpy(lmask)).numpy()
        t_torch += time.perf_counter() - t0

        t0 = time.perf_counter()
        got = sess.run(None, {"token_ids": ids, "token_mask": tmask,
                              "features": feats, "line_mask": lmask})[0]
        t_onnx += time.perf_counter() - t0
        max_diff = max(max_diff, float(np.abs(ref - got).max()))
    return {"max_abs_diff": max_diff,
            "torch_ms_per_msg": round(t_torch / n * 1000, 2),
            "onnx_ms_per_msg": round(t_onnx / n * 1000, 2)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Export, verify and optionally push.

    Substantiates: speed
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/unquote-small")
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--quantize", choices=["dynamic-int8"], default=None)
    ap.add_argument("--gguf", action="store_true",
                    help="not supported; prints why and exits non-zero")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--push", default=None, help="Hugging Face model repo id")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.gguf:
        logger.error(
            "GGUF export is not supported and will not be faked.\n"
            "  GGUF is llama.cpp's container format and llama.cpp implements a fixed set\n"
            "  of decoder-only LLM architectures. Unquote is a hierarchical encoder\n"
            "  (per-line encoder -> document transformer -> CRF head) that also consumes\n"
            "  an 88-dimensional engineered feature vector per line. There is no llama.cpp\n"
            "  graph that would load these tensors, so a .gguf here would be a file no\n"
            "  runtime can execute.\n"
            "  Use --onnx --quantize dynamic-int8 for portable quantised CPU inference.")
        return 2

    model_dir = Path(args.model)
    if not (model_dir / "model.pt").exists():
        logger.error("no checkpoint at %s (run scripts/train.py first)", model_dir)
        return 2

    report = {}
    if args.onnx or args.quantize:
        onnx_path = export_onnx(model_dir, opset=args.opset)
        if not args.no_verify:
            report["fp32"] = verify(model_dir, onnx_path)
            logger.info("fp32 ONNX vs torch: max|diff|=%.2e  torch %.2f ms  onnx %.2f ms",
                        report["fp32"]["max_abs_diff"],
                        report["fp32"]["torch_ms_per_msg"],
                        report["fp32"]["onnx_ms_per_msg"])
            if report["fp32"]["max_abs_diff"] > 1e-3:
                logger.warning("ONNX output diverges from torch by %.2e -- investigate "
                               "before trusting any number measured on the export",
                               report["fp32"]["max_abs_diff"])
        if args.quantize:
            q = quantize_onnx(onnx_path, args.quantize)
            if not args.no_verify:
                report["int8"] = verify(model_dir, q)
                logger.info("int8 ONNX vs torch: max|diff|=%.2e  onnx %.2f ms/msg "
                            "(quantisation error is expected here; what matters is "
                            "whether benchmark metrics move)",
                            report["int8"]["max_abs_diff"],
                            report["int8"]["onnx_ms_per_msg"])
            shutil.copy(q, model_dir / "model.onnx")
            logger.info("installed the int8 graph as %s (loaded by "
                        "ZoneTagger.from_pretrained(backend='onnx'))",
                        model_dir / "model.onnx")
        (model_dir / "export_report.json").write_text(json.dumps(report, indent=2))

    if args.push:
        try:
            from huggingface_hub import HfApi
        except ImportError:
            logger.error("pip install huggingface_hub to push")
            return 2
        api = HfApi()
        api.create_repo(args.push, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(model_dir), repo_id=args.push, repo_type="model")
        logger.info("pushed to https://huggingface.co/%s", args.push)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
