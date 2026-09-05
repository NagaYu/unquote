#!/usr/bin/env python3
"""Gradio Space for Unquote.

Paste an email, see every line colour-coded by zone, see what it would cost to
send with and without the quoted history, and see the same message through
talon side by side.

Every example below is **synthetic**.  The demo never ships a real person's
message, and the model card explains why.
"""

from __future__ import annotations

import html
import logging
import os
from typing import Dict, List, Optional, Tuple

from unquote.labels import ZONE_COLORS, Zone, parse_keep_spec
from unquote.savings import MODEL_PRICES, PRICES_AS_OF, TokenSavingsReporter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app")

MODEL_DIR = os.environ.get("UNQUOTE_MODEL", "models/unquote-small")

EXAMPLES: Dict[str, str] = {
    "German reply (Thunderbird)": """Hallo zusammen,

danke fuer den Patch. Ich habe ihn auf dem Release-Branch getestet und der
Fehler tritt nur unter hoher Last auf.

Am 01.01.2024 um 10:00 schrieb Max Muster:
> Ich habe das Problem reproduziert.
> Der Stacktrace zeigt auf die Socket-Timeout-Aenderung.
>> Das war schon vorher so, siehe Ticket 4711.

-- 
Erika Beispiel
Senior Engineer, Northwind Systems
+1 555 0134

Diese E-Mail ist vertraulich und ausschliesslich fuer den Empfaenger bestimmt.
Sollten Sie diese Nachricht irrtuemlich erhalten haben, loeschen Sie sie bitte.""",

    "Japanese inline reply (mobile)": """田中です。コメントします。

2024年1月1日(月) 10:00 山田花子さんは書きました:
> ビルドが失敗します。ログを添付します。
こちらでは再現しませんでした。使用しているコンパイラのバージョンを教えてください。

> リリースを止めるべきでしょうか。
いいえ、その必要はないと思います。明日までに修正版を送ります。

iPhoneから送信""",

    "Outlook top-post (English)": """Thanks — that matches what we saw in staging.

I'll open a ticket and link the build log.

-----Original Message-----
From: Avery Lindqvist <avery.lindqvist@example.com>
Sent: Monday, January 1, 2024 10:00 AM
To: Release Team <release@example.org>
Subject: Re: build failure on the release branch

> The nightly build failed again on the release branch.
> It looks like the socket timeout change from last week.

Regards,
Parker Glasswell
Blue Harbour Labs | +1 555 0177

This email and any attachments are confidential and intended solely for the
addressee. If you are not the intended recipient, please notify the sender.""",

    "Auto-reply with quoted original": """Automatic reply: Out of office

I am currently out of the office and will not have access to email until
Monday. For urgent build issues please contact the release team.

On Mon, Jan 1, 2024 at 10:00 AM Casey Norbury <casey.norbury@example.org> wrote:
> Could you review the patch before the freeze?
> It only touches the retry path.""",
}


def _tagger(model_dir: str = MODEL_DIR):
    """Load the best available tagger, falling back to the heuristic.

    Substantiates: robustness
    """
    from unquote.model import ZoneTagger  # noqa: PLC0415
    from pathlib import Path
    p = Path(model_dir)
    if (p / "model.pt").exists() or (p / "model.onnx").exists():
        return ZoneTagger.from_pretrained(model_dir)
    logger.warning("no checkpoint at %s; using the heuristic fallback", model_dir)
    return ZoneTagger.heuristic()


_TAGGER = None


def get_tagger():
    """Memoised tagger.

    Substantiates: speed
    """
    global _TAGGER
    if _TAGGER is None:
        _TAGGER = _tagger()
    return _TAGGER


def render_zones(lines: List[str], labels: List[Zone],
                 confidence: Optional[List[float]] = None) -> str:
    """Colour-code each line by zone as HTML.

    Substantiates: multilingual
    """
    rows = []
    for i, (text, zone) in enumerate(zip(lines, labels)):
        color = ZONE_COLORS.get(zone, "#333")
        conf = f"{confidence[i]:.2f}" if confidence else ""
        rows.append(
            f'<div style="display:flex;gap:.6rem;font-family:ui-monospace,Menlo,monospace;'
            f'font-size:12.5px;line-height:1.5">'
            f'<span style="flex:0 0 8.5rem;color:{color};font-weight:600">{zone.name}</span>'
            f'<span style="flex:0 0 2.6rem;color:#999">{conf}</span>'
            f'<span style="white-space:pre-wrap;color:{color}">'
            f'{html.escape(text) or "&nbsp;"}</span></div>')
    legend = " ".join(
        f'<span style="color:{ZONE_COLORS[z]};font-weight:600;margin-right:.8rem">'
        f'&#9632; {z.name}</span>' for z in Zone)
    return (f'<div style="margin-bottom:.7rem;font-size:11px">{legend}</div>'
            + "".join(rows))


def talon_comparison(text: str) -> str:
    """Run talon on the same message and describe the difference.

    Substantiates: multilingual
    """
    try:
        from unquote import baselines as B  # noqa: PLC0415
        B.install_talon_shims()
        t = B.TalonBaseline()
        labels = t.predict(text)
        lines = get_tagger().featurizer.split_lines(text)
        kept = [l for l, z in zip(lines, labels) if z == Zone.BODY]
        note = html.escape(t.notes[:400])
        body = html.escape("\n".join(kept)) or "(talon kept nothing)"
        return (f'<div style="font-size:12px"><b>talon output</b>'
                f'<pre style="white-space:pre-wrap;background:#f6f8fa;padding:.6rem;'
                f'border-radius:6px">{body}</pre>'
                f'<details><summary style="cursor:pointer;color:#666">'
                f'what exactly ran</summary>'
                f'<div style="color:#666;font-size:11px;margin-top:.4rem">{note}…</div>'
                f'</details></div>')
    except Exception as exc:  # pragma: no cover
        return f'<div style="color:#a40e26">talon unavailable: {html.escape(str(exc))}</div>'


def analyze(text: str, keep_spec: str, price_model: str, threshold: float):
    """Tag, price and compare one message.

    Substantiates: multilingual, token-reduction, body-loss-zero
    """
    if not text or not text.strip():
        return "<i>Paste an email above.</i>", "", "", ""
    tagger = get_tagger()
    if threshold and threshold > 0:
        from unquote.calibrate import ConservativeGate, GateConfig  # noqa: PLC0415
        tagger.gate = ConservativeGate(GateConfig(thresholds={},
                                                  default_threshold=float(threshold)))
    pred = tagger.predict(text)
    lines = tagger.featurizer.split_lines(text)
    keep = parse_keep_spec(keep_spec)
    cleaned = "\n".join(t for t, z in zip(lines, pred.labels) if z in keep)

    zones_html = render_zones(lines, list(pred.labels), pred.confidence)
    reporter = TokenSavingsReporter(model=price_model)
    rep = reporter.report(text, cleaned)
    savings = (
        f"| | |\n|---|---|\n"
        f"| backend | `{pred.meta.get('backend')}` |\n"
        f"| original tokens | {rep.original_tokens:,} |\n"
        f"| kept tokens | {rep.kept_tokens:,} |\n"
        f"| **removed** | **{rep.removed_tokens:,} ({rep.reduction_rate:.1%})** |\n"
        f"| saved on this message | ${rep.cost_saved_usd:.6f} |\n"
        f"| saved per 1,000 like it | ${rep.cost_saved_usd * 1000:.2f} |\n"
        f"| saved per 1,000,000 | ${rep.cost_saved_usd * 1_000_000:,.0f} |\n\n"
        f"<sub>{price_model} input price, as of {PRICES_AS_OF}. Token counts are a "
        f"script-aware estimate (±11% vs a real tokenizer). Input tokens only; "
        f"ignores caching.</sub>")
    return zones_html, cleaned, savings, talon_comparison(text)


def build_demo():
    """Construct the Gradio Blocks app.

    Substantiates: token-reduction
    """
    import gradio as gr  # noqa: PLC0415

    with gr.Blocks(title="Unquote — email zone segmentation",
                   theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Unquote\n"
            "**Email zone segmentation that never deletes your body text.**\n\n"
            "Every line is tagged as one of eight zones. Removal is gated by a "
            "calibrated confidence threshold, so an uncertain line stays `BODY`. "
            "Leftover quoted text is an accepted outcome of that trade — "
            "Unquote does not claim a perfect split, it claims it will not eat your prose.\n\n"
            "*All examples are synthetic. No real person's mail is shipped with this demo.*")
        with gr.Row():
            with gr.Column(scale=3):
                inp = gr.Textbox(label="Email", lines=18,
                                 value=EXAMPLES["German reply (Thunderbird)"])
                gr.Examples(examples=[[v] for v in EXAMPLES.values()], inputs=[inp],
                            label="Synthetic examples")
            with gr.Column(scale=2):
                keep = gr.Textbox(label="Keep zones", value="body",
                                  info="BODY is always kept, whatever you type here.")
                price = gr.Dropdown(label="Price model",
                                    choices=sorted(MODEL_PRICES), value="claude-sonnet-5")
                thr = gr.Slider(label="Removal confidence threshold", minimum=0.0,
                                maximum=0.999, value=0.0, step=0.01,
                                info="0 = use the checkpoint's calibrated gate. "
                                     "Higher removes less and is safer.")
                run = gr.Button("Segment", variant="primary")
                savings = gr.Markdown()
        with gr.Row():
            zones = gr.HTML(label="Zones")
        with gr.Row():
            with gr.Column():
                cleaned = gr.Textbox(label="Unquote output", lines=12)
            with gr.Column():
                talon = gr.HTML(label="talon")
        run.click(analyze, [inp, keep, price, thr], [zones, cleaned, savings, talon])
        demo.load(analyze, [inp, keep, price, thr], [zones, cleaned, savings, talon])
    return demo


if __name__ == "__main__":
    build_demo().launch()
