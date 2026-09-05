"""The shipped surfaces must actually run: demo, scripts, docs.

Substantiated claims: robustness, token-reduction.
"""

from __future__ import annotations

import importlib
import json
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


# --- Gradio app --------------------------------------------------------------

def test_app_analyzes_every_example():
    """Each demo example must segment without error and remove something."""
    app = importlib.import_module("app")
    assert app.EXAMPLES, "the demo ships no examples"
    for name, text in app.EXAMPLES.items():
        zones, cleaned, savings, talon = app.analyze(text, "body", "claude-sonnet-5", 0.0)
        assert "<div" in zones, f"{name}: no zone markup"
        assert "removed" in savings, f"{name}: no savings block"
        assert len(cleaned) < len(text), f"{name}: nothing was removed"


def test_app_examples_are_synthetic():
    """No real person's contact details may ship in the demo."""
    app = importlib.import_module("app")
    email_re = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
    for name, text in app.EXAMPLES.items():
        for addr in email_re.findall(text):
            assert addr.endswith(("example.com", "example.org", "example.net")), \
                f"{name} contains a non-reserved address: {addr}"
        for m in re.findall(r"\+\d[\d\s().-]{6,}", text):
            assert "555" in m, f"{name} contains a non-fictional phone number: {m!r}"


def test_app_empty_input_is_handled():
    app = importlib.import_module("app")
    zones, cleaned, savings, talon = app.analyze("", "body", "claude-sonnet-5", 0.0)
    assert "Paste an email" in zones


# --- scripts -----------------------------------------------------------------

SCRIPTS = ["build_dataset", "train", "train_tokenizer", "export"]


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_has_a_help_screen(name):
    """Every script must be runnable and self-describing."""
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / f"{name}.py"), "--help"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    assert "usage:" in r.stdout


@pytest.mark.parametrize("name", ["evaluate", "render_results"])
def test_benchmark_scripts_have_a_help_screen(name):
    r = subprocess.run([sys.executable, str(ROOT / "benchmarks" / f"{name}.py"), "--help"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]


def test_figures_script_has_a_help_screen():
    r = subprocess.run([sys.executable, str(ROOT / "figures" / "make_figures.py"), "--help"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]


def test_gguf_export_refuses_and_explains():
    """We would rather fail loudly than emit a file no runtime can load."""
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "export.py"), "--gguf"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 2
    assert "GGUF" in r.stderr and "llama.cpp" in r.stderr


def test_enron_is_denied_by_name():
    """The deny-list must be enforced, not documented."""
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_dataset.py"),
                        "--extra-source", "/data/enron_mail_20150507", "--synthetic", "1"],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 2
    assert "refusing source" in r.stderr


# --- documentation -----------------------------------------------------------

def test_readme_has_hf_card_frontmatter():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    front = text.split("---")[1]
    for key in ("license:", "language:", "tags:", "pipeline_tag:"):
        assert key in front, f"README frontmatter is missing {key}"


def test_readme_has_the_zone_diagram_and_result_markers():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "```mermaid" in text
    assert "<!-- RESULTS:BEGIN -->" in text and "<!-- RESULTS:END -->" in text


def test_readme_states_the_limits_of_the_guarantee():
    """The README must not claim an impossibility proof it does not have."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "does not promise a perfect split" in text.lower() or \
           "not promise a perfect split" in text.lower()
    assert "confidently" in text.lower(), \
        "README must acknowledge that a confidence gate cannot stop a confidently " \
        "wrong prediction"


def test_data_protocol_documents_the_circularity():
    text = (ROOT / "DATA_PROTOCOL.md").read_text(encoding="utf-8")
    assert "circular" in text.lower()
    assert "Enron" in text
