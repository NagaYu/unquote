"""Every public API must declare which project claim it substantiates.

The project makes four load-bearing claims (multilingual performance, zero body
loss, token reduction, speed) plus two supporting ones (robustness, structure).
A claim nobody can trace to code is marketing.  This test makes the mapping
mechanical: if you add a public function, you must say what it is for.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "unquote"

VALID_CLAIMS = {
    "multilingual", "body-loss-zero", "token-reduction",
    "speed", "robustness", "structure",
}

#: Modules exempt because they are pure data/enum declarations.
EXEMPT_MODULES: set = set()

#: Names exempt: dataclass plumbing and private helpers.
EXEMPT_NAMES = {
    "__post_init__", "__len__", "__getattr__", "__dir__", "__init__",
    "__enter__", "__exit__", "__repr__", "__eq__", "__hash__", "__call__",
}


def _public_defs(path: pathlib.Path):
    """Yield (qualname, node) for every public function/class in a module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                yield node.name, node
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("_"):
                continue
            yield node.name, node
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if sub.name.startswith("_") and sub.name not in EXEMPT_NAMES:
                        continue
                    if sub.name in EXEMPT_NAMES:
                        continue
                    yield f"{node.name}.{sub.name}", sub


def _module_files():
    return sorted(p for p in PKG.glob("*.py")
                  if p.stem not in EXEMPT_MODULES and p.stem != "__init__")


@pytest.mark.parametrize("path", _module_files(), ids=lambda p: p.stem)
def test_module_has_docstring(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    doc = ast.get_docstring(tree)
    assert doc and len(doc.strip()) > 40, f"{path.name} needs a real module docstring"


@pytest.mark.parametrize("path", _module_files(), ids=lambda p: p.stem)
def test_public_api_declares_a_claim(path):
    """Each public definition's docstring must contain 'Substantiates: <claim>'."""
    missing = []
    bad_claim = []
    for qualname, node in _public_defs(path):
        doc = ast.get_docstring(node) or ""
        if "Substantiates:" not in doc:
            missing.append(qualname)
            continue
        line = next(l for l in doc.splitlines() if "Substantiates:" in l)
        claims = [c.strip() for c in line.split("Substantiates:", 1)[1].split(",")]
        for c in claims:
            if c and c not in VALID_CLAIMS:
                bad_claim.append(f"{qualname}: {c!r}")
    assert not missing, f"{path.name}: no 'Substantiates:' line on: {missing}"
    assert not bad_claim, f"{path.name}: unknown claim(s): {bad_claim}"


def test_every_claim_is_substantiated_somewhere():
    """No claim may be advertised without at least one implementation behind it."""
    seen = set()
    for path in _module_files():
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            if "Substantiates:" in line:
                for c in line.split("Substantiates:", 1)[1].split(","):
                    c = c.strip().rstrip(".")
                    if c in VALID_CLAIMS:
                        seen.add(c)
    assert VALID_CLAIMS <= seen, f"claims with no code behind them: {VALID_CLAIMS - seen}"
