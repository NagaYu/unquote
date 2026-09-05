"""CLI contract: exit codes, stdin, flag placement, and the keep-BODY rule."""

from __future__ import annotations

import json

import pytest

from unquote.cli import main

MAIL = """Hi team,

Short body line.

Am 01.01.2024 um 10:00 schrieb Max Muster:
> zitierter Text
> noch mehr zitiert

-- 
Erika Beispiel
+1 555 0134
"""


@pytest.fixture
def mail_file(tmp_path):
    p = tmp_path / "mail.txt"
    p.write_text(MAIL, encoding="utf-8")
    return str(p)


def test_no_command_prints_help_and_exits_2(capsys):
    assert main([]) == 2
    assert "usage" in capsys.readouterr().out.lower()


def test_missing_file_exits_2(capsys):
    assert main(["clean", "/definitely/missing.txt"]) == 2


def test_clean_keeps_body_only(mail_file, capsys):
    assert main(["clean", mail_file]) == 0
    out = capsys.readouterr().out
    assert "Short body line." in out
    assert "zitierter Text" not in out
    assert "Erika Beispiel" not in out


def test_clean_keep_attribution(mail_file, capsys):
    assert main(["clean", mail_file, "--keep", "body,attribution"]) == 0
    out = capsys.readouterr().out
    assert "schrieb Max Muster" in out
    assert "zitierter Text" not in out


def test_keep_quote_still_keeps_body(mail_file, capsys):
    """`--keep quote` must not be a way to delete the body."""
    assert main(["clean", mail_file, "--keep", "quote"]) == 0
    out = capsys.readouterr().out
    assert "Short body line." in out


def test_flags_work_after_the_subcommand(mail_file, capsys):
    assert main(["tag", mail_file, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["lines"][0]["zone"] == "BODY"
    assert "backend" in payload


def test_flags_work_before_the_subcommand(mail_file, capsys):
    assert main(["--json", "tag", mail_file]) == 0
    assert json.loads(capsys.readouterr().out)["lines"]


def test_stdin(monkeypatch, capsys):
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO(MAIL))
    assert main(["clean", "-"]) == 0
    assert "Short body line." in capsys.readouterr().out


def test_savings_json(mail_file, capsys):
    assert main(["savings", mail_file, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["removed_tokens"] > 0
    assert 0 <= payload["reduction_rate"] <= 1
