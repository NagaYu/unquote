"""PII scrubbing must remove real contact details without breaking structure.

Substantiated claim: robustness.
"""

from __future__ import annotations

import re

from unquote.scrub import PIIScrubber, scrub_text

SAMPLE = """Jane, thanks - that fixed it on 3.11.2.

On Mon, Jan 1, 2024, Jane Q. Public <jane.public@acme-corp.co.uk> wrote:
> I pushed the fix. -- Jane

--
Dr. Jane Q. Public
Senior Engineer, Acme Systems
jane.public@acme-corp.co.uk
Tel: +44 20 7946 0958
1234 Elm Street, Springfield, 62704

Send list mail to debian-user@lists.debian.org instead.
See https://user:secret@internal.example/build for the log.
Kernel 6.1.0-18 built at 10:32:07 on 2024-01-15."""


def test_line_count_is_preserved():
    """Labels are attached to line indices, so scrubbing must not reflow."""
    out, _ = PIIScrubber().scrub_text(SAMPLE, names=["Jane Q. Public"])
    assert len(out.split("\n")) == len(SAMPLE.split("\n"))


def test_real_address_is_replaced_with_a_reserved_domain():
    out, stats = PIIScrubber().scrub_text(SAMPLE)
    assert "jane.public@acme-corp.co.uk" not in out
    assert stats.emails >= 1
    for addr in re.findall(r"[\w.+-]+@[\w.-]+", out):
        assert addr.endswith(("example.com", "example.org", "example.net")) \
            or "lists.debian.org" in addr


def test_author_name_is_removed_everywhere_it_appears():
    out, stats = PIIScrubber().scrub_text(SAMPLE, names=["Jane Q. Public"])
    assert "Jane" not in out and "Public" not in out
    assert stats.names >= 3  # body, attribution, quote, signature


def test_list_and_role_addresses_are_kept():
    out, _ = PIIScrubber().scrub_text(SAMPLE)
    assert "debian-user@lists.debian.org" in out


def test_url_credentials_stripped_but_host_kept():
    out, stats = PIIScrubber().scrub_text(SAMPLE)
    assert "secret" not in out
    assert "internal.example/build" in out
    assert stats.urls_with_userinfo == 1


def test_version_strings_and_timestamps_are_not_mangled():
    out, _ = PIIScrubber().scrub_text(SAMPLE)
    assert "3.11.2" in out and "6.1.0-18" in out and "10:32:07" in out


def test_mapping_is_stable_and_deterministic():
    s = PIIScrubber()
    a = s.fake_email("someone@corp.example")
    b = s.fake_email("someone@corp.example")
    assert a == b
    assert s.fake_email("other@corp.example") != a


def test_name_variants_handle_surname_comma_given():
    v = PIIScrubber().name_variants("Khaldi, Ahmed")
    assert "Khaldi" in v and "Ahmed" in v


def test_bot_suffixes_are_not_treated_as_names():
    """'(Jira)' is a product, not a person; replacing it would corrupt bodies."""
    v = PIIScrubber().name_variants("Weijie Guo (Jira)")
    assert "Jira" not in v
    assert "Weijie" in v and "Guo" in v


def test_module_level_helper():
    assert "@" in scrub_text("write to a@b.example")


# --- obfuscated addresses ----------------------------------------------------
# Public archives rewrite "a@b.com" as "a <at> b.com" to defeat scrapers. Those
# are still personal addresses; if we ignore them, the anti-scraping measure is
# the reason our corpus leaks them. Found in real GNU archive data.

import pytest


@pytest.mark.parametrize("text", [
    "Report forwarded to jparker <at> mailhost.com:",
    "Contact alice (at) example-corp dot com",
    "or bob AT foo DOT org.",
    "reach me at someone [at] company dot net",
])
def test_obfuscated_addresses_are_scrubbed(text):
    out, stats = PIIScrubber().scrub_text(text)
    assert out != text and stats.emails >= 1, f"missed obfuscated address in {text!r}"


def test_malformed_address_is_still_scrubbed():
    """Real archive data contains 'alex@.kestrel.dev'; a broken address is
    still an address."""
    out, stats = PIIScrubber().scrub_text("mail alex@.kestrel.dev now")
    assert "kestrel" not in out and stats.emails == 1


@pytest.mark.parametrize("text", [
    "  at org.apache.spark.sql.catalyst.analysis.UnitCaseStatement.apply(x.scala:42)",
    "  at java.base/java.util.Optional.orElseThrow(Optional.java:403)",
    "see the docs at example.org for details",
    "meet me at noon. Look at this.",
    "I looked at index.html and at style.css today.",
    "Patch at src/main.py fixes it.",
    "Ping me at work tomorrow.",
    "Kernel 6.1.0-18 built at 10:32:07 on 2024-01-15.",
])
def test_ordinary_prose_containing_at_is_untouched(text):
    """An early version rewrote 'meet me at noon. Look at this' into an address."""
    assert PIIScrubber().scrub_text(text)[0] == text


def test_generic_display_name_tokens_are_not_treated_as_names():
    """'Dev' from a 'Dev Team' display name once rewrote '.dev' inside domains."""
    s = PIIScrubber()
    assert "Dev" not in s.name_variants("Dev Team")
    out, _ = s.scrub_text("See https://foo.dev/bar", names=["Dev Team"])
    assert "foo.dev" in out


def test_addresses_are_scrubbed_before_names():
    """A name inside an address must not be rewritten into a broken address."""
    out, _ = PIIScrubber().scrub_text("Alex Kestrel <alex@kestrel.dev> wrote:",
                                      names=["Alex Kestrel"])
    assert "Kestrel" not in out and "kestrel.dev" not in out
    assert out.count("@") == 1
