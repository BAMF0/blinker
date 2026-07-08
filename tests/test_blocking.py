"""Tests for blocking-key generation (no network, pure functions)."""
from __future__ import annotations

from blinker.dedup.blocking import block_index, blocking_keys
from blinker.models.bug import Bug, BugSource, BugStatus


def _bug(bid: int, title: str, body: str | None = None, package: str | None = "foo") -> Bug:
    return Bug(
        id=bid,
        source=BugSource.LAUNCHPAD,
        source_id=str(bid),
        title=title,
        body=body,
        package=package,
        status=BugStatus.OPEN,
    )


def test_package_signature_key_when_title_has_tokens():
    keys = blocking_keys(_bug(1, "Crash on startup"))
    assert any(k.startswith("pkg:foo:sig:") for k in keys)
    # The bare package key is intentionally not emitted.
    assert "pkg:foo" not in keys


def test_prefix_key_from_title_tokens():
    # prefix: key is only emitted when there's no package.
    keys = blocking_keys(_bug(1, "Crash on startup with segfault", package=None))
    assert any(k.startswith("prefix:crash:startup") for k in keys)


def test_signature_key_same_for_rephrased_titles():
    # Two rephrasings of the same symptom, same first-4-token set.
    b1 = _bug(1, "Memory leak in daemon after long uptime")
    b2 = _bug(2, "Memory leak in daemon after long runtime")
    k1 = {k for k in blocking_keys(b1) if k.startswith("pkg:foo:sig:")}
    k2 = {k for k in blocking_keys(b2) if k.startswith("pkg:foo:sig:")}
    assert k1 & k2, f"no shared signature key: {k1} vs {k2}"


def test_traceback_key_present():
    body = "Traceback (most recent call last):\n  File \"x.py\", line 1"
    keys = blocking_keys(_bug(1, "Boom", body=body))
    assert any(k.startswith("trace:") for k in keys)


def test_block_index_groups_by_signature():
    bugs = [
        _bug(1, "Crash on startup", package="a"),
        _bug(2, "Crash on startup", package="a"),
        _bug(3, "Hang forever", package="a"),
    ]
    idx = block_index(bugs)
    # Same title -> same signature key groups 1 and 2.
    sig_keys = [k for k in idx if k.startswith("pkg:a:sig:")]
    assert len(sig_keys) == 2
    key_for_1_2 = next(k for k in sig_keys if set(idx[k]) == {1, 2})
    key_for_3 = next(k for k in sig_keys if set(idx[k]) == {3})
    assert key_for_1_2 != key_for_3


def test_stopwords_dropped():
    # prefix: key is only emitted when there's no package.
    keys = blocking_keys(_bug(1, "The crash of the daemon", package=None))
    # "the" and "of" should not appear as tokens in prefix keys.
    assert not any("the" in k for k in keys if k.startswith("prefix:"))
    assert not any("of" in k for k in keys if k.startswith("prefix:"))


def test_no_keys_for_too_short_title():
    # Title with only stopwords + 2-char token shouldn't yield any keys.
    # With a package, neither prefix: nor sig: keys are emitted.
    keys = blocking_keys(_bug(1, "the it"))
    assert not any(k.startswith("prefix:") for k in keys)
    assert not any(k.startswith("pkg:") for k in keys)
    # Without a package, prefix: would be tried but tokens are too short.
    keys_nopkg = blocking_keys(_bug(1, "the it", package=None))
    assert not any(k.startswith("prefix:") for k in keys_nopkg)


def test_prefix_key_not_emitted_for_packaged_bug():
    # prefix: key is only emitted when package is missing — emitting it for
    # packaged bugs causes O(n²) bucket explosions for packages where most
    # titles share the same first two tokens (e.g. ubuntu-release-upgrader).
    keys = blocking_keys(_bug(1, "Crash on startup with segfault", package="foo"))
    assert not any(k.startswith("prefix:") for k in keys)
    # The signature key should still be present.
    assert any(k.startswith("pkg:foo:sig:") for k in keys)


def test_version_token_kept_atomic():
    # "18.04" must be a single token, not split into "18" + "04".
    # prefix: key is only emitted when there's no package.
    keys = blocking_keys(_bug(1, "Crash on 18.04", package=None))
    prefix_keys = [k for k in keys if k.startswith("prefix:")]
    assert any("18.04" in k for k in prefix_keys)
    assert not any(k.endswith(":18") for k in prefix_keys)
    assert not any(k.endswith(":04") for k in prefix_keys)


def test_version_prefix_key():
    # Two version tokens at the start form the prefix key (no package).
    keys = blocking_keys(_bug(1, "18.04 to 20.04 upgrade fails", package=None))
    assert "prefix:18.04:20.04" in keys


def test_different_versions_different_signature():
    # Same symptom, different versions → different signature keys so
    # upgrade-path reports for different versions don't collide.
    b1 = _bug(1, "18.04 upgrade fails")
    b2 = _bug(2, "20.04 upgrade fails")
    sig_1 = {k for k in blocking_keys(b1) if k.startswith("pkg:foo:sig:")}
    sig_2 = {k for k in blocking_keys(b2) if k.startswith("pkg:foo:sig:")}
    assert sig_1 and sig_2
    assert sig_1.isdisjoint(sig_2), f"signatures should differ: {sig_1} vs {sig_2}"
