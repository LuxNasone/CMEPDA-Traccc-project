"""Tests of the cache of the analysis (cache.py)."""

import os
import pickle

import cache as ch


def test_digest_ignores_the_order_of_the_keys():
    assert ch.digest({"a": 1, "b": [1, 2]}) == ch.digest({"b": [1, 2], "a": 1})
    assert ch.digest({"a": 1}) != ch.digest({"a": 2})


def test_fingerprint_follows_the_files(tmp_path):
    """A new, removed or rewritten file changes the fingerprint; others do not."""
    (tmp_path / "event1.csv").write_text("x\n1\n")
    first = ch.fingerprint(tmp_path, "event*.csv")
    (tmp_path / "other.txt").write_text("not matched")
    assert ch.fingerprint(tmp_path, "event*.csv") == first
    (tmp_path / "event2.csv").write_text("x\n2\n")
    second = ch.fingerprint(tmp_path, "event*.csv")
    assert second != first
    stat = (tmp_path / "event1.csv").stat()
    os.utime(tmp_path / "event1.csv", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert ch.fingerprint(tmp_path, "event*.csv") != second


def test_fingerprint_of_a_missing_folder(tmp_path):
    assert ch.fingerprint(tmp_path / "nowhere") == ch.digest([])


def test_source_hash_follows_the_code():
    def f():
        return 1

    def g():
        return 2

    assert ch.source_hash(f) == ch.source_hash(f) != ch.source_hash(g)


def test_cache_computes_once_per_key(tmp_path):
    """The value is computed on the first call and on a change of key only."""
    calls = []
    store = ch.Cache(tmp_path)

    def compute():
        calls.append(1)
        return {"value": len(calls)}

    assert store.get("a/b", "k1", compute) == {"value": 1}
    assert store.get("a/b", "k1", compute) == {"value": 1}
    assert store.get("a/b", "k2", compute) == {"value": 2}
    assert len(calls) == 2
    assert store.is_fresh("a/b", "k2") and not store.is_fresh("a/b", "k1")


def test_disabled_cache_recomputes_but_stores(tmp_path):
    """A disabled cache never answers, but what it stores can be read back."""
    ch.Cache(tmp_path).store("x", "k", 1)
    disabled = ch.Cache(tmp_path, enabled=False)
    assert disabled.load("x", "k") is None
    assert disabled.read("x", "k") == 1


def test_unpicklable_value_is_not_stored(tmp_path):
    store = ch.Cache(tmp_path)
    assert not store.store("f", "k", lambda: None)
    assert not store.path("f").exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_corrupted_file_is_a_miss(tmp_path):
    store = ch.Cache(tmp_path)
    store.path("x").write_bytes(b"not a pickle")
    assert store.load("x", "k") is None
    store.path("x").write_bytes(pickle.dumps({"format": -1, "key": "k"}))
    assert store.load("x", "k") is None
