"""Baseline loading must degrade, not crash, on a malformed file.

``load_baseline`` documented "None if missing or malformed" but only caught
``json.JSONDecodeError`` and ``OSError``. A baseline that a merge mangled, a
hand-edit broke or a tool rewrote as non-UTF-8 crashed the whole run at
``diff_baseline`` time with ``UnicodeDecodeError`` or ``AttributeError``,
losing the report for every other fixture in the suite.
"""

from __future__ import annotations

import json
from pathlib import Path

from eval_bridge.baseline import diff_baseline, load_baseline, write_baseline


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_binary_garbage_returns_none(tmp_path: Path):
    p = tmp_path / "baseline.json"
    p.write_bytes(b"\xff\xfe\x00\x01not-utf8")
    assert load_baseline(p) is None


def test_truncated_json_returns_none(tmp_path: Path):
    p = tmp_path / "baseline.json"
    p.write_text('{"schema_version": 1, "snapshot": {"t-1": {"passed": tr', encoding="utf-8")
    assert load_baseline(p) is None


def test_snapshot_is_not_an_object_returns_none(tmp_path: Path):
    assert load_baseline(_write(tmp_path / "b.json", {"schema_version": 1, "snapshot": [1, 2]})) is None


def test_payload_is_not_an_object_returns_none(tmp_path: Path):
    assert load_baseline(_write(tmp_path / "b.json", [1, 2, 3])) is None


def test_snapshot_entry_is_not_an_object_returns_none(tmp_path: Path):
    """A string entry passed validation, then diff_baseline raised AttributeError."""
    p = _write(tmp_path / "b.json", {"schema_version": 1, "snapshot": {"t-1": "hello"}})
    assert load_baseline(p) is None


def test_numeric_snapshot_entry_returns_none(tmp_path: Path):
    p = _write(tmp_path / "b.json", {"schema_version": 1, "snapshot": {"t-1": 5}})
    assert load_baseline(p) is None


def test_diff_baseline_tolerates_non_object_entries():
    """Called directly with a hand-built dict, it must not raise."""
    before = {"t-1": "not-a-dict", "t-2": {"passed": True, "actual_output": "a"}}
    after = {"t-1": "also-not-a-dict", "t-2": {"passed": True, "actual_output": "b"}}
    diffs = diff_baseline(before, after)
    assert [d["kind"] for d in diffs] == ["silent_regression"]
    assert diffs[0]["trace_id"] == "t-2"


def test_well_formed_baseline_still_roundtrips(tmp_path: Path):
    data = {"t-001": {"trace_id": "t-001", "actual_output": "x", "passed": True}}
    p = tmp_path / "b.json"
    write_baseline(p, data)
    assert load_baseline(p) == data


def test_well_formed_detection_is_unchanged():
    before = {"t-1": {"trace_id": "t-1", "actual_output": "hello", "passed": True}}
    after = {"t-1": {"trace_id": "t-1", "actual_output": "hello!", "passed": True}}
    diffs = diff_baseline(before, after)
    assert len(diffs) == 1 and diffs[0]["kind"] == "silent_regression"


def test_regressed_and_removed_kinds_unchanged():
    before = {
        "t-1": {"passed": True, "actual_output": "a"},
        "t-2": {"passed": True, "actual_output": "b"},
    }
    after = {"t-1": {"passed": False, "actual_output": "a"}}
    kinds = {d["trace_id"]: d["kind"] for d in diff_baseline(before, after)}
    assert kinds == {"t-1": "regressed", "t-2": "removed"}
