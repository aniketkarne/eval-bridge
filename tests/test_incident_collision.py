"""Incident IDs must never land on a fixture that is already on disk.

The counter file is a plain JSON blob: a merge can drop it, a .gitignore can
exclude it, a hand-edit can corrupt it. Whenever it under-reported, the next
ID collided with an existing fixture and ``capture --output-dir`` silently
overwrote a captured incident.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval_bridge.incident import COUNTER_FILE, IncidentIDError, next_incident_id


def test_id_skips_fixtures_already_on_disk(tmp_path: Path):
    (tmp_path / "pii-leak-001.json").write_text("{}")
    (tmp_path / "pii-leak-002.json").write_text("{}")
    assert next_incident_id(tmp_path, "pii-leak") == "pii-leak-003"


def test_id_skips_on_disk_when_counter_file_is_missing(tmp_path: Path):
    (tmp_path / "pii-leak-001.json").write_text("{}")
    assert not (tmp_path / COUNTER_FILE).exists()
    assert next_incident_id(tmp_path, "pii-leak") == "pii-leak-002"


def test_counter_ahead_of_disk_still_wins(tmp_path: Path):
    """A counter committed from another machine must not be walked backwards."""
    (tmp_path / "pii-leak-001.json").write_text("{}")
    (tmp_path / COUNTER_FILE).write_text(json.dumps({"pii-leak": 41}))
    assert next_incident_id(tmp_path, "pii-leak") == "pii-leak-042"


def test_float_counter_does_not_reset_and_collide(tmp_path: Path):
    """A float is not an int, so it was dropped and the ID restarted at 001."""
    (tmp_path / "pii-leak-001.json").write_text("{}")
    (tmp_path / COUNTER_FILE).write_text(json.dumps({"pii-leak": 1.0}))
    got = next_incident_id(tmp_path, "pii-leak")
    assert got != "pii-leak-001"
    assert got == "pii-leak-002"


def test_bool_counter_is_not_treated_as_one(tmp_path: Path):
    """bool subclasses int, so `{"pii-leak": true}` counted as 1 and skipped 001."""
    (tmp_path / COUNTER_FILE).write_text(json.dumps({"pii-leak": True}))
    assert next_incident_id(tmp_path, "pii-leak") == "pii-leak-001"


def test_missing_fixtures_dir_is_created(tmp_path: Path):
    target = tmp_path / "does-not-exist"
    assert next_incident_id(target, "pii-leak") == "pii-leak-001"
    assert target.is_dir()
    assert (target / COUNTER_FILE).exists()


def test_other_categories_on_disk_are_ignored(tmp_path: Path):
    (tmp_path / "tool-misuse-007.json").write_text("{}")
    assert next_incident_id(tmp_path, "pii-leak") == "pii-leak-001"


def test_yaml_fixtures_on_disk_are_counted(tmp_path: Path):
    (tmp_path / "pii-leak-004.yaml").write_text("trace_id: x")
    assert next_incident_id(tmp_path, "pii-leak") == "pii-leak-005"


def test_ids_stay_sequential_across_calls(tmp_path: Path):
    assert next_incident_id(tmp_path, "pii-leak") == "pii-leak-001"
    assert next_incident_id(tmp_path, "pii-leak") == "pii-leak-002"
    assert next_incident_id(tmp_path, "pii-leak") == "pii-leak-003"


def test_counter_file_is_persisted(tmp_path: Path):
    next_incident_id(tmp_path, "pii-leak")
    assert json.loads((tmp_path / COUNTER_FILE).read_text()) == {"pii-leak": 1}


def test_invalid_category_still_raises(tmp_path: Path):
    with pytest.raises(IncidentIDError):
        next_incident_id(tmp_path, "Bad Category")
