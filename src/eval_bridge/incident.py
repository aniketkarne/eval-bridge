"""Stable, human-scannable IDs for incident fixtures."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .errors import EvalBridgeError

COUNTER_FILE = Path(".eval-bridge-counter")


class IncidentIDError(EvalBridgeError):
    """Raised when an incident ID cannot be generated (e.g. invalid category)."""


# Hyphen-separated lowercase words; length 2..32. Examples: pii-leak,
# tool-misuse, hallucination, wrong-tool, format-error, generic.
_CATEGORY_RE = re.compile(r"^[a-z][a-z0-9-]{1,31}$")

# A fixture file already on disk: `<category>-<NNN>.<ext>`.
_ID_FILE_RE = re.compile(r"^(?P<category>[a-z][a-z0-9-]{1,31})-(?P<n>\d{3,})\.")


def _load_counter(fixtures_dir: Path) -> dict[str, int]:
    """Read the on-disk counter; missing or malformed -> empty."""
    counter_path = fixtures_dir / COUNTER_FILE
    if not counter_path.exists():
        return {}
    try:
        data = json.loads(counter_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in data.items():
        # bool is a subclass of int; `{"pii-leak": true}` must not count as 1.
        if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            out[k] = v
    return out


def _highest_on_disk(fixtures_dir: Path, category: str) -> int:
    """Highest NNN already used by a `<category>-NNN.*` file in *fixtures_dir*.

    The counter file is the source of truth, but it is a plain JSON blob a
    merge can drop, a .gitignore can exclude and a hand-edit can corrupt. When
    it under-reports, the next ID lands on an existing fixture and the caller
    silently overwrites a captured incident.
    """
    if not fixtures_dir.is_dir():
        return 0
    highest = 0
    for path in fixtures_dir.iterdir():
        m = _ID_FILE_RE.match(path.name)
        if not m or m.group("category") != category:
            continue
        highest = max(highest, int(m.group("n")))
    return highest


def _save_counter(fixtures_dir: Path, counter: dict[str, int]) -> None:
    counter_path = fixtures_dir / COUNTER_FILE
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    counter_path.write_text(
        json.dumps(counter, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def next_incident_id(fixtures_dir: Path, category: str) -> str:
    """Increment and persist the counter for *category*; return the new ID.

    The counter file `.eval-bridge-counter` lives in the fixtures directory
    and is committed to git so IDs are stable across machines. The returned ID
    is also guaranteed not to collide with a `<category>-NNN.*` file already
    in *fixtures_dir*, so a lost or stale counter cannot overwrite a captured
    incident. *fixtures_dir* is created if missing.
    """
    if not _CATEGORY_RE.match(category):
        raise IncidentIDError(
            f"invalid category {category!r}: must match {_CATEGORY_RE.pattern}",
            context={"category": category},
        )
    counter = _load_counter(fixtures_dir)
    n = max(counter.get(category, 0), _highest_on_disk(fixtures_dir, category)) + 1
    counter[category] = n
    _save_counter(fixtures_dir, counter)
    return f"{category}-{n:03d}"


__all__ = ["COUNTER_FILE", "IncidentIDError", "next_incident_id"]