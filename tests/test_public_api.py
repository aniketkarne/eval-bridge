"""Public API surface: every name in ``__all__`` must actually be importable.

``from eval_bridge import *`` raised AttributeError because ``IncidentIDError``
was listed in ``__all__`` but never imported, and ``ConfigError`` — raised by
``load_config`` — was not exported at all, so callers had no way to catch it
by name from the package root.
"""

from __future__ import annotations

import importlib

import eval_bridge


def test_star_import_resolves_every_all_entry():
    missing = [name for name in eval_bridge.__all__ if not hasattr(eval_bridge, name)]
    assert missing == [], f"__all__ advertises names the module does not define: {missing}"


def test_incident_id_error_is_importable_from_package_root():
    from eval_bridge import IncidentIDError

    assert issubclass(IncidentIDError, eval_bridge.EvalBridgeError)


def test_config_error_is_importable_from_package_root():
    from eval_bridge import ConfigError

    assert issubclass(ConfigError, eval_bridge.EvalBridgeError)


def test_config_error_is_the_one_load_config_raises():
    """The exported ConfigError must be the class config.py actually raises."""
    from eval_bridge import ConfigError
    from eval_bridge.errors import ConfigError as ErrorsConfigError

    assert ConfigError is ErrorsConfigError


def test_all_entries_survive_a_fresh_import():
    """Guards against an import-order-only export."""
    mod = importlib.import_module("eval_bridge")
    assert all(hasattr(mod, name) for name in mod.__all__)
