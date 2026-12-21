import os
from pathlib import Path

import pytest
import yaml

from ndsl.debug.config import get_debugger
from tests.debug import restore_debugger


def test_no_debugger_if_not_set() -> None:
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")

    os.environ["NDSL_DEBUG_CONFIG"] = ""
    assert get_debugger(force_reload=True) is None

    restore_debugger(old_value)


def test_warning_if_config_path_does_not_exist() -> None:
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")

    with pytest.warns(
        RuntimeWarning, match="NDSL_DEBUG_CONFIG set but path .* does not exist."
    ):
        os.environ["NDSL_DEBUG_CONFIG"] = "/inexistent/path/to/config"
        assert get_debugger(force_reload=True) is None

    restore_debugger(old_value)


def test_debugger_disabled_by_enabled_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `enabled: False` in the YAML config, get_debugger() returns None."""
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")
    config_path = tmp_path / "ndsl_debug_config.yaml"
    config_path.write_text(yaml.dump({"enabled": False}))

    with monkeypatch.context() as context:
        context.setenv("NDSL_DEBUG_CONFIG", str(config_path))
        assert get_debugger(force_reload=True) is None

    restore_debugger(old_value)


def test_debugger_enabled_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `enabled` is omitted, the debugger is active (defaults to True)."""
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")
    config_path = tmp_path / "ndsl_debug_config.yaml"
    config_path.write_text(yaml.dump({"save": {"save_all": True}}))

    with monkeypatch.context() as context:
        context.setenv("NDSL_DEBUG_CONFIG", str(config_path))
        debugger = get_debugger(force_reload=True)
        assert debugger is not None
        assert debugger.enabled is True

    restore_debugger(old_value)


def test_debugger_explicitly_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `enabled: True` is set explicitly, the debugger is active."""
    old_value = os.environ.get("NDSL_DEBUG_CONFIG")
    config_path = tmp_path / "ndsl_debug_config.yaml"
    config_path.write_text(yaml.dump({"enabled": True, "save": {"save_all": True}}))

    with monkeypatch.context() as context:
        context.setenv("NDSL_DEBUG_CONFIG", str(config_path))
        debugger = get_debugger(force_reload=True)
        assert debugger is not None
        assert debugger.enabled is True

    restore_debugger(old_value)
