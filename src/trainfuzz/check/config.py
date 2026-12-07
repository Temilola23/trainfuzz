"""Load and parse trainfuzz check configuration from files."""

import os
from pathlib import Path
from typing import Any


def load_pyproject_config(project_root: str | None = None) -> dict[str, Any]:
    """Load [tool.trainfuzz.check] from pyproject.toml."""
    if project_root is None:
        project_root = os.getcwd()

    pyproject_path = Path(project_root) / "pyproject.toml"
    if not pyproject_path.exists():
        return {}

    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore
        except ImportError:
            return {}

    try:
        with open(pyproject_path, "rb") as f:
            data = tomllib.load(f)
            return data.get("tool", {}).get("trainfuzz", {}).get("check", {})
    except Exception:
        return {}


def load_toml_config(config_path: str) -> dict[str, Any]:
    """Load configuration from a TOML file."""
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore
        except ImportError as e:
            raise ValueError(f"tomli not installed; cannot load TOML config {config_path}") from e

    try:
        with open(config_path, "rb") as f:
            return tomllib.load(f)
    except Exception as e:
        raise ValueError(f"Failed to load config from {config_path}: {e}") from e


def merge_config(cli_args: dict[str, Any], file_config: dict[str, Any]) -> dict[str, Any]:
    """Merge CLI args (higher priority) with file config."""
    result = dict(file_config)
    for key, value in cli_args.items():
        if value is not None:
            result[key] = value
    return result
