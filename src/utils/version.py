"""Version utilities module."""

import tomllib
from pathlib import Path

from src import __file__ as src_file

__all__ = ["get_pyproject_version"]


def get_pyproject_version() -> str:
    """Get the project's version from the pyproject.toml file.

    Returns:
        str: The project version or "unknown" if not found.
    """
    try:
        project_root = Path(src_file).resolve().parent.parent
        toml_file = project_root / "pyproject.toml"

        if not toml_file.exists() or not toml_file.is_file():
            return "unknown"

        with toml_file.open("rb") as f:
            toml_data = tomllib.load(f)

        project_data = toml_data.get("project") or {}
        if isinstance(project_data, dict) and "version" in project_data:
            return project_data["version"]
        return "unknown"
    except Exception:
        return "unknown"
