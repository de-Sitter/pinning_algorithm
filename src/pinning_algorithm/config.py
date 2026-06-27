from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_workflow_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML workflow configuration."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping at top level of {config_path}.")
    return payload


def require_keys(mapping: dict[str, Any], keys: list[str], *, context: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ValueError(f"{context} is missing required keys: {', '.join(missing)}.")

