#!/usr/bin/env python3
"""Workspace and toolkit path resolution for the ml-collider skill.

The toolkit always uses assets/TEMPLATE.yaml.

Workspace resolution order:

1. ``$ML_COLLIDER_PROJECT`` environment variable (set automatically by the
   generated notebook, and also honored by every CLI here).
2. The current working directory (run CLI commands from your workspace root).
"""

from __future__ import annotations

import os
from pathlib import Path

TOOLKIT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = TOOLKIT_ROOT / "scripts"
ASSETS_DIR = TOOLKIT_ROOT / "assets"


TEMPLATE_CARD = ASSETS_DIR / "TEMPLATE.yaml"


def workspace_root() -> Path:
    """Return the resolved analysis workspace root."""
    override = os.environ.get("ML_COLLIDER_PROJECT") or os.environ.get("HEP_BDT_PROJECT")
    if override:
        return Path(override).expanduser().resolve()
    return Path.cwd().resolve()


def workspace_for_config(config_path: Path) -> Path:
    """Derive the workspace root from an analysis-card path.

    When the card follows the ``<workspace>/analysis_cards/<name>.yaml``
    convention, the workspace is unambiguous regardless of the current working
    directory. Otherwise fall back to ``workspace_root()``.
    """
    config_path = Path(config_path).expanduser().resolve()
    if config_path.parent.name == "analysis_cards":
        return config_path.parents[1].resolve()
    return workspace_root()