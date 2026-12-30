
"""Sub-workspace manager for ``lollms_code`` — thin shim.

The real implementation moved to :mod:`lollms_client.drone_workspace` so that
*lollms-shell*, *lollms-bot* and *lollms-forge* can share it too. This module
keeps the historical import path working (``from
lollms_client.apps.lollms_code.sub_workspace import SubWorkspaceManager``) and
defaults to the ``lollms_code`` drone, whose files now live under the unified
``<workspace>/.lollms/lollms_code/`` root.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

from lollms_client.drone_workspace import SubWorkspaceManager as _BaseSubWorkspaceManager


class SubWorkspaceManager(_BaseSubWorkspaceManager):
    """``SubWorkspaceManager`` bound to the ``lollms_code`` drone by default."""

    def __init__(self, workspace_path: Union[str, Path]):
        super().__init__(workspace_path, drone="lollms_code")


__all__ = ["SubWorkspaceManager"]
