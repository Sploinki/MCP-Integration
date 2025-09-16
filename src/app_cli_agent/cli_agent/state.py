from __future__ import annotations

from typing import List, Tuple


# Shared tool discovery state (optional convenience).
# You can import these from anywhere in the app if you prefer a
# central place to cache tool lists between steps.

DISCOVERED_FS_TOOLS: List[str] = []
DISCOVERED_LT_TOOLS: List[str] = []


def set_discovered(
    fs_tools: List[str],
    lt_tools: List[str],
) -> Tuple[List[str], List[str]]:
    """
    Overwrite the discovered tool lists.

    Returns:
        (fs_tools, lt_tools) so callers can chain assignment.
    """
    DISCOVERED_FS_TOOLS[:] = list(fs_tools or [])
    DISCOVERED_LT_TOOLS[:] = list(lt_tools or [])
    return DISCOVERED_FS_TOOLS, DISCOVERED_LT_TOOLS
