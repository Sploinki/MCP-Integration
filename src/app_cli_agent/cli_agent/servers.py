from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

try:
    from agents.mcp import MCPServerStdio  # type: ignore
    from agents.mcp.server import MCPServerStdioParams  # type: ignore
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "Missing 'openai-agents'. Install:\n"
        "  pip install openai-agents\n"
        f"Details: {e}"
    )


def _resolve_npx() -> str:
    """Return a platform-appropriate npx command."""
    return "npx.cmd" if os.name == "nt" else "npx"


def _find_fs_binary(here: Path) -> Optional[str]:
    """Return a local filesystem server binary if present."""
    candidates = [
        here / "node_modules" / ".bin" / "mcp-server-filesystem.cmd",
        here / "node_modules" / ".bin" / "mcp-server-filesystem",
        here / "node_modules" / ".bin" / "server-filesystem.cmd",
        here / "node_modules" / ".bin" / "server-filesystem",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return str(p)
    return None


def make_fs_server(fs_root: Path, here: Path) -> MCPServerStdio:
    """
    Create the official filesystem server pointing at fs_root.

    Runs either a local node_modules binary or 'npx @mcp/server-filesystem'.
    """
    local_bin = _find_fs_binary(here)
    if local_bin:
        cmd = local_bin
        args = [str(fs_root)]
    else:
        cmd = _resolve_npx()
        args = ["-y", "@modelcontextprotocol/server-filesystem", str(fs_root)]

    params = MCPServerStdioParams(
        command=cmd,
        args=args,
        cwd=str(here),
        encoding="utf-8",
        encoding_error_handler="replace",
    )
    return MCPServerStdio(params=params, cache_tools_list=True)


def make_local_tools_server(
    script_path: Path, fs_root: Path
) -> MCPServerStdio:
    """
    Create the local FastMCP server using the given Python script.

    The server's working directory is set to the FS root so that local tools
    interpret relative paths the same way as the filesystem MCP server.
    """
    if not script_path.exists():
        raise FileNotFoundError(
            f"Tools server script not found: {script_path}"
        )

    py = sys.executable
    args = ["-u", str(script_path)]
    params = MCPServerStdioParams(
        command=py,
        args=args,
        cwd=str(fs_root),  # <-- important fix
        encoding="utf-8",
        encoding_error_handler="replace",
    )
    return MCPServerStdio(params=params, cache_tools_list=True)
