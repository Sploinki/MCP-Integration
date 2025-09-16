# src/config/config.py
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from agents import Agent as AgentsAgent
from agents.mcp import MCPServerStdio
from agents.mcp.server import MCPServerStdioParams

load_dotenv()


def get_openai_key() -> str:
    """
    Return OPENAI_API_KEY or raise a helpful error.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment")
    return api_key


def _resolve_npx_cmd() -> str:
    """
    Return platform-appropriate 'npx' command name.
    """
    return "npx.cmd" if os.name == "nt" else "npx"


def _local_fs_bin(here: Optional[Path] = None) -> Optional[str]:
    """
    If a local filesystem-server binary exists in node_modules, return it.
    """
    here = (here or Path(__file__).resolve().parent)
    candidates: List[Path] = [
        here / "node_modules" / ".bin" / "mcp-server-filesystem.cmd",
        here / "node_modules" / ".bin" / "mcp-server-filesystem",
        here / "node_modules" / ".bin" / "server-filesystem.cmd",
        here / "node_modules" / ".bin" / "server-filesystem",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return str(path)
    return None


def create_filesystem_server() -> MCPServerStdio:
    """
    Start the official filesystem MCP server over stdio.

    Uses a local node_modules binary when available; otherwise uses npx.
    The project root is this file's parent directory.
    """
    here = Path(__file__).resolve().parent
    root = str(here)

    local_bin = _local_fs_bin(here)
    if local_bin:
        command = local_bin
        args: List[str] = [root]
    else:
        command = _resolve_npx_cmd()
        args = ["-y", "@modelcontextprotocol/server-filesystem", root]

    params = MCPServerStdioParams(
        command=command,
        args=args,
        cwd=str(here),
        encoding="utf-8",
        encoding_error_handler="replace",
    )
    return MCPServerStdio(params=params, cache_tools_list=True)


def create_agent_with_mcp() -> AgentsAgent:
    """
    Create an Agent wired to the filesystem MCP server.
    """
    fs = create_filesystem_server()
    agent = AgentsAgent(
        name="FileSystemAgent",
        instructions=(
            "You can use MCP filesystem tools. Be helpful and explain what "
            "you are doing."
        ),
        mcp_servers=[fs],
    )
    return agent


if __name__ == "__main__":
    try:
        key = get_openai_key()
        print(f"✅ OpenAI key loaded: {key[:8]}...{key[-4:]}")
        print("✅ MCP config ready")
    except Exception as exc:
        print(f"❌ Configuration error: {exc}")
