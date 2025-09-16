#!/usr/bin/env python3
"""
Single entrypoint for the MCP-powered CLI.

- Ensures 'src' is importable.
- Defaults MCP_ROOT to the 'src' directory (project root for FS server).
- Delegates to app_cli_agent.cli_agent.main.main().
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path


def _prepare_paths() -> Path:
    """Return absolute path to ./src and add it to sys.path (front)."""
    repo_root = Path(__file__).resolve().parent
    src_dir = (repo_root / "src").resolve()
    if not src_dir.exists():
        raise SystemExit(f"Cannot find 'src' at: {src_dir}")
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return src_dir


def _ensure_defaults(src_dir: Path) -> None:
    """Set default environment values for the run."""
    os.environ.setdefault("MCP_ROOT", str(src_dir))


def main() -> None:
    """Import and run the async CLI main."""
    src_dir = _prepare_paths()
    _ensure_defaults(src_dir)

    try:
        # Your CLI orchestrator lives here.
        from app_cli_agent.cli_agent.main import (  # type: ignore
            main as cli_main,
        )
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Failed to import CLI. Ensure 'openai-agents' is installed.\n"
            "  pip install openai-agents httpx python-dotenv\n"
            f"Details: {exc}"
        )

    asyncio.run(cli_main())


if __name__ == "__main__":
    main()
