from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import List, Tuple

from .servers import make_fs_server, make_local_tools_server
from .discovery import discover_tools_with_retry
from .intents import parse_natural_language_intent
from .executor import execute_parsed_intent
from .formatting import format_response_content

try:
    from dotenv import load_dotenv  # type: ignore
except Exception:
    load_dotenv = None  # type: ignore


TOOLS_CANDIDATES: List[Tuple[str, str]] = [
    ("fast_mcp_tools.py", "FastMCP tools server"),
    ("fast_mcp_tools_optimized.py", "FastMCP tools server (optimized)"),
]


def _locate_roots_and_script() -> Tuple[Path, Path, Path]:
    """
    Return (fs_root, this_dir, tools_script).

    - fs_root: repo 'src' directory.
    - this_dir: this package directory.
    - tools_script: chosen local tools server script path.
    """
    this_dir = Path(__file__).resolve().parent
    src_root = None
    for p in [this_dir, *this_dir.parents]:
        if (p / "tools").exists():
            src_root = p
            break
    if src_root is None:
        raise SystemExit(
            f"Cannot locate 'tools/' by walking up from {this_dir}."
        )

    tools_dir = (src_root / "tools").resolve()
    for name, _ in TOOLS_CANDIDATES:
        cand = (tools_dir / name).resolve()
        if cand.exists():
            return src_root, this_dir, cand

    names = ", ".join(n for n, _ in TOOLS_CANDIDATES)
    raise SystemExit(
        f"Cannot find local tools server in '{tools_dir}'. "
        f"Expected one of: {names}"
    )


def _banner(fs_root: Path) -> str:
    tip = (
        "Try: 'list', 'tree', 'read file.py', 'largest files', 'search foo'."
    )
    return f"💬 MCP CLI\nRoot: {fs_root}\n{tip}"


async def main() -> None:
    if load_dotenv:
        try:
            load_dotenv()
        except Exception:
            pass

    fs_root, this_dir, tools_script = _locate_roots_and_script()
    os.environ.setdefault("MCP_ROOT", str(fs_root))

    from agents import Agent as AgentsAgent  # type: ignore
    from agents.run_context import RunContextWrapper  # type: ignore

    agent = AgentsAgent(
        name="CLI",
        instructions=(
            "Use MCP tools to satisfy user requests. Prefer tools over "
            "shell commands."
        ),
    )
    run_ctx = RunContextWrapper(context=None)

    print(_banner(fs_root) + "\n")

    fs = make_fs_server(fs_root, this_dir)
    # pass fs_root so local-tools runs with CWD=src
    lt = make_local_tools_server(tools_script, fs_root)

    print("🚀 Starting filesystem MCP server...")
    try:
        await fs.__aenter__()
        print("✅ Filesystem server started")
    except Exception as e:
        print(f"❌ Filesystem server failed: {e}")
        return

    print("🚀 Starting local tools MCP server...")
    try:
        await lt.__aenter__()
        print("✅ Local tools server started")
    except Exception as e:
        print(f"❌ Local tools server failed: {e}")
        await fs.__aexit__(None, None, None)
        return

    try:
        print("🔍 Discovering tools...")
        fs_tools = await discover_tools_with_retry(
            fs, agent, run_ctx, "filesystem"
        )
        lt_tools = await discover_tools_with_retry(
            lt, agent, run_ctx, "local-tools"
        )
        print("✅ FS tools:", ", ".join(sorted(fs_tools)) or "(none)")
        print("✅ LT tools:", ", ".join(sorted(lt_tools)) or "(none)")
        print()

        while True:
            try:
                line = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n👋 Goodbye.")
                break

            if not line:
                continue
            if line.lower() in {"exit", "quit"}:
                print("👋 Goodbye.")
                break

            intent, params = parse_natural_language_intent(line)
            try:
                res = await execute_parsed_intent(
                    fs, lt, intent, params, fs_tools, lt_tools, agent, run_ctx
                )
            except Exception as e:
                print(f"❌ Error: {e}")
                continue

            if res is not None:
                print(format_response_content(res))
                print()

    finally:
        print("🔄 Shutting down...")
        try:
            await lt.__aexit__(None, None, None)
            print("✅ Local tools stopped")
        except Exception as e:
            print(f"⚠️ Local tools shutdown error: {e}")
        try:
            await fs.__aexit__(None, None, None)
            print("✅ Filesystem stopped")
        except Exception as e:
            print(f"⚠️ Filesystem shutdown error: {e}")


if __name__ == "__main__":
    asyncio.run(main())
