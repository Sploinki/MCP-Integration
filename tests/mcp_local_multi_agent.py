# mcp_local_multi_agent.py
# Spawns two local MCP servers (stdio):
#  1) Official Filesystem server
#  2) Custom FastMCP tools server (query/read/write/delete/cmd/fetch)
# Then runs a short test suite against both.

import asyncio
import os
import sys
import json
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Optional,
    TypedDict,
    Union,
    Literal,
)

from agents.mcp import MCPServerStdio

CWD = os.getcwd()
HERE = Path(__file__).resolve().parent


class _StdioParamsRequired(TypedDict):
    command: str


class StdioParams(_StdioParamsRequired, total=False):
    args: List[str]
    env: Dict[str, str]
    cwd: Union[str, Path]
    encoding: str
    encoding_error_handler: Literal["strict", "ignore", "replace"]


def make_fs_server() -> MCPServerStdio:
    """Prefer local node_modules binary; fall back to npx."""
    candidates = [
        HERE / "node_modules" / ".bin" / "mcp-server-filesystem.cmd",
        HERE / "node_modules" / ".bin" / "mcp-server-filesystem",
        HERE / "node_modules" / ".bin" / "server-filesystem.cmd",
        HERE / "node_modules" / ".bin" / "server-filesystem",
    ]

    found_cmd: Optional[str] = None
    found_args: Optional[List[str]] = None

    for binpath in candidates:
        if binpath.exists():
            found_cmd = str(binpath)
            found_args = [CWD]
            break

    if found_cmd is None:
        found_cmd = "npx"
        found_args = ["-y", "@modelcontextprotocol/server-filesystem", CWD]

    params: StdioParams = {
        "command": found_cmd,
        "args": found_args or [],
        "cwd": HERE,
        "encoding": "utf-8",
        "encoding_error_handler": "replace",
    }
    return MCPServerStdio(params=params)


def make_local_tools_server() -> MCPServerStdio:
    """Launch FastMCP python server unbuffered (-u) for stdio stability."""
    # tools/<server file> one level up from agents/
    server_script = (
        HERE.parent / "tools" / "fast_mcp_tools.py"
    ).resolve()
    py = sys.executable
    params: StdioParams = {
        "command": py,
        "args": ["-u", str(server_script)],
        "cwd": server_script.parent,          # <-- important
        "encoding": "utf-8",
        "encoding_error_handler": "replace",
    }
    return MCPServerStdio(params=params)


async def call_tool(server: Any, name: str, params: Dict[str, Any]) -> Any:
    """Call a tool across several possible client surfaces."""
    if hasattr(server, "call_tool") and \
            asyncio.iscoroutinefunction(server.call_tool):
        return await server.call_tool(name, params)
    if hasattr(server, "call_tool"):
        return server.call_tool(name, params)
    if hasattr(server, "invoke") and \
            asyncio.iscoroutinefunction(server.invoke):
        return await server.invoke(name, params)
    if hasattr(server, "invoke"):
        return server.invoke(name, params)
    tools = getattr(server, "tools", None)
    if isinstance(tools, dict) and name in tools:
        fn = tools[name]
        if asyncio.iscoroutinefunction(fn):
            return await fn(params)
        return fn(params)
    raise RuntimeError("Server has no callable MCP tool surface.")


def _safe(s: str, limit: int = 400) -> str:
    s = s or ""
    return (s[: limit] + "…") if len(s) > limit else s


def _format_result(result: Any) -> str:
    """Return a human-friendly string for common MCP result shapes."""
    # 1) SDK objects: content blocks with .text
    content = getattr(result, "content", None)
    if content:
        out: List[str] = []
        for b in content:
            t = getattr(b, "text", None)
            if t:
                out.append(t)
        if out:
            return "\n".join(out)

    # 2) List results (e.g., query_files returns a list of dicts)
    if isinstance(result, list):
        if result and isinstance(result[0], dict) and \
                {"name", "type", "size"} <= set(result[0].keys()):
            items = result[:20]
            head = f"{'Name':<50} {'Type':<4} {'Size':>8}"
            rule = "-" * len(head)
            rows = [head, rule]
            for it in items:
                name = str(it.get("name", ""))[:50]
                typ = str(it.get("type", ""))
                size = it.get("size", 0)
                rows.append(f"{name:<50} {typ:<4} {size:>8}")
            if len(result) > 20:
                left = len(result) - 20
                rows.append(f"... and {left} more")
            return "\n".join(rows)

        # fallback pretty-json for other lists
        try:
            return json.dumps(result, indent=2)
        except Exception:
            return str(result)

    # 3) Dict-like shapes
    if isinstance(result, dict):
        # dir_tree
        if "tree" in result and "path" in result:
            return f"{result['tree']}"

        # search_text
        if ("results" in result and "query" in result and
                isinstance(result["results"], list)):
            q = result.get("query", "")
            files = result.get("files_scanned", 0)
            trunc = " (truncated)" if result.get("truncated") else ""
            hdr = [f"Matches for '{q}' in {files} file(s){trunc}:"]
            rows = []
            for item in result["results"][:20]:
                f = item.get("file", "")
                ln = item.get("line", "")
                snip = _safe(item.get("match", ""), 120)
                rows.append(f"- {f}:{ln} — {snip}")
            if not rows:
                rows = ["(no matches)"]
            return "\n".join(hdr + rows)

        # run_command
        if "stdout" in result or "stderr" in result:
            rc = result.get("returncode", 0)
            cmd = result.get("cmd", "")
            args = " ".join(result.get("args", []) or [])
            out = ["Command:", f"  {cmd} {args}".rstrip(), f"Exit: {rc}"]
            if result.get("stdout"):
                out.append("\nstdout:")
                out.append(_safe(result["stdout"], 2000))
            if result.get("stderr"):
                out.append("\nstderr:")
                out.append(_safe(result["stderr"], 1000))
            return "\n".join(out)

        # fetch
        if {"url", "status", "headers"} <= result.keys():
            url = result.get("url", "")
            status = result.get("status", "")
            ct = ""
            cl = ""
            try:
                h = result.get("headers", {}) or {}
                ct = h.get("content-type", "") or h.get("Content-Type", "")
                cl = h.get("content-length", "") or h.get("Content-Length", "")
            except Exception:
                pass
            body = _safe(result.get("body_preview", "") or "", 1200)
            hdr = [f"GET {url} → {status}"]
            if ct or cl:
                hdr.append(f"Content-Type: {ct or '—'}; "
                           f"Content-Length: {cl or '—'}")
            hdr.append("\nBody preview:")
            hdr.append(body)
            return "\n".join(hdr)

        # write_text
        if result.get("ok") and "bytes_written" in result:
            p = result.get("path", "")
            b = result.get("bytes_written", 0)
            ow = result.get("overwrote")
            suffix = " (overwrote)" if ow else ""
            return f"Wrote {b} bytes to {p}{suffix}"

        # delete_path
        if result.get("ok") and "deleted" in result:
            return f"Deleted {result.get('deleted')}"

        # read_text minimal dict
        if "path" in result and "text" in result and len(result) <= 3:
            return f"{result['path']}:\n{result['text']}"

        # fallback pretty json
        try:
            return json.dumps(result, indent=2)
        except Exception:
            return str(result)

    # 4) bare string/other
    return str(result)


def print_text_block(result: Any,
                     *,
                     return_str: bool = False,
                     max_lines: Optional[int] = None) -> Optional[str]:
    """Print (or return) a nicely formatted view of the result."""
    text = _format_result(result)
    if max_lines is not None:
        text = "\n".join(text.splitlines()[:max_lines])
    if return_str:
        return text
    print(text)
    return None


async def main() -> None:
    print("🔗 Starting TWO local MCP servers (stdio) and "
          "calling tools...\n")
    fs = make_fs_server()
    lt = make_local_tools_server()

    try:
        async with fs, lt:
            # ---------- Filesystem server ----------
            print("📂 [fs] list_directory:\n---")
            res = await call_tool(fs, "list_directory", {"path": CWD})
            print_text_block(res)
            print("---\n")

            names: List[str] = []
            try:
                items = res.get("items") if isinstance(res, dict) else None
                if isinstance(items, list):
                    for it in items:
                        if isinstance(it, dict) and it.get("name"):
                            names.append(it["name"])
                if not names:
                    names = os.listdir(CWD)
            except Exception:
                names = []

            if "requirements.txt" in names:
                print("📖 [fs] read_file requirements.txt "
                      "(first 20 lines)\n---")
                rf = await call_tool(
                    fs,
                    "read_file",
                    {"path": os.path.join(CWD, "requirements.txt")},
                )
                txt = print_text_block(rf, return_str=True, max_lines=20)
                print(txt)
                print("---\n")
            else:
                print("ℹ️ [fs] requirements.txt not found; skipping read.\n")

            # ---------- FastMCP: query files ----------
            print("🔎 [local] query_files('**/*.py', max_results=20):\n---")
            q = await call_tool(
                lt,
                "query_files",
                {"pattern": "**/*.py", "max_results": 20},
            )
            print_text_block(q)
            print("---\n")

            # ---------- FastMCP: search text ----------
            print("🔍 [local] search_text('import', '**/*.py'):\n---")
            st = await call_tool(
                lt,
                "search_text",
                {
                    "query": "import",
                    "pattern_glob": "**/*.py",
                    "max_files": 10,
                    "max_matches": 10,
                },
            )
            print_text_block(st)
            print("---\n")

            # ---------- FastMCP: directory tree ----------
            print("🌳 [local] dir_tree('.', max_depth=2):\n---")
            dt = await call_tool(
                lt,
                "dir_tree",
                {"path": ".", "max_depth": 2, "max_entries": 200},
            )
            print_text_block(dt)
            print("---\n")

            # ---------- FastMCP: write/read/delete text ----------
            print("📝 [local] write_text('demo.txt', 'hello world'):\n---")
            w = await call_tool(
                lt,
                "write_text",
                {"path": "demo.txt", "content": "hello world"},
            )
            print_text_block(w)
            print("---\n")

            print("📖 [local] read_text('demo.txt'):\n---")
            rt = await call_tool(lt, "read_text", {"path": "demo.txt"})
            print_text_block(rt)
            print("---\n")

            print("🗑️  [local] delete_path('demo.txt'):\n---")
            d = await call_tool(lt, "delete_path", {"path": "demo.txt"})
            print_text_block(d)
            print("---\n")

            # ---------- FastMCP: run command ----------
            print("💻 [local] run_command('ipconfig'):\n---")
            rc = await call_tool(lt, "run_command", {"cmd": "ipconfig"})
            print_text_block(rc)
            print("---\n")

            # ---------- FastMCP: fetch ----------
            print("🌐 [local] fetch('https://example.com') "
                  "(10s timeout):\n---")
            fx = await call_tool(
                lt,
                "fetch",
                {
                    "url": "https://example.com",
                    "timeout": 10.0,
                    "max_bytes": 8192,
                },
            )
            print_text_block(fx)
            print("---\n")

            print("✅ Done.")
    except Exception as e:
        print(f"❌ Error initializing MCP server: {e}")


if __name__ == "__main__":
    asyncio.run(main())
