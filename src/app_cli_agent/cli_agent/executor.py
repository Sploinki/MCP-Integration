from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from agents import Agent as AgentsAgent  # type: ignore
    from agents.run_context import RunContextWrapper  # type: ignore
    from agents.mcp import MCPServerStdio  # type: ignore

from .discovery import call_tool
from .paths import (
    FS_ROOT,
    SESSION_CWD,
    fs_rel,
    session_abs,
    change_working_directory,
    prefix_glob_session,
)
from .formatting import format_response_content
from .llm import get_llm_response


# ----------------- small helpers -----------------


async def _confirm(prompt: str) -> bool:
    try:
        ans = input(f"{prompt} [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return ans in {"y", "yes"}


def _unwrap_payload(result: Any) -> Any:
    """
    Extract a plain Python payload from an MCP tool result.
    Handles .content being a method or list; prefers output_json/json.
    """
    if result is None:
        return None

    content_attr = getattr(result, "content", None)
    items: Any = None
    if callable(content_attr):
        try:
            items = content_attr()
        except Exception:
            items = None
    elif isinstance(content_attr, list):
        items = content_attr

    if isinstance(items, list):
        for c in items:
            typ = getattr(c, "type", "")
            if typ in {"output_json", "json"}:
                j = getattr(c, "json", None) or getattr(c, "value", None)
                return j
            if typ in {"output_text", "text"}:
                txt = getattr(c, "text", "")
                if isinstance(txt, str):
                    try:
                        import json as _json
                        return _json.loads(txt)
                    except Exception:
                        return txt
    return result


def _sorted_top_files(payload: Any, limit: int) -> Any:
    """
    Given list[dict] (with keys name/type/size), return files only
    sorted by size desc, top-N. If shape unexpected, return payload.
    """
    if not isinstance(payload, list) or not payload:
        return payload
    first = payload[0]
    if not isinstance(first, dict):
        return payload
    if "type" not in first or "name" not in first:
        return payload

    files = [d for d in payload if d.get("type") == "file"]
    files.sort(key=lambda d: int(d.get("size", 0)), reverse=True)
    return files[: max(1, int(limit))]


def _safe_rel_for_list(user_path: str) -> str:
    """
    Listing target:
    - If it resolves & exists -> FS-root-relative
    - Else treat as current directory '.'
    """
    if not user_path:
        return fs_rel(".")
    try:
        abs_p = session_abs(user_path)
    except Exception:
        return fs_rel(".")
    return fs_rel(user_path) if abs_p.exists() else fs_rel(".")


def _abs_to_rel(abs_path: Path) -> str:
    """Return FS-root-relative path for an absolute path under FS_ROOT."""
    return str(abs_path.resolve().relative_to(FS_ROOT)).replace("\\", "/")


def _is_glob(patt: str) -> bool:
    return any(ch in patt for ch in ("*", "?", "["))


async def _find_unique_by_basename(
    lt: "MCPServerStdio",
    lt_tools: List[str],
    basename: str,
    agent: Optional["AgentsAgent"],
    ctx: Optional["RunContextWrapper"],
) -> Optional[str]:
    """
    Search for a unique file named 'basename'.
    Prefer one under the current SESSION_CWD. Return FS-root-relative path.
    """
    if "query_files" not in lt_tools:
        return None

    # Search under session dir first
    patt_session = prefix_glob_session(f"**/{basename}")
    q1 = await call_tool(
        lt, "query_files", {"pattern": patt_session, "max_results": 50},
        agent, ctx,
    )
    cand = [
        d for d in (_unwrap_payload(q1) or [])
        if isinstance(d, dict) and d.get("type") == "file"
    ]
    if len(cand) == 1:
        return cand[0].get("name") or None

    # Then search whole project
    q2 = await call_tool(
        lt, "query_files", {"pattern": f"**/{basename}", "max_results": 50},
        agent, ctx,
    )
    allc = [
        d for d in (_unwrap_payload(q2) or [])
        if isinstance(d, dict) and d.get("type") == "file"
    ]
    if not allc:
        return None
    if len(allc) == 1:
        return allc[0].get("name") or None

    # Prefer exact path under session cwd if present
    try:
        rel_cwd = str(SESSION_CWD.relative_to(FS_ROOT)).replace("\\", "/")
    except Exception:
        rel_cwd = ""
    for d in allc:
        n = str(d.get("name", ""))
        if n == f"{rel_cwd}/{basename}":
            return n

    # Otherwise pick the largest as a heuristic
    allc.sort(key=lambda r: int(r.get("size", 0)), reverse=True)
    return str(allc[0].get("name", "")) or None


# ----------------- EXECUTOR (restored signature) -----------------


async def execute_parsed_intent(
    fs: "MCPServerStdio",
    lt: "MCPServerStdio",
    intent: str,
    params: Dict[str, Any],
    fs_tools: List[str],
    lt_tools: List[str],
    agent: Optional["AgentsAgent"] = None,
    ctx: Optional["RunContextWrapper"] = None,
) -> Any:
    """
    Execute a parsed intent by calling the right tool(s).
    Signature matches main.py: (fs, lt, intent, params, fs_tools, lt_tools,
    agent, ctx)
    """

    # -------- basics --------
    if intent == "pwd":
        rel = str(SESSION_CWD.relative_to(FS_ROOT)) or "."
        return {"cwd": rel, "root": str(FS_ROOT)}

    if intent == "cd":
        target = params.get("path", ".")
        new_path = change_working_directory(target)
        rel = str(Path(new_path).relative_to(FS_ROOT)) or "."
        return {"cwd": rel}

    if intent == "chat":
        text = params.get("text", "")
        tip = (
            "I can list/read/write/delete files, search, run commands, "
            "fetch URLs, and show a tree. Try: 'list', 'read x.py', "
            "'largest files', 'search TODO'."
        )
        ai = get_llm_response(text) or ""
        return (ai + "\n\n" + tip).strip()

    # -------- tree --------
    if intent == "tree":
        rel = fs_rel(params.get("path", "."))
        if any(n in fs_tools for n in ["directory_tree", "tree"]):
            res = await call_tool(
                fs, "directory_tree", {"path": rel}, agent, ctx
            )
            return format_response_content(res)
        if "dir_tree" in lt_tools:
            res = await call_tool(
                lt, "dir_tree",
                {"path": rel, "max_depth": 3, "max_entries": 200},
                agent, ctx,
            )
            return format_response_content(res)
        return "No tree tool is available."

    # -------- list --------
    if intent == "list":
        rel = _safe_rel_for_list(params.get("path", "."))
        fs_cand = ["list_directory_with_sizes", "list_directory"]
        if any(n in fs_tools for n in fs_cand):
            name = next(n for n in fs_cand if n in fs_tools)
            res = await call_tool(fs, name, {"path": rel}, agent, ctx)
            return format_response_content(res)
        if "list_directory" in lt_tools:
            res = await call_tool(lt, "list_directory", {"path": rel},
                                  agent, ctx)
            return format_response_content(res)
        return "No directory listing tool is available."

    # -------- largest files (Top-N, recursive) --------
    if intent == "largest":
        limit = int(params.get("limit", 10))

        # Prefer local recursive inventory of files
        if "query_files" in lt_tools:
            patt = prefix_glob_session("**/*")
            res = await call_tool(
                lt, "query_files", {"pattern": patt, "max_results": 20000},
                agent, ctx,
            )
            payload = _unwrap_payload(res)
            top = _sorted_top_files(payload, limit)
            return format_response_content(top)

        # Fallback: FS one-level sizes
        if "list_directory_with_sizes" in fs_tools:
            res = await call_tool(
                fs, "list_directory_with_sizes",
                {"path": fs_rel(".")},
                agent, ctx,
            )
            payload = _unwrap_payload(res)
            top = _sorted_top_files(payload, limit)
            return format_response_content(top)

        return "No tool available to compute largest files."

    # -------- read --------
    if intent == "read":
        p = params.get("path", "").strip()
        if not p:
            return "Error: no file specified."
        try:
            rel = _abs_to_rel(session_abs(p))
        except Exception:
            rel = fs_rel(p)

        if "read_text_file" in fs_tools:
            res = await call_tool(
                fs, "read_text_file", {"path": rel}, agent, ctx
            )
            return format_response_content(res)
        if "read_file" in fs_tools:
            res = await call_tool(fs, "read_file", {"path": rel}, agent, ctx)
            return format_response_content(res)
        if "read_text" in lt_tools:
            res = await call_tool(lt, "read_text", {"path": rel}, agent, ctx)
            return format_response_content(res)
        return "No file read tool is available."

    # -------- write --------
    if intent == "write":
        rel = fs_rel(params.get("path", ""))
        content = params.get("content", "")
        if "write_file" in fs_tools:
            res = await call_tool(
                fs, "write_file", {"path": rel, "content": content},
                agent, ctx,
            )
            return format_response_content(res)
        if "write_text" in lt_tools:
            res = await call_tool(
                lt, "write_text",
                {"path": rel, "content": content, "overwrite": True},
                agent, ctx,
            )
            return format_response_content(res)
        return "No file write tool is available."

    # -------- delete (no folder needed) --------
    if intent == "delete":
        raw = params.get("path", "").strip()
        if not raw:
            return "Error: no file specified."

        # Try session-relative path first
        try:
            abs_target = session_abs(raw)
            if abs_target.exists() and abs_target.is_file():
                rel = _abs_to_rel(abs_target)
            else:
                rel = fs_rel(raw)
        except Exception:
            rel = fs_rel(raw)

        ok = await _confirm(f"Delete '{rel}'?")
        if not ok:
            return "Cancelled."

        # Prefer local delete_path
        if "delete_path" in lt_tools:
            res = await call_tool(lt, "delete_path", {"path": rel},
                                  agent, ctx)
            payload = _unwrap_payload(res)
            if isinstance(payload, dict) and payload.get("error"):
                msg = str(payload.get("error", "")).lower()
                # Bare name? try to find it by basename and retry
                base = Path(raw).name
                if "no such path" in msg and base:
                    found = await _find_unique_by_basename(
                        lt, lt_tools, base, agent, ctx
                    )
                    if found:
                        res = await call_tool(
                            lt, "delete_path", {"path": found}, agent, ctx
                        )
                        return format_response_content(res)
            return format_response_content(res)

        # Rare FS fallback if available
        for name in ["delete_file", "delete", "remove_file", "remove"]:
            if name in fs_tools:
                res = await call_tool(fs, name, {"path": rel}, agent, ctx)
                return format_response_content(res)

        return "No delete tool is available."

    # -------- query (content vs glob) --------
    if intent == "query":
        patt = params.get("pattern", "") or ""
        if not _is_glob(patt) and "search_text" in lt_tools:
            res = await call_tool(
                lt, "search_text",
                {
                    "query": patt,
                    "pattern_glob": prefix_glob_session("**/*"),
                    "max_results": 1000,
                },
                agent, ctx,
            )
            return format_response_content(res)

        patt_g = prefix_glob_session(patt)
        if "search_files" in fs_tools:
            res = await call_tool(
                fs, "search_files", {"path": ".", "pattern": patt_g},
                agent, ctx,
            )
            return format_response_content(res)
        if "query_files" in lt_tools:
            res = await call_tool(
                lt, "query_files", {"pattern": patt_g, "max_results": 1000},
                agent, ctx,
            )
            return format_response_content(res)
        return "No search tool is available."

    # -------- run --------
    if intent == "run":
        cmd = params.get("cmd", "")
        args = params.get("args", []) or []
        sargs = " ".join(args).strip()
        ok = await _confirm(f"Run '{cmd} {sargs}'?")
        if not ok:
            return "Cancelled."
        if "run_command" in lt_tools:
            res = await call_tool(
                lt, "run_command", {"cmd": cmd, "args": args}, agent, ctx
            )
            return format_response_content(res)
        return "No command execution tool is available."

    # -------- fetch --------
    if intent == "fetch":
        url = params.get("url", "")
        if not url:
            return "Error: no URL provided."
        ok = await _confirm(f"Fetch '{url}'?")
        if not ok:
            return "Cancelled."
        if "fetch" in lt_tools:
            res = await call_tool(
                lt, "fetch", {"url": url, "timeout": 10.0, "max_bytes": 65536},
                agent, ctx,
            )
            return format_response_content(res)
        return "No fetch tool is available."

    # -------- explain file --------
    if intent == "explain_file":
        p = params.get("path", "").strip()
        if not p:
            return "Error: no file specified."
        try:
            rel = _abs_to_rel(session_abs(p))
        except Exception:
            rel = fs_rel(p)

        if "read_text_file" in fs_tools:
            data = await call_tool(fs, "read_text_file", {"path": rel},
                                   agent, ctx)
        elif "read_file" in fs_tools:
            data = await call_tool(fs, "read_file", {"path": rel},
                                   agent, ctx)
        elif "read_text" in lt_tools:
            data = await call_tool(lt, "read_text", {"path": rel},
                                   agent, ctx)
        else:
            return "No file read tool is available."

        body = format_response_content(data)
        prompt = (
            "Explain what this file does in 4 bullet points. "
            "Keep it concise and technical when needed.\n\n"
            f"{body[:2500]}"
        )
        ans = get_llm_response(prompt, max_tokens=220)
        return (f"File analysis for '{rel}':\n\n{ans}" if ans else body)

    # -------- fallback --------
    return (
        "I didn't understand. Try: 'list', 'read x.py', 'largest files', "
        "'search TODO', 'tree'."
    )
