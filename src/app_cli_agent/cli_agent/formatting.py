from __future__ import annotations

import json
from typing import Any, Dict, List


def _json(obj: Any) -> str:
    try:
        return json.dumps(obj, indent=2, ensure_ascii=False)
    except Exception:
        return str(obj)


def _truncate(s: str, n: int = 800) -> str:
    s = s or ""
    return (s[:n] + "…") if len(s) > n else s


def _content_items(obj: Any) -> List[Any]:
    """
    Safely extract content items from MCP results.
    Some SDKs expose .content as a method; handle both forms.
    """
    if obj is None:
        return []
    attr = getattr(obj, "content", None)
    if callable(attr):
        try:
            items = attr()
            return list(items) if isinstance(items, list) else []
        except Exception:
            return []
    if isinstance(attr, list):
        return attr
    return []


def _format_file_listing(items: List[Dict[str, Any]]) -> str:
    files = 0
    dirs = 0
    total_size = 0

    lines: List[str] = []
    for it in items:
        name = str(it.get("name", ""))
        typ = str(it.get("type", ""))
        size = int(it.get("size", 0))

        if typ == "file":
            files += 1
            total_size += size
            lines.append(f"[FILE] {name:35} {size:>8} B")
        elif typ == "directory" or typ == "dir":
            dirs += 1
            lines.append(f"[DIR]  {name}")
        else:
            # Unknown type: still show the name
            lines.append(f"[?]    {name}")

    footer = [
        "",
        f"Total: {files} files, {dirs} directories",
        f"Combined size: {total_size/1024:.2f} KB",
    ]
    return "\n".join(lines + footer)


def format_response_content(result: Any) -> str:
    """
    Pretty-printer for tool results. Handles:
    - MCP Response content (output_text / output_json)
    - plain dict/list results
    - command/fetch/file-read convenience dicts
    """

    # 1) MCP content-style results
    if hasattr(result, "content") or callable(
        getattr(result, "content", None)
    ):
        items = _content_items(result)
        parts: List[str] = []
        for c in items:
            typ = getattr(c, "type", "")
            if typ in {"output_text", "text"} and hasattr(c, "text"):
                parts.append(str(getattr(c, "text", "")))
                continue

            if typ in {"output_json", "json"}:
                payload = getattr(c, "json", None) or getattr(c, "value", None)
                # If this is a file listing, format nicely
                if (isinstance(payload, list) and payload and
                        isinstance(payload[0], dict) and
                        {"name", "type"} <= set(payload[0].keys())):
                    parts.append(_format_file_listing(payload))
                else:
                    parts.append(_json(payload))
                continue

        return "\n".join(parts) if parts else ""

    # 2) list of file entries
    if isinstance(result, list) and result:
        first = result[0]
        if isinstance(first, dict) and {"name", "type"} <= set(first.keys()):
            return _format_file_listing(result)

    # 3) dict convenience shapes
    if isinstance(result, dict):
        # Command exec
        if {"stdout", "stderr", "returncode"} & set(result.keys()):
            cmd = result.get("cmd", "")
            args = " ".join(str(a) for a in (result.get("args") or []))
            rc = result.get("returncode", 0)
            out = ["Command execution:"]
            out.append(f"  {cmd} {args}".rstrip())
            out.append(f"Exit code: {rc}")
            if result.get("stdout"):
                out.append("\nstdout:")
                out.append(_truncate(result["stdout"], 2000))
            if result.get("stderr"):
                out.append("\nstderr:")
                out.append(_truncate(result["stderr"], 1200))
            return "\n".join(out)

        # HTTP fetch
        if {"url", "status"} <= set(result.keys()):
            url = result.get("url", "")
            status = result.get("status", "")
            headers = result.get("headers", {}) or {}
            ct = headers.get("content-type", "")
            cl = headers.get("content-length", "")
            preview = _truncate(result.get("body_preview", ""), 1400)
            lines = [f"GET {url} → {status}"]
            if ct or cl:
                lines.append(f"Content-Type: {ct or '—'}; "
                             f"Content-Length: {cl or '—'}")
            if preview:
                lines.append("\nResponse preview:")
                lines.append(preview)
            return "\n".join(lines)

        # Success / errors / file read
        if result.get("error"):
            return f"✗ Error: {result['error']}"
        if result.get("ok") and "deleted" in result:
            return f"Deleted {result.get('deleted')}"
        if result.get("ok") and "bytes_written" in result:
            p = result.get("path", "")
            n = result.get("bytes_written", 0)
            ow = result.get("overwrote", False)
            suf = " (overwrote)" if ow else ""
            return f"Wrote {n} bytes to {p}{suf}"
        if "path" in result and "text" in result and len(result) <= 4:
            return f"File: {result['path']}\n\n{result['text']}"
        return _json(result)

    # 4) fallback
    return str(result)
