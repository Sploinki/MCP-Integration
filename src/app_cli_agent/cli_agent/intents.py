from __future__ import annotations

import re
from typing import Any, Dict, Tuple


def _strip_quotes(s: str) -> str:
    s = s.strip()
    if (s.startswith("'") and s.endswith("'")) or (
        s.startswith('"') and s.endswith('"')
    ):
        return s[1:-1]
    return s


def _looks_like_path(s: str) -> bool:
    s = s.strip()
    if not s:
        return False
    # path hints: slashes, dotfiles, drive letters, or an extension
    return any(ch in s for ch in ("/", "\\")) or \
        s.startswith((".", "~")) or \
        bool(re.search(r"\.[a-z0-9]{1,6}$", s)) or \
        bool(re.match(r"^[a-zA-Z]:\\", s))


def parse_natural_language_intent(text: str) -> Tuple[str, Dict[str, Any]]:
    """
    Convert user text into (intent, params).

    Fixes:
    - 'list all the files' → list '.'
    - avoid 'ls' colliding with 'largest files'
    - support 'top N largest files'
    - creation accepts: create 'name' with 'content'
    """
    t = text.strip()
    tl = t.lower()

    # cwd / navigation
    if tl in {"pwd", "where am i", "show cwd", "current directory"}:
        return "pwd", {}
    if tl.startswith("cd "):
        return "cd", {"path": _strip_quotes(t[3:].strip())}

    # directory tree
    if tl == "tree" or any(p in tl for p in [
        "project structure", "directory structure", "file tree", " show tree",
    ]):
        return "tree", {"path": "."}

    # largest files
    m = re.search(r"(?:top\s+(?P<n>\d+)\s+)?largest\s+files?\b", tl)
    if m:
        limit = int(m.group("n") or 10)
        return "largest", {"pattern": "**/*", "limit": limit}

    # search / query
    m = re.search(r"(?:search|find|query|look for|grep)\s+(.+)", tl)
    if m:
        patt = _strip_quotes(m.group(1).strip())
        return "query", {"pattern": patt}

    # listings
    if tl in {"list", "files", "all files", "all the files", "the files"}:
        return "list", {"path": "."}

    m = re.match(r"^(?:list|ls|dir)\b\s*(.*)$", tl)
    if m:
        tail = m.group(1).strip()
        if tail in {"", "files", "all files", "all the files", "the files"}:
            return "list", {"path": "."}
        m_in = re.match(r"files\s+in\s+(.+)$", tail)
        if m_in:
            return "list", {"path": _strip_quotes(m_in.group(1).strip())}
        return ("list", {"path": _strip_quotes(tail)}) \
            if _looks_like_path(tail) else ("list", {"path": "."})

    if any(p in tl for p in [
        "list files", "show files", "what files",
        "directory contents", "folder contents",
    ]):
        m_dir = re.search(r"(?:in|from|under)\s+([^\s\"']+)", tl)
        if m_dir:
            return "list", {"path": m_dir.group(1)}
        return "list", {"path": "."}

    # create / write (word 'file' optional)
    m = re.search(
        r"(?:create|make)\s+(?:a\s+)?(?:(?:file|document)\s+)?"
        r"(['\"][^'\"]+['\"])"
        r"\s+(?:with|containing)\s+"
        r"(['\"][^'\"]*['\"])",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        return "write", {
            "path": _strip_quotes(m.group(1)),
            "content": _strip_quotes(m.group(2)),
        }

    # read
    for pat in [
        r"(?:read|open|view|display|show|cat)\s+(?:the\s+)?(?:file\s+)?"
        r"(?:contents?\s+of\s+)?[\"']?([^\"'\s]+)[\"']?",
        r"what(?:'s| is)?\s+(?:in|inside)\s+[\"']?([^\"']+)[\"']?",
        r"(?:contents?\s+of|inside)\s+[\"']?([^\"'\s]+)[\"']?",
    ]:
        m = re.search(pat, tl)
        if m:
            return "read", {"path": _strip_quotes(m.group(1))}

    # delete
    m = re.search(
        r"(?:delete|remove|rm)\s+(?:the\s+)?(?:file\s+)?[\"']?([^\"']+)[\"']?",
        tl,
    )
    if m:
        return "delete", {"path": _strip_quotes(m.group(1))}

    # run
    m = re.match(r"^(?:run|execute)\s+(\S+)(?:\s+(.*))?$", tl)
    if m:
        cmd = m.group(1)
        args = (m.group(2) or "").split() if m.group(2) else []
        return "run", {"cmd": cmd, "args": args}

    # fetch
    m = re.match(r"^(?:fetch|get|download)\s+(\S+)", tl)
    if m:
        return "fetch", {"url": m.group(1)}

    # explain file
    m = re.search(r"what\s+(?:does\s+)?(\S+)\s+do\??$", tl)
    if m:
        return "explain_file", {"path": _strip_quotes(m.group(1))}

    # fallback chat
    return "chat", {"text": t}
