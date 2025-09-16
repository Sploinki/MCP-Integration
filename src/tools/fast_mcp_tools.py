# fast_mcp_tools_optimized.py
# Minimal, production-ready FastMCP STDIO server.
# Exposes filesystem/query/read/write/delete/command/fetch/search tools.
# No banners or prints to stdout (so MCP stdio stays clean).

from __future__ import annotations

import glob
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from fastmcp import FastMCP
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "FastMCP not installed. Run: pip install fastmcp httpx"
    ) from e

try:
    import httpx
except Exception:  # pragma: no cover
    httpx = None  # type: ignore

app = FastMCP("local-tools-server")

BASE = Path.cwd().resolve()
TEXT_EXTS = {
    ".txt", ".md", ".py", ".json", ".yaml", ".yml", ".ini", ".cfg",
    ".toml", ".xml", ".html", ".css", ".js", ".ts", ".sh", ".bat",
    ".ps1", ".sql",
}
ALLOWED_CMDS = {
    "ls", "dir", "pwd", "whoami", "date", "echo",
    "python", "python3", "node", "npm", "npx",
    "git", "pip", "poetry", "cargo", "ipconfig",
}


# ------------ helpers ------------

def _clamp(n: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, n))


def _safe_in_base(p: Path) -> bool:
    try:
        p.resolve().relative_to(BASE)
        return True
    except Exception:
        return False


def _is_text(p: Path) -> bool:
    return p.suffix.lower() in TEXT_EXTS


# ------------ tools ------------

@app.tool
def dir_tree(path: str = ".", max_depth: int = 2,
             max_entries: int = 200) -> Dict[str, Any]:
    """Return an ASCII tree for a directory."""
    root = (BASE / path).resolve()
    if not _safe_in_base(root):
        return {"error": "path outside base"}
    if not root.exists():
        return {"error": f"no such path: {path}"}
    if not root.is_dir():
        return {"error": f"not a directory: {path}"}

    max_depth = _clamp(max_depth, 1, 8)
    max_entries = _clamp(max_entries, 10, 5000)

    lines: List[str] = [f"{root.name or '.'}/"]
    stack: List[tuple[Path, int, str]] = [(root, 0, "")]
    shown = 0

    while stack and shown < max_entries:
        cur, depth, pref = stack.pop()
        if depth >= max_depth:
            continue
        try:
            entries = sorted(
                cur.iterdir(), key=lambda p: (p.is_file(), p.name.lower())
            )
        except Exception:
            continue
        if not entries:
            continue
        for i, e in enumerate(entries):
            shown += 1
            if shown > max_entries:
                lines.append(f"{pref}└─ … (truncated at {max_entries})")
                return {"path": str(root), "tree": "\n".join(lines)}
            last = i == len(entries) - 1
            conn = "└─ " if last else "├─ "
            nm = e.name + ("/" if e.is_dir() else "")
            lines.append(f"{pref}{conn}{nm}")
            if e.is_dir():
                ext = "   " if last else "│  "
                stack.append((e, depth + 1, pref + ext))

    return {"path": str(root), "tree": "\n".join(lines)}


@app.tool
def query_files(pattern: str, max_results: int = 200) -> List[Dict[str, Any]]:
    """Return files/dirs matching a glob, with size/mtime."""
    max_results = _clamp(max_results, 1, 10000)
    patt = pattern.strip()
    if not any(c in patt for c in ("*", "?", "[")):
        patt = f"**/*{patt}*"
    elif patt.startswith("*."):
        patt = f"**/{patt}"
    results: List[Dict[str, Any]] = []
    try:
        for s in glob.iglob(str(BASE / patt), recursive=True):
            p = Path(s)
            if not _safe_in_base(p):
                continue
            try:
                st = p.stat()
            except Exception:
                continue
            rel = p.relative_to(BASE).as_posix()
            results.append({
                "name": rel,
                "type": "directory" if p.is_dir() else "file",
                "size": 0 if p.is_dir() else int(st.st_size),
                "modified": float(st.st_mtime),
            })
            if len(results) >= max_results:
                break
    except Exception as e:
        return [{"error": f"glob failed: {e}"}]
    return results


@app.tool
def list_directory(path: str = ".") -> List[Dict[str, Any]]:
    """List a directory with basic metadata."""
    tgt = (BASE / path).resolve()
    if not _safe_in_base(tgt):
        return [{"error": "path outside base"}]
    if not tgt.exists():
        return [{"error": f"no such path: {path}"}]
    if not tgt.is_dir():
        return [{"error": f"not a directory: {path}"}]
    out: List[Dict[str, Any]] = []
    try:
        for e in sorted(tgt.iterdir(),
                        key=lambda p: (p.is_file(), p.name.lower())):
            try:
                st = e.stat()
            except Exception:
                continue
            rel = e.relative_to(BASE).as_posix()
            out.append({
                "name": rel,
                "type": "directory" if e.is_dir() else "file",
                "size": 0 if e.is_dir() else int(st.st_size),
                "modified": float(st.st_mtime),
            })
        return out
    except Exception as e:
        return [{"error": f"list failed: {e}"}]


@app.tool
def read_text(path: str, max_bytes: int = 65536,
              encoding: str = "utf-8") -> Dict[str, Any]:
    """Read a text file (bounded size)."""
    tgt = (BASE / path).resolve()
    if not _safe_in_base(tgt):
        return {"error": "path outside base"}
    if not tgt.exists():
        return {"error": f"no such file: {path}"}
    if not tgt.is_file():
        return {"error": f"not a file: {path}"}
    max_bytes = _clamp(max_bytes, 1, 4_000_000)
    try:
        data = tgt.read_bytes()[:max_bytes]
        try:
            txt = data.decode(encoding)
            enc = encoding
        except UnicodeDecodeError:
            txt = data.decode("utf-8", errors="replace")
            enc = "utf-8 (replace)"
        return {
            "path": str(tgt.relative_to(BASE)),
            "text": txt,
            "bytes_read": len(data),
            "encoding_used": enc,
            "truncated": len(data) == max_bytes,
        }
    except Exception as e:
        return {"error": f"read failed: {e}"}


@app.tool
def write_text(path: str, content: str,
               overwrite: bool = True) -> Dict[str, Any]:
    """Write a text file (UTF-8)."""
    tgt = (BASE / path).resolve()
    if not _safe_in_base(tgt):
        return {"error": "path outside base"}
    if tgt.exists() and not overwrite:
        return {"error": "exists and overwrite=False"}
    try:
        tgt.parent.mkdir(parents=True, exist_ok=True)
        existed = tgt.exists()
        data = content.encode("utf-8")
        tgt.write_bytes(data)
        return {
            "ok": True,
            "path": str(tgt.relative_to(BASE)),
            "bytes_written": len(data),
            "overwrote": existed,
        }
    except Exception as e:
        return {"error": f"write failed: {e}"}


@app.tool
def delete_path(path: str) -> Dict[str, Any]:
    """Delete a file (no dirs)."""
    tgt = (BASE / path).resolve()
    if not _safe_in_base(tgt):
        return {"error": "path outside base"}
    if not tgt.exists():
        return {"error": f"no such path: {path}"}
    if tgt.is_dir():
        return {"error": "refuse to delete directories"}
    try:
        rel = str(tgt.relative_to(BASE))
        tgt.unlink()
        return {"ok": True, "deleted": rel}
    except Exception as e:
        return {"error": f"delete failed: {e}"}


@app.tool
def run_command(cmd: str, args: Optional[List[str]] = None,
                timeout: float = 15.0) -> Dict[str, Any]:
    """Run an allowlisted command with args, capture output."""
    name = Path(cmd).name.lower()
    if name not in ALLOWED_CMDS:
        allow = ", ".join(sorted(ALLOWED_CMDS))
        return {"error": f"command '{name}' not allowed; allow: {allow}"}
    argv = [cmd] + (args or [])
    to = _clamp(int(timeout), 1, 60)
    try:
        res = subprocess.run(
            argv,
            cwd=str(BASE),
            capture_output=True,
            text=True,
            timeout=to,
            shell=False,
            env=dict(os.environ, PATH=os.environ.get("PATH", "")),
        )
        return {
            "cmd": name,
            "args": args or [],
            "returncode": int(res.returncode),
            "stdout": res.stdout or "",
            "stderr": res.stderr or "",
        }
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {to}s"}
    except FileNotFoundError:
        return {"error": f"not found: {cmd}"}
    except Exception as e:
        return {"error": f"exec failed: {e}"}


@app.tool
def fetch(url: str, timeout: float = 15.0,
          max_bytes: int = 262_144) -> Dict[str, Any]:
    """HTTP GET with size/time limits; returns preview."""
    if httpx is None:
        return {"error": "install httpx to use fetch"}
    if not url.startswith(("http://", "https://")):
        return {"error": "only http(s) URLs supported"}
    to = _clamp(int(timeout), 1, 60)
    max_bytes = _clamp(int(max_bytes), 1024, 4_000_000)
    try:
        with httpx.Client(
            timeout=to,
            follow_redirects=True,
            limits=httpx.Limits(
                max_connections=1, max_keepalive_connections=0
            ),
        ) as c:
            r = c.get(url)
            body = r.content[:max_bytes]
            preview = body.decode("utf-8", errors="replace")
            headers = {k.lower(): v for k, v in r.headers.items()}
            return {
                "url": url,
                "status": int(r.status_code),
                "headers": headers,
                "body_preview": preview,
                "body_truncated": len(r.content) > max_bytes,
            }
    except httpx.TimeoutException:
        return {"error": f"timeout after {to}s"}
    except httpx.RequestError as e:
        return {"error": f"request failed: {e}"}
    except Exception as e:
        return {"error": f"fetch failed: {e}"}


@app.tool
def search_text(query: str, pattern_glob: str = "**/*",
                encoding: str = "utf-8", max_file_bytes: int = 131072,
                max_results: int = 1000) -> Dict[str, Any]:
    """Search for a substring across text files matching a glob."""
    q = (query or "").strip()
    if not q:
        return {"error": "empty query"}
    max_results = _clamp(max_results, 1, 5000)
    max_file_bytes = _clamp(max_file_bytes, 1024, 4_000_000)

    results: List[Dict[str, Any]] = []
    scanned = 0
    matched = 0

    try:
        for s in glob.iglob(str(BASE / pattern_glob), recursive=True):
            p = Path(s)
            if (
                not _safe_in_base(p)
            ) or (not p.is_file()) or (not _is_text(p)):
                continue
            try:
                data = p.read_bytes()[:max_file_bytes]
            except Exception:
                continue
            text = data.decode(encoding, errors="replace")
            scanned += 1
            ql = q.lower()
            for ln, line in enumerate(text.splitlines(), 1):
                if ql in line.lower():
                    matched += 1
                    rel = p.relative_to(BASE).as_posix()
                    results.append({
                        "file": rel,
                        "line": ln,
                        "match": line.strip(),
                        "context": line.strip()[:200],
                    })
                    if len(results) >= max_results:
                        return {
                            "query": q,
                            "files_scanned": scanned,
                            "files_matched": matched,
                            "results": results,
                            "truncated": True,
                            "max_results": max_results,
                        }
    except Exception as e:
        return {"error": f"search failed: {e}"}

    return {
        "query": q,
        "files_scanned": scanned,
        "files_matched": matched,
        "results": results,
        "truncated": False,
        "max_results": max_results,
    }


if __name__ == "__main__":
    # Important: do NOT print to stdout; FastMCP handles stdio.
    app.run()
