from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def _default_fs_root() -> Path:
    """
    Determine default FS root:
    - Prefer MCP_ROOT env.
    - Otherwise, go two parents up from this file to reach 'src'.
    """
    env = os.environ.get("MCP_ROOT")
    if env:
        return Path(env).resolve()
    # this file: src/app_cli_agent/cli_agent/paths.py -> parents[2] = src
    return Path(__file__).resolve().parents[2]


# Global roots for path operations (can be adjusted at runtime).
FS_ROOT: Path = _default_fs_root()
SESSION_CWD: Path = FS_ROOT


def set_roots(fs_root: Path, session_cwd: Optional[Path] = None) -> None:
    """Override global FS_ROOT and SESSION_CWD (used by path helpers)."""
    global FS_ROOT, SESSION_CWD
    FS_ROOT = Path(fs_root).resolve()
    SESSION_CWD = Path(session_cwd).resolve() if session_cwd else FS_ROOT


def _ensure_inside_root(p: Path) -> Path:
    """Ensure p resolves under FS_ROOT; raise if it escapes."""
    rp = p.resolve()
    try:
        rp.relative_to(FS_ROOT)
    except Exception as exc:  # pragma: no cover
        raise ValueError("Path escapes project root") from exc
    return rp


def session_abs(path: str | os.PathLike[str]) -> Path:
    """
    Convert a user-supplied path to an absolute path within FS_ROOT,
    relative to SESSION_CWD when not absolute.
    """
    raw = Path(path)
    if raw.is_absolute():
        return _ensure_inside_root(raw)
    # handle 'src/...'-style input gracefully
    parts = list(raw.parts)
    if parts and parts[0].lower() == FS_ROOT.name.lower():
        raw = FS_ROOT.joinpath(*parts[1:])
        return _ensure_inside_root(raw)
    return _ensure_inside_root(SESSION_CWD / raw)


def fs_rel(path: str | os.PathLike[str]) -> str:
    """Return a path relative to FS_ROOT ('.' for FS_ROOT itself)."""
    abs_path = session_abs(path)
    try:
        rel = abs_path.relative_to(FS_ROOT)
    except Exception:  # pragma: no cover
        rel = abs_path
    return "." if str(rel) == "" else str(rel).replace("\\", "/")


def change_working_directory(path: str) -> str:
    """Change SESSION_CWD within FS_ROOT; returns the new absolute path."""
    global SESSION_CWD
    new_abs = session_abs(path)
    if not new_abs.is_dir():
        raise NotADirectoryError(str(new_abs))
    SESSION_CWD = new_abs
    return str(SESSION_CWD)


def prefix_glob_session(pattern: str) -> str:
    """
    Normalize a glob pattern so it is rooted under SESSION_CWD relative
    to FS_ROOT. Guarantees recursive semantics for plain terms.
    """
    patt = (pattern or "").strip()
    if not any(ch in patt for ch in ("*", "?", "[")):
        patt = f"**/*{patt}*"
    elif patt.startswith("*."):
        patt = f"**/{patt}"

    base = fs_rel(".")
    if base and base != ".":
        if patt.startswith("./"):
            patt = patt[2:]
        patt = f"{base}/{patt}"
    return patt
