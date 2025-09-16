from __future__ import annotations

import asyncio
from typing import Any, List

# NOTE: fixed wrong import here (was: from app_cli_agent import Agent)
try:
    from agents import Agent as AgentsAgent  # type: ignore
    from agents.run_context import RunContextWrapper  # type: ignore
    from agents.mcp import MCPServerStdio  # type: ignore
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "Missing 'openai-agents'. Install:\n"
        "  pip install openai-agents\n"
        f"Details: {e}"
    )


async def list_tools(
    server: MCPServerStdio,
    agent: AgentsAgent,
    ctx: RunContextWrapper,
) -> List[str]:
    """
    Return concrete tool names from the MCP server.

    Supports both modern (ctx, agent) and legacy (no-arg) signatures.
    """
    meth = getattr(server, "list_tools", None)
    if meth is None:
        return []

    try:
        res = await meth(ctx, agent)
    except (TypeError, AttributeError):
        # Legacy signature
        res = await meth()

    if hasattr(res, "tools"):
        tools = getattr(res, "tools", []) or []
        return [getattr(t, "name", str(t)) for t in tools if t]
    if isinstance(res, list):
        return [getattr(t, "name", str(t)) for t in res if t]
    return []


async def call_tool(
    server: MCPServerStdio,
    name: str,
    params: dict,
    agent: AgentsAgent | None = None,
    ctx: RunContextWrapper | None = None,
) -> Any:
    """
    Call a tool robustly.

    Tries modern signature first; falls back to legacy if needed.
    """
    meth = getattr(server, "call_tool", None)
    if meth is None:
        raise RuntimeError("Server has no 'call_tool' method")

    try:
        if ctx is not None and agent is not None:
            return await meth(ctx, agent, name, params)
        raise TypeError
    except (TypeError, AttributeError):
        return await meth(name, params)


async def discover_tools_with_retry(
    server: MCPServerStdio,
    agent: AgentsAgent,
    ctx: RunContextWrapper,
    label: str,
    attempts: int = 5,
) -> List[str]:
    """Retry tool discovery with backoff (handles cold starts)."""
    for i in range(attempts):
        try:
            names = await list_tools(server, agent, ctx)
            if names:
                print(f"   ✓ {label}: {len(names)} tool(s)")
                return names
            print(f"   ⚠ {label}: no tools (attempt {i + 1})")
        except Exception as e:
            print(f"   ✗ {label} attempt {i + 1} failed: {e}")
        await asyncio.sleep(0.3 * (2 ** i))
    print(f"   ✗ {label}: discovery failed after {attempts} attempts")
    return []
