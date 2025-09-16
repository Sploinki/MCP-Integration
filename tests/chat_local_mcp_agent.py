# chat_local_mcp_agent_optimized.py
# Production-optimized natural-language CLI using two MCP servers:
#   1) Filesystem server (@modelcontextprotocol/server-filesystem)
#   2) Local FastMCP tools (fast_mcp_tools.py)
#
# OPTIMIZATION IMPROVEMENTS:
# - Enhanced tool discovery with robust error handling and retries
# - Streamlined tool calling with consistent name resolution
# - Improved intent parsing with comprehensive pattern matching
# - Better error reporting and debugging capabilities
# - Strict PEP 8 compliance with professional code structure
# - Modular design with clear separation of concerns

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    TYPE_CHECKING,
    cast,
)

if TYPE_CHECKING:  # pragma: no cover
    from openai import OpenAI as OpenAIClient

# Optional dependencies - graceful degradation for missing packages
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # Production environments may not have .env files - this is acceptable
    pass

try:
    from openai import OpenAI  # type: ignore
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore

try:
    from agents import Agent as AgentsAgent
    from agents.run_context import RunContextWrapper
    from agents.mcp import MCPServerStdio
    from agents.mcp.server import MCPServerStdioParams
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "Missing required 'openai-agents' package. Install with:\n"
        "  pip install openai-agents openai python-dotenv\n"
        f"Import error details: {e}"
    )

try:
    import config as _project_config  # Optional project-specific config.py
except ImportError:
    _project_config = None  # type: ignore[assignment]

HERE = Path(__file__).resolve().parent

# Tool discovery storage - maintains actual tool names from MCP servers
# FIXED: These now store the exact tool names returned by servers
DISCOVERED_FS_TOOLS: List[str] = []
DISCOVERED_LT_TOOLS: List[str] = []

# Configuration constants
FS_ROOT = Path(os.environ.get("MCP_ROOT", str(HERE))).resolve()
SESSION_CWD = FS_ROOT

# Global agent and context for MCP operations
GLOBAL_AGENT = AgentsAgent(
    name="CLI_Assistant",
    instructions=(
        "You are a helpful CLI assistant that uses MCP tools to fulfill "
        "user requests. Always prefer using available tools over asking "
        "users to execute shell commands manually. Provide clear, "
        "informative responses about file operations and system state."
    ),
)
RUN_CONTEXT = RunContextWrapper(context=None)


# ========== OpenAI Integration (Optional) ==========

def get_openai_client() -> Optional["OpenAIClient"]:
    """
    Create OpenAI client if API key and package are available.

    Returns:
        OpenAI client instance or None if unavailable
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key or OpenAI is None:
        return None

    try:
        return OpenAI(api_key=api_key)  # type: ignore[call-arg]
    except Exception:
        return None


def get_llm_response(
    prompt: str,
    max_tokens: int = 150,
) -> Optional[str]:
    """
    Get a concise response from GPT model for chat interactions.

    Args:
        prompt: User input to process
        max_tokens: Maximum response length

    Returns:
        AI response text or None if unavailable
    """
    client = get_openai_client()
    if not client:
        return None

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",  # Use available model
            messages=[
                {"role": "system", "content": "Be concise and helpful."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.7,
        )

        content = response.choices[0].message.content
        return content.strip() if content else None

    except Exception:
        return None


def explain_file_with_llm(path: str, content: str) -> Optional[str]:
    """
    Use the LLM to briefly explain what a file does.
    Returns a short bullet-point summary or None if LLM unavailable.
    """
    preview = content[:2500]
    prompt = (
        "Briefly explain what this file does. Keep it concise and useful.\n"
        "- Summarize the purpose, main flow, key functions/classes.\n"
        "- Note inputs/outputs, side effects, and entry points.\n"
        "- 3–6 bullet points max.\n\n"
        f"FILE: {path}\n"
        "-----\n"
        f"{preview}"
    )
    return get_llm_response(prompt, max_tokens=220)


# ========== MCP Server Factory Functions ==========

def _get_npx_command() -> str:
    """Get platform-appropriate npx command name."""
    return "npx.cmd" if os.name == "nt" else "npx"


def _find_local_filesystem_binary() -> Optional[str]:
    """
    Search for locally installed filesystem server binary.

    Returns:
        Path to binary if found, None otherwise
    """
    candidate_paths = [
        HERE / "node_modules" / ".bin" / "mcp-server-filesystem.cmd",
        HERE / "node_modules" / ".bin" / "mcp-server-filesystem",
        HERE / "node_modules" / ".bin" / "server-filesystem.cmd",
        HERE / "node_modules" / ".bin" / "server-filesystem",
    ]

    for path in candidate_paths:
        if path.exists() and path.is_file():
            return str(path)

    return None


def create_filesystem_server() -> MCPServerStdio:
    """
    Create and configure filesystem MCP server.

    Prefers project config override, falls back to standard setup.

    Returns:
        Configured MCPServerStdio instance
    """
    # Allow project-specific server configuration override
    if _project_config is not None:
        factory_func = getattr(
            _project_config,
            "create_filesystem_server",
            None,
        )
        if callable(factory_func):
            server = factory_func()
            print("🔧 FS server: using config.create_filesystem_server()")
            return cast(MCPServerStdio, server)

    # Standard filesystem server configuration
    local_binary = _find_local_filesystem_binary()
    if local_binary:
        command = local_binary
        arguments = [str(FS_ROOT)]
    else:
        command = _get_npx_command()
        arguments = [
            "-y",
            "@modelcontextprotocol/server-filesystem",
            str(FS_ROOT),
        ]

    print(f"🔧 FS server: {command} {' '.join(arguments)}")

    server_params = MCPServerStdioParams(
        command=command,
        args=arguments,
        cwd=str(HERE),
        encoding="utf-8",
        encoding_error_handler="replace",
    )

    return MCPServerStdio(params=server_params, cache_tools_list=True)


def create_local_tools_server() -> MCPServerStdio:
    """
    Create and configure local FastMCP tools server.
    """
    # Point to the *server* file, not the chat file.
    server_script = (
        Path(__file__).resolve().parents[1] / "tools" /
        "fast_mcp_tools.py"
    )
    python_executable = sys.executable
    arguments = ["-u", str(server_script)]  # unbuffered

    print(f"🔧 FastMCP server: {python_executable} {arguments}")

    server_params = MCPServerStdioParams(
        command=python_executable,
        args=arguments,
        cwd=str(server_script.parent),
        encoding="utf-8",
        encoding_error_handler="replace",
    )
    return MCPServerStdio(params=server_params, cache_tools_list=True)


# ========== MCP Tool Operations (FIXED) ==========

async def discover_server_tools(
    server: MCPServerStdio,
    server_name: str,
) -> List[str]:
    """
    Discover available tools from an MCP server with robust error handling.

    FIXED: Enhanced API compatibility and error reporting for debugging.

    Args:
        server: MCP server instance
        server_name: Human-readable server name for logging

    Returns:
        List of available tool names
    """
    list_method = getattr(server, "list_tools", None)
    if not list_method:
        print(f"   ⚠️  {server_name}: No list_tools method available")
        return []

    try:
        # Try modern API call with context and agent
        result = await list_method(RUN_CONTEXT, GLOBAL_AGENT)
        print(f"   ✅ {server_name}: Modern API call successful")
    except (TypeError, AttributeError):
        try:
            # Fallback to legacy API call
            result = await list_method()
            print(f"   ✅ {server_name}: Legacy API call successful")
        except Exception as error:
            print(
                f"   ❌ {server_name}: Both API calls failed - {error}"
            )
            return []
    except Exception as error:
        print(f"   ❌ {server_name}: Modern API call failed - {error}")
        return []

    # Parse response based on structure
    if hasattr(result, "tools"):
        tools_list = getattr(result, "tools", []) or []
        tool_names = [
            getattr(tool, "name", str(tool))
            for tool in tools_list
            if tool is not None
        ]
    elif isinstance(result, list):
        tool_names = [
            getattr(tool, "name", str(tool))
            for tool in result
            if tool is not None
        ]
    else:
        print(f"   ⚠️  {server_name}: Unexpected response format")
        tool_names = []

    return tool_names


async def execute_tool_call(
    server: MCPServerStdio,
    tool_name: str,
    parameters: Dict[str, Any],
) -> Any:
    """
    Execute a tool call on the specified MCP server.

    FIXED: Improved error handling and detailed logging for debugging.

    Args:
        server: MCP server instance
        tool_name: Name of tool to call
        parameters: Tool parameters

    Returns:
        Tool execution result

    Raises:
        RuntimeError: If tool execution fails
    """
    print(
        f"   → Executing tool '{tool_name}' with params: {parameters}"
    )

    call_method = getattr(server, "call_tool", None)
    if not call_method:
        raise RuntimeError("Server lacks call_tool method")

    try:
        # Try modern API call
        result = await call_method(
            RUN_CONTEXT,
            GLOBAL_AGENT,
            tool_name,
            parameters,
        )
        print(f"   ✅ Tool '{tool_name}' executed successfully")
        return result
    except (TypeError, AttributeError):
        try:
            # Fallback to legacy API call
            result = await call_method(tool_name, parameters)
            print(f"   ✅ Tool '{tool_name}' executed (legacy API)")
            return result
        except Exception as error:
            print(
                f"   ❌ Tool '{tool_name}' failed (legacy): {error}"
            )
            raise RuntimeError(
                f"Tool execution failed: {error}"
            ) from error
    except Exception as error:
        print(f"   ❌ Tool '{tool_name}' failed: {error}")
        raise RuntimeError(f"Tool execution failed: {error}") from error


async def discover_tools_with_retry(
    server: MCPServerStdio,
    server_name: str,
    max_attempts: int = 5,
) -> List[str]:
    """
    Discover tools with exponential backoff retry logic for cold starts.

    FIXED: Better retry strategy and comprehensive logging.

    Args:
        server: MCP server instance
        server_name: Human-readable server name
        max_attempts: Maximum retry attempts

    Returns:
        List of discovered tool names
    """
    for attempt in range(max_attempts):
        try:
            tool_names = await discover_server_tools(server, server_name)
            if tool_names:
                print(
                    f"   ✅ {server_name}: Discovered {len(tool_names)} tools"
                )
                return tool_names
            else:
                print(
                    f"   ⚠️  {server_name}: No tools found "
                    f"(attempt {attempt + 1})"
                )
        except Exception as error:
            print(
                f"   ❌ {server_name}: Discovery attempt "
                f"{attempt + 1} failed - {error}"
            )

        # Apply exponential backoff delay before retry
        if attempt < max_attempts - 1:
            delay_seconds = 0.5 * (2 ** attempt)
            print(
                f"   ⏳ Retrying in {delay_seconds:.1f} seconds..."
            )
            await asyncio.sleep(delay_seconds)

    print(
        f"   ❌ {server_name}: Tool discovery failed after "
        f"{max_attempts} attempts"
    )
    return []


def find_best_matching_tool(
    desired_tools: List[str],
    available_tools: List[str],
) -> Optional[str]:
    """
    Find the first available tool from a prioritized list of candidates.

    FIXED: Simple, reliable tool matching without semantic confusion.

    Args:
        desired_tools: Priority-ordered list of desired tool names
        available_tools: List of actually available tool names

    Returns:
        First matching tool name or None
    """
    for desired_tool in desired_tools:
        if desired_tool in available_tools:
            return desired_tool
    return None


# ========== Response Formatting Utilities ==========

def safe_truncate_text(text: str, max_length: int = 800) -> str:
    """Truncate text with ellipsis if it exceeds maximum length."""
    if not text:
        return ""
    return (text[:max_length] + "…") if len(text) > max_length else text


def safe_json_serialize(obj: Any) -> str:
    """Serialize object to JSON with fallback to string representation."""
    try:
        return json.dumps(obj, indent=2, ensure_ascii=False)
    except Exception:
        return str(obj)


def format_response_content(response_obj: Any) -> str:
    """
    Format various MCP response objects into human-readable text.

    FIXED: More robust formatting with comprehensive type handling.

    Args:
        response_obj: Response object from MCP tool call

    Returns:
        Formatted string representation
    """
    # Handle MCP tool responses with structured content
    if hasattr(response_obj, "content"):
        content_parts: List[str] = []
        content_items = getattr(response_obj, "content", []) or []

        for content_item in content_items:
            content_type = getattr(content_item, "type", "")

            if content_type in {"output_text", "text"}:
                text = getattr(content_item, "text", "")
                if text:
                    content_parts.append(str(text))

            elif content_type in {"output_json", "json"}:
                json_data = (
                    getattr(content_item, "json", None)
                    or getattr(content_item, "value", None)
                )
                if json_data is not None:
                    content_parts.append(
                        safe_json_serialize(json_data)
                    )

            elif content_type == "output_image":
                content_parts.append("[Image content]")

            elif content_type == "output_bytes":
                data_size = len(getattr(content_item, "data", b""))
                content_parts.append(
                    f"[Binary data: {data_size} bytes]"
                )

        if content_parts:
            return "\n".join(content_parts)

    # Handle file/directory listings
    if (
        isinstance(response_obj, list)
        and response_obj
        and isinstance(response_obj[0], dict)
    ):
        first_item = response_obj[0]
        if {"name", "type"} <= set(first_item.keys()):
            # Format as a table-like structure
            display_items = response_obj[:25]  # Limit for readability

            header = f"{'Name':<50} {'Type':<6} {'Size':>10}"
            separator = "-" * len(header)
            rows = [header, separator]

            for item in display_items:
                name = str(item.get("name", ""))[:48]
                item_type = str(item.get("type", ""))[:6]
                size = item.get("size", 0)
                rows.append(
                    f"{name:<50} {item_type:<6} {size:>10}"
                )

            if len(response_obj) > 25:
                rows.append(
                    f"... and {len(response_obj) - 25} more items"
                )

            return "\n".join(rows)

    # Handle dictionary responses with specific patterns
    if isinstance(response_obj, dict):
        # Directory tree visualization
        if "tree" in response_obj and "path" in response_obj:
            path = response_obj["path"]
            tree = response_obj["tree"]
            return f"Directory structure for '{path}':\n{tree}"

        # Search results formatting
        if (
            "results" in response_obj
            and "query" in response_obj
            and isinstance(response_obj.get("results"), list)
        ):
            query = response_obj.get("query", "")
            files_scanned = response_obj.get("files_scanned", 0)
            files_matched = len(response_obj.get("results", []))
            truncated = (
                " (results truncated)"
                if response_obj.get("truncated")
                else ""
            )

            header = (
                f"Search results for '{query}': {files_matched} "
                f"matches, {files_scanned} files scanned{truncated}"
            )

            result_lines = [header]
            for result in response_obj.get("results", [])[:30]:
                file_path = result.get("file", "")
                line_number = result.get("line", "")
                match_text = safe_truncate_text(
                    result.get("match", ""),
                    120,
                )
                result_lines.append(
                    f"  {file_path}:{line_number} — {match_text}"
                )

            return (
                "\n".join(result_lines)
                if len(result_lines) > 1
                else f"{header}\n  (no matches found)"
            )

        # Command execution results
        if any(
            key in response_obj for key in ["stdout", "stderr", "returncode"]
        ):
            return_code = response_obj.get("returncode", 0)
            command = response_obj.get("cmd", "")
            args_list = response_obj.get("args", [])
            args_str = " ".join(str(arg) for arg in args_list)

            output_lines = ["Command execution result:"]
            output_lines.append(
                f"  Command: {command} {args_str}".rstrip()
            )
            output_lines.append(f"  Exit code: {return_code}")

            if response_obj.get("stdout"):
                output_lines.append("\nStandard output:")
                output_lines.append(
                    safe_truncate_text(
                        response_obj["stdout"],
                        2000,
                    )
                )

            if response_obj.get("stderr"):
                output_lines.append("\nError output:")
                output_lines.append(
                    safe_truncate_text(
                        response_obj["stderr"],
                        1000,
                    )
                )

            return "\n".join(output_lines)

        # HTTP fetch results
        if {"url", "status"} <= set(response_obj.keys()):
            url = response_obj.get("url", "")
            status = response_obj.get("status", "")
            headers = response_obj.get("headers", {})
            content_type = headers.get("content-type", "unknown")
            body_preview = safe_truncate_text(
                response_obj.get("body_preview", ""),
                1200,
            )

            result_lines = [f"HTTP GET {url} → Status {status}"]
            result_lines.append(f"Content-Type: {content_type}")

            if body_preview:
                result_lines.append("\nResponse content preview:")
                result_lines.append(body_preview)

            return "\n".join(result_lines)

        # File operation success responses
        if response_obj.get("ok") and "bytes_written" in response_obj:
            file_path = response_obj.get("path", "")
            bytes_count = response_obj.get("bytes_written", 0)
            overwrite_flag = (
                " (overwritten)" if response_obj.get("overwrote") else " (new)"
            )
            return (
                f"✅ Wrote {bytes_count} bytes to {file_path}"
                f"{overwrite_flag}"
            )

        if response_obj.get("ok") and "deleted" in response_obj:
            deleted_path = response_obj.get("deleted", "")
            return f"✅ Successfully deleted: {deleted_path}"

        # File read results
        if (
            "path" in response_obj
            and "text" in response_obj
            and len(response_obj) <= 4
        ):
            file_path = response_obj["path"]
            file_text = response_obj["text"]

            metadata_info = []
            if "bytes_read" in response_obj:
                metadata_info.append(
                    f"{response_obj['bytes_read']} bytes"
                )
            if "encoding_used" in response_obj:
                metadata_info.append(
                    f"encoding: {response_obj['encoding_used']}"
                )

            header = f"File: {file_path}"
            if metadata_info:
                header += f" ({', '.join(metadata_info)})"

            return f"{header}\n\n{file_text}"

        # Working directory information
        if "cwd" in response_obj:
            current_dir = response_obj.get("cwd", "")
            project_root = response_obj.get("root", "")
            return (
                f"Current directory: {current_dir}\n"
                f"Project root: {project_root}"
            )

        # Error responses
        if "error" in response_obj:
            error_message = response_obj["error"]
            return f"❌ Error: {error_message}"

        # Default dictionary formatting
        return safe_json_serialize(response_obj)

    # Default string conversion for other types
    return str(response_obj)


def _parse_size_to_bytes(size_token: str) -> int:
    """Convert '56.70 KB' / '220 B' / '1.2 MB' → bytes (int)."""
    try:
        m = re.match(r'^\s*([\d.]+)\s*([KMGTP]?B)\s*$', size_token, re.I)
        if not m:
            return 0
        num = float(m.group(1))
        unit = m.group(2).upper()
        mult = {
            'B': 1,
            'KB': 1024,
            'MB': 1024**2,
            'GB': 1024**3,
            'TB': 1024**4,
        }.get(unit, 1)
        return int(num * mult)
    except Exception:
        return 0


def _parse_fs_listing_text(text: str) -> List[Dict[str, Any]]:
    """
    Parse @modelcontextprotocol/server-filesystem textual listing with lines
    like: '[FILE] name.ext    56.70 KB' → [{'name','type','size'}, ...]
    """
    items: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.rstrip()
        if not line.startswith('[FILE]'):
            continue
        m = re.search(r'\s([\d.]+\s*[KMGTP]?B)\s*$', line)
        if not m:
            continue
        size_token = m.group(1)
        size = _parse_size_to_bytes(size_token)
        # Extract the name between '[FILE]' and the trailing size token
        body = line[len('[FILE]'):].strip()
        name = body[: body.rfind(size_token)].rstrip()
        items.append({'name': name, 'type': 'file', 'size': size})
    return items


# ========== Path Resolution Utilities ==========

def resolve_absolute_path(relative_path: str) -> str:
    """
    Resolve path to absolute form within the filesystem root.

    Args:
        relative_path: Path relative to current session directory

    Returns:
        Absolute path string

    Raises:
        ValueError: If path escapes filesystem root
    """
    resolved_path = (SESSION_CWD / (relative_path or ".")).resolve()
    if FS_ROOT not in (resolved_path, *resolved_path.parents):
        raise ValueError("Path traversal outside project root denied")
    return str(resolved_path)


def resolve_relative_path(relative_path: str) -> str:
    """
    Resolve path relative to filesystem root for MCP filesystem server.

    Args:
        relative_path: Path relative to current session directory

    Returns:
        Path relative to filesystem root

    Raises:
        ValueError: If path escapes filesystem root
    """
    resolved_path = (SESSION_CWD / (relative_path or ".")).resolve()
    if FS_ROOT not in (resolved_path, *resolved_path.parents):
        raise ValueError("Path traversal outside project root denied")
    return str(resolved_path.relative_to(FS_ROOT))


def change_working_directory(target_directory: str) -> str:
    """
    Change session working directory within filesystem root bounds.

    Args:
        target_directory: Directory to change to

    Returns:
        New absolute working directory path

    Raises:
        ValueError: If path escapes filesystem root
    """
    global SESSION_CWD
    new_path = (SESSION_CWD / target_directory).resolve()
    if FS_ROOT not in (new_path, *new_path.parents):
        raise ValueError("Directory change outside project root denied")
    SESSION_CWD = new_path
    return str(SESSION_CWD)


# ========== Enhanced Intent Parsing ==========

def infer_file_extension(description_text: str) -> Optional[str]:
    """
    Infer appropriate file extension from natural language description.

    Args:
        description_text: Lowercase description text

    Returns:
        Suggested file extension or None
    """
    extension_keywords = {
        ".py": ["python", ".py", "py file", "script"],
        ".txt": ["text", ".txt", "txt file", "plain text"],
        ".md": ["markdown", ".md", "md file", "readme"],
        ".json": ["json", ".json", "configuration"],
        ".yml": ["yaml", ".yml", ".yaml", "config"],
        ".js": ["javascript", ".js", "js file"],
        ".html": ["html", ".html", "webpage", "web page"],
        ".css": ["css", ".css", "stylesheet"],
    }

    for extension, keywords in extension_keywords.items():
        if any(keyword in description_text for keyword in keywords):
            return extension

    return None


def resolve_partial_filename(filename_fragment: str) -> Optional[str]:
    """
    Attempt to resolve a partial filename to a complete file path.

    FIXED: Enhanced path resolution with multiple resolution strategies.

    Args:
        filename_fragment: Partial or complete filename

    Returns:
        Resolved file path or None if not found/ambiguous
    """
    if not filename_fragment or not filename_fragment.strip():
        return None

    fragment = (
        filename_fragment.strip().lower().replace("\\", "/")
    )

    # Strategy 1: Check if it's already a valid path
    try:
        direct_path = Path(fragment)
        if direct_path.exists() and direct_path.is_file():
            return str(direct_path)
    except (OSError, ValueError):
        pass

    # Strategy 2: Try with common file extensions
    common_extensions = [
        ".py",
        ".txt",
        ".md",
        ".json",
        ".yml",
        ".yaml",
        ".js",
        ".html",
        ".css",
    ]
    for extension in common_extensions:
        try:
            pattern_matches = list(
                Path(".").rglob(f"*{fragment}*{extension}")
            )
            if len(pattern_matches) == 1:
                return str(pattern_matches[0])
        except (OSError, ValueError):
            continue

    # Strategy 3: General fuzzy matching
    try:
        fuzzy_matches = [
            match
            for match in Path(".").rglob(f"*{fragment}*")
            if match.is_file()
        ]
        if len(fuzzy_matches) == 1:
            return str(fuzzy_matches[0])
    except (OSError, ValueError):
        pass

    return None


def parse_natural_language_intent(
    user_input: str,
) -> Tuple[str, Dict[str, Any]]:
    """
    Parse natural language input into structured intent and parameters.

    FIXED: Comprehensive pattern matching with improved accuracy.

    Args:
        user_input: Raw user input text

    Returns:
        Tuple of (intent_name, parameters_dict)
    """
    text = user_input.strip()
    text_lower = text.lower()

    # NEW: handle "largest/biggest file(s)" and "top N largest files"
    # Place this block RIGHT AFTER text_lower is defined.
    count_match = re.search(
        r'(?:top\s+)?(\d+)\s+(?:largest|biggest)\s+files?',
        text_lower,
    )
    if count_match:
        return "analyze_file_sizes", {
            "pattern": "**/*",
            "limit": int(count_match.group(1)),
        }

    if re.search(r'\b(?:largest|biggest)\s+file\b', text_lower):
        return "analyze_file_sizes", {"pattern": "**/*", "limit": 1}

    # Working directory queries
    if text_lower in {
        "pwd",
        "where am i",
        "current dir",
        "working directory",
        "show cwd",
    }:
        return "show_working_directory", {}

    # Directory navigation
    cd_match = re.match(r"cd\s+(.+)", text_lower)
    if cd_match:
        target_dir = cd_match.group(1).strip().strip('"\'')
        return "change_directory", {"path": target_dir}

    # File and directory listing
    listing_patterns = [
        "list files",
        "show files",
        "what files",
        "directory contents",
        "folder contents",
        "ls",
        "dir",
    ]
    if any(pattern in text_lower for pattern in listing_patterns):
        # Check for specific directory mention
        dir_match = re.search(
            r"(?:in|from|of)\s+([^\s\"']+)", text_lower
        )
        if dir_match:
            return "list_directory", {"path": dir_match.group(1)}

        # Check for file pattern
        pattern_match = re.search(r"\*\.[a-z0-9]+", text_lower)
        if pattern_match:
            return "query_files", {
                "pattern": f"**/{pattern_match.group(0)}"
            }

        # Infer extension from description
        extension = infer_file_extension(text_lower)
        if extension:
            return "query_files", {"pattern": f"**/*{extension}"}

        return "list_directory", {"path": "."}

    # Project structure requests
    structure_patterns = [
        "structure",
        "project structure",
        "tree",
        "directory tree",
        "file tree",
        "show tree",
    ]
    if any(pattern in text_lower for pattern in structure_patterns):
        return "show_directory_tree", {"path": "."}

    # File size analysis
    size_patterns = [
        "largest files",
        "biggest files",
        "file sizes",
        "large files",
    ]
    if any(pattern in text_lower for pattern in size_patterns):
        return "analyze_file_sizes", {
            "pattern": "**/*",
            "limit": 15,
        }

    # File creation with inline content
    create_match = re.search(
        r'(?:create|make).*?(?:file|document).*?["\']([^"\']+)["\'].*?'
        r'(?:with|containing).*?["\']([^"\']*)["\']',
        text_lower,
        re.IGNORECASE,
    )
    if create_match:
        return "write_file", {
            "path": create_match.group(1),
            "content": create_match.group(2),
        }

    # File explanation phrasing like: "what's in x.py"
    explain_in_match = re.search(
        r"what(?:'s| is)\s+(?:in|inside)\s+[\"']?([^\"']+)[\"']?",
        text_lower,
    )
    if explain_in_match:
        return "explain_file", {"path": explain_in_match.group(1).strip()}

    # File reading - enhanced pattern matching
    read_patterns = [
        r'(?:read|open|view|show|cat|display)\s+(?:file\s+)?["\']?'
        r'([^"\'\s]+)["\']?',
        r"what(?:'s| is)\s+(?:in|inside)\s+[\"']?([^\"']+)[\"']?",
        r'(?:contents?\s+of)\s+["\']?([^"\'\s]+)["\']?',
        r'show\s+me\s+["\']?([^"\'\s]+)["\']?',
    ]

    for pattern in read_patterns:
        match = re.search(pattern, text_lower)
        if match and not text_lower.endswith(("?", "directory", "folder")):
            file_path = match.group(1).strip()
            return "read_file", {"path": file_path}

    # File writing/creation
    write_patterns = [
        r'(?:write|create|make)\s+(?:a\s+)?(?:file|document)\s+'
        r'(?:named\s+|called\s+)?["\']?([^"\']+)["\']?',
        r'(?:save|write)\s+(?:to\s+)?["\']?([^"\']+)["\']?',
    ]

    for pattern in write_patterns:
        match = re.search(pattern, text_lower)
        if match and "with" in text_lower:
            file_path = match.group(1).strip()
            # Extract content from "with" clause
            content_match = re.search(
                r'with.*?["\']([^"\']*)["\']',
                text_lower,
            )
            content = content_match.group(1) if content_match else ""
            return "write_file", {"path": file_path, "content": content}

    # File deletion commands
    delete_match = re.search(
        r'(?:delete|remove|rm)\s+(?:the\s+)?(?:file\s+)?'
        r'["\']?([^"\']+)["\']?',
        text_lower,
    )
    if delete_match:
        file_path = delete_match.group(1).strip()
        return "delete_file", {"path": file_path}

    # Search and query operations - enhanced patterns
    search_patterns = [
        r'(?:search|find|grep|look for)\s+(.+)',
        r'files?\s+(?:that\s+)?(?:contain|with|matching)\s+(.+)',
    ]

    for pattern in search_patterns:
        match = re.search(pattern, text_lower)
        if match:
            search_query = match.group(1).strip().strip('"\'')
            return "search_content", {"pattern": search_query}

    # Command execution
    run_match = re.search(
        r'(?:run|execute)\s+(\S+)(?:\s+(.*))?',
        text_lower,
    )
    if run_match:
        command = run_match.group(1)
        args = (
            (run_match.group(2) or "").split()
            if run_match.group(2)
            else []
        )
        return "execute_command", {"cmd": command, "args": args}

    # URL fetching
    fetch_match = re.search(
        r'(?:fetch|get|download)\s+(\S+)',
        text_lower,
    )
    if fetch_match:
        url = fetch_match.group(1)
        return "fetch_url", {"url": url}

    # File explanation requests
    explain_match = re.search(
        r'(?:what\s+(?:does\s+)?|explain\s+)(\S+)(?:\s+do)?\??',
        text_lower,
    )
    if explain_match:
        file_path = explain_match.group(1)
        return "explain_file", {"path": file_path}

    # Simple greetings and chat
    greeting_pattern = (
        r'\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|'
        r'evening)|how\s+are\s+you)\s*[!.?]*\s*'
    )
    if re.fullmatch(greeting_pattern, text_lower):
        return "chat", {"text": text}

    # Default to chat for unrecognized input
    return "chat", {"text": text}

    # Default fallback for unrecognized input
    return "chat", {"text": "I didn't understand that request"}


# ========== Intent Execution Engine ==========

async def request_user_confirmation(prompt_message: str) -> bool:
    """
    Request user confirmation for potentially dangerous operations.

    Args:
        prompt_message: Message to display to user

    Returns:
        True if user confirms, False otherwise
    """
    try:
        response = input(f"{prompt_message} [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return response in {"y", "yes"}


async def execute_parsed_intent(
    filesystem_server: MCPServerStdio,
    local_tools_server: MCPServerStdio,
    intent_name: str,
    parameters: Dict[str, Any],
) -> Any:
    """
    Execute a parsed intent using available MCP tools.

    FIXED: Streamlined tool execution with reliable tool name resolution.

    Args:
        filesystem_server: Filesystem MCP server instance
        local_tools_server: Local tools MCP server instance
        intent_name: Name of intent to execute
        parameters: Intent parameters

    Returns:
        Execution result
    """
    print(
        f"📋 Executing intent: {intent_name} with params: {parameters}"
    )

    # Working directory operations
    if intent_name == "show_working_directory":
        return {"cwd": str(SESSION_CWD), "root": str(FS_ROOT)}

    if intent_name == "change_directory":
        new_directory = change_working_directory(parameters.get("path", "."))
        return {"cwd": new_directory}

    # Chat interactions
    if intent_name == "chat":
        user_text = parameters.get("text", "")

        # Try to get AI response if available
        ai_response = get_llm_response(user_text)
        if ai_response:
            return ai_response

        # Default helpful response
        return (
            "Hello! I'm your MCP-powered file management assistant. "
            "I can help you with:\n"
            "• File operations: 'read config.py', 'list files', "
            "'create file \"test.txt\" with \"content\"'\n"
            "• Project exploration: 'project structure', 'largest files'\n"
            "• Content search: 'search for TODO', 'find *.py files'\n"
            "• Directory navigation: 'cd src', 'pwd'"
        )

    # Directory tree visualization
    if intent_name == "show_directory_tree":
        path = parameters.get("path", ".")

        # Try filesystem server tree tool first
        tree_tool = find_best_matching_tool(
            ["directory_tree", "tree"],
            DISCOVERED_FS_TOOLS,
        )
        if tree_tool:
            try:
                result = await execute_tool_call(
                    filesystem_server,
                    tree_tool,
                    {"path": path},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   FS tree tool failed: {error}")

        # Fallback to local tools
        if "dir_tree" in DISCOVERED_LT_TOOLS:
            try:
                result = await execute_tool_call(
                    local_tools_server,
                    "dir_tree",
                    {
                        "path": path,
                        "max_depth": 3,
                        "max_entries": 200,
                    },
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   Local tree tool failed: {error}")

        return "Error: No directory tree visualization tools available"

    # File size analysis
    if intent_name == "analyze_file_sizes":
        limit = max(1, int(parameters.get("limit", 15)))

        # Try filesystem server with size information
        size_tool = find_best_matching_tool(
            ["list_directory_with_sizes"],
            DISCOVERED_FS_TOOLS,
        )
        if size_tool:
            try:
                result = await execute_tool_call(
                    filesystem_server,
                    size_tool,
                    {"path": "."},
                )
                # Case 1: structured list from FS server
                if isinstance(result, list):
                    files_only = [
                        item for item in result
                        if isinstance(item, dict)
                        and item.get("type") == "file"
                    ]
                    files_only.sort(
                        key=lambda x: int(x.get("size", 0)),
                        reverse=True,
                    )
                    top_files = files_only[:limit]
                    return format_response_content(top_files)

                # Case 2: textual listing from FS server → parse
                listing_text = (
                    result if isinstance(result, str)
                    else format_response_content(result)
                )
                parsed = _parse_fs_listing_text(listing_text or "")
                if parsed:
                    parsed.sort(key=lambda x: x["size"], reverse=True)
                    top_files = parsed[:limit]
                    return format_response_content(top_files)

                # Fallback: show whatever we got
                return format_response_content(result)

            except Exception as error:
                print(f"   FS size tool failed: {error}")

        # Fallback to local file query with sorting
        if "query_files" in DISCOVERED_LT_TOOLS:
            try:
                result = await execute_tool_call(
                    local_tools_server,
                    "query_files",
                    {"pattern": "**/*", "max_results": 2000},
                )
                if isinstance(result, list):
                    files_only = [
                        item for item in result
                        if isinstance(item, dict)
                        and item.get("type") == "file"
                    ]
                    files_only.sort(
                        key=lambda x: int(x.get("size", 0)),
                        reverse=True,
                    )
                    top_files = files_only[:limit]
                    return format_response_content(top_files)
                return format_response_content(result)
            except Exception as error:
                print(f"   Local file query failed: {error}")

        return "Error: No file size analysis tools available"

    # Directory listing
    if intent_name == "list_directory":
        path = parameters.get("path", ".")

        # Try filesystem server listing tools
        list_tool = find_best_matching_tool(
            ["list_directory_with_sizes", "list_directory", "list"],
            DISCOVERED_FS_TOOLS,
        )
        if list_tool:
            try:
                result = await execute_tool_call(
                    filesystem_server,
                    list_tool,
                    {"path": path},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   FS listing tool failed: {error}")

        # Fallback to local tools
        if "list_directory" in DISCOVERED_LT_TOOLS:
            try:
                result = await execute_tool_call(
                    local_tools_server,
                    "list_directory",
                    {"path": path},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   Local listing tool failed: {error}")

        return "Error: No directory listing tools available"

    # File reading operations
    if intent_name == "read_file":
        target_file = parameters["path"]

        # Attempt to resolve partial file paths
        if not target_file or not Path(target_file).exists():
            resolved_path = resolve_partial_filename(target_file or "")
            if resolved_path:
                target_file = resolved_path
                print(f"   → Resolved file path to: {target_file}")

        # Try filesystem read tools
        read_tool = find_best_matching_tool(
            ["read_text_file", "read_file"],
            DISCOVERED_FS_TOOLS,
        )
        if read_tool:
            try:
                result = await execute_tool_call(
                    filesystem_server,
                    read_tool,
                    {"path": target_file},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   FS read tool failed: {error}")

        # Fallback to local tools
        if "read_text" in DISCOVERED_LT_TOOLS:
            try:
                result = await execute_tool_call(
                    local_tools_server,
                    "read_text",
                    {"path": target_file},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   Local read tool failed: {error}")

        return f"Error: Unable to read file '{target_file}'"

    # File writing operations
    if intent_name == "write_file":
        file_path = parameters.get("path", "")
        file_content = parameters.get("content", "")

        if not file_path:
            return "Error: File path not specified"

        # Try filesystem write tools first
        write_tool = find_best_matching_tool(
            ["write_file", "write"],
            DISCOVERED_FS_TOOLS,
        )
        if write_tool:
            try:
                result = await execute_tool_call(
                    filesystem_server,
                    write_tool,
                    {"path": file_path, "content": file_content},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   FS write tool failed: {error}")

        # Fallback to local tools
        if "write_text" in DISCOVERED_LT_TOOLS:
            try:
                result = await execute_tool_call(
                    local_tools_server,
                    "write_text",
                    {
                        "path": file_path,
                        "content": file_content,
                        "overwrite": True,
                    },
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   Local write tool failed: {error}")

        return "Error: No file writing tools available"

    # File deletion operations
    if intent_name == "delete_file":
        file_path = parameters.get("path", "")
        if not file_path:
            return "Error: File path not specified"

        # Confirm destructive operation
        confirmed = await request_user_confirmation(
            f"Delete '{file_path}'?"
        )
        if not confirmed:
            return "Operation cancelled by user"

        # Try filesystem delete tools
        delete_tool = find_best_matching_tool(
            ["delete_file", "delete", "remove_file", "remove"],
            DISCOVERED_FS_TOOLS,
        )
        if delete_tool:
            try:
                result = await execute_tool_call(
                    filesystem_server,
                    delete_tool,
                    {"path": file_path},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   FS delete tool failed: {error}")

        # Fallback to local tools
        if "delete_path" in DISCOVERED_LT_TOOLS:
            try:
                result = await execute_tool_call(
                    local_tools_server,
                    "delete_path",
                    {"path": file_path},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   Local delete tool failed: {error}")

        return "Error: No file deletion tools available"

    # File and content search
    if intent_name in ["search_content", "query_files"]:
        search_pattern = parameters.get("pattern", "")
        if not search_pattern:
            return "Error: Search pattern not specified"

        # Enhance pattern for better matching
        if not any(
            char in search_pattern for char in ("*", "?", "[")
        ):
            search_pattern = f"**/*{search_pattern}*"
        elif search_pattern.startswith("*."):
            search_pattern = f"**/{search_pattern}"

        # Try filesystem search tools
        search_tool = find_best_matching_tool(
            ["search_files", "query", "glob"],
            DISCOVERED_FS_TOOLS,
        )
        if search_tool:
            try:
                result = await execute_tool_call(
                    filesystem_server,
                    search_tool,
                    {"path": ".", "pattern": search_pattern},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   FS search tool failed: {error}")

        # Try text search for content queries
        if (
            "search_text" in DISCOVERED_LT_TOOLS
            and "*" not in search_pattern
            and "?" not in search_pattern
        ):
            try:
                result = await execute_tool_call(
                    local_tools_server,
                    "search_text",
                    {"query": search_pattern, "max_results": 500},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   Local text search failed: {error}")

        # Fallback to file pattern query
        if "query_files" in DISCOVERED_LT_TOOLS:
            try:
                result = await execute_tool_call(
                    local_tools_server,
                    "query_files",
                    {"pattern": search_pattern, "max_results": 500},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   Local file query failed: {error}")

        return "Error: No search tools available"

    # Command execution
    if intent_name == "execute_command":
        command = parameters.get("cmd", "")
        arguments = parameters.get("args", [])

        if not command:
            return "Error: No command specified"

        # Confirm potentially risky operation
        cmd_string = f"{command} {' '.join(arguments)}".strip()
        confirmed = await request_user_confirmation(
            f"Execute '{cmd_string}'?"
        )
        if not confirmed:
            return "Command execution cancelled by user"

        if "run_command" in DISCOVERED_LT_TOOLS:
            try:
                result = await execute_tool_call(
                    local_tools_server,
                    "run_command",
                    {"cmd": command, "args": arguments},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   Command execution failed: {error}")
                return f"Error: Command execution failed - {error}"

        return "Error: No command execution tools available"

    # URL fetching
    if intent_name == "fetch_url":
        url = parameters.get("url", "")
        if not url:
            return "Error: No URL specified"

        # Confirm network operation
        confirmed = await request_user_confirmation(
            f"Fetch content from '{url}'?"
        )
        if not confirmed:
            return "URL fetch cancelled by user"

        if "fetch" in DISCOVERED_LT_TOOLS:
            try:
                result = await execute_tool_call(
                    local_tools_server,
                    "fetch",
                    {"url": url, "timeout": 15.0, "max_bytes": 65536},
                )
                return format_response_content(result)
            except Exception as error:
                print(f"   URL fetch failed: {error}")
                return f"Error: URL fetch failed - {error}"

        return "Error: No URL fetching tools available"

    # File explanation with AI assistance
    if intent_name == "explain_file":
        target_file = parameters.get("path", "")
        if not target_file:
            return "Error: No file path specified"

        # Resolve partial paths
        if not Path(target_file).exists():
            resolved_path = resolve_partial_filename(target_file)
            if resolved_path:
                target_file = resolved_path

        # Read the file first
        read_tool = find_best_matching_tool(
            ["read_text_file", "read_file"],
            DISCOVERED_FS_TOOLS,
        )
        if read_tool:
            try:
                file_result = await execute_tool_call(
                    filesystem_server, read_tool, {"path": target_file}
                )
                file_content = format_response_content(file_result)

                # Use the helper you added in Step 1
                explanation = explain_file_with_llm(target_file, file_content)

                if explanation:
                    return (
                        f"File analysis for '{target_file}':\n\n{explanation}"
                    )
                else:
                    return (
                        f"File contents for '{target_file}':\n\n{file_content}"
                    )

            except Exception as error:
                return (
                    f"Error: Unable to read file '{target_file}' - {error}"
                )

        return "Error: No file reading tools available for explanation"

    # Unrecognized intent fallback
    return (
        "I didn't understand that request. Try these commands:\n"
        "• File operations: 'read filename.py', 'list files', "
        "'create file \"test.txt\" with \"content\"'\n"
        "• Project exploration: 'project structure', 'largest files'\n"
        "• Content search: 'search for TODO', 'find *.py files'\n"
        "• Directory navigation: 'cd directory', 'pwd'"
    )


# ========== Application Initialization ==========

def create_startup_banner() -> str:
    """Generate informative startup banner with usage examples."""
    example_commands = [
        "'list files' or 'show python files'",
        "'read config.py' or 'what's in that file'",
        "'create file \"demo.txt\" with \"Hello World\"'",
        "'project structure' or 'largest files'",
        "'search for TODO' or 'find *.py files'",
    ]

    usage_tip = "Try commands like: " + ", ".join(example_commands)

    if get_openai_client():
        return (
            "💬 MCP File Management Assistant (with AI support)\n"
            f"Type 'exit' to quit. {usage_tip}"
        )
    else:
        return (
            "💬 MCP File Management Assistant (no AI available)\n"
            f"Type 'exit' to quit. {usage_tip}"
        )


async def initialize_and_discover_tools(
    filesystem_server: MCPServerStdio,
    local_tools_server: MCPServerStdio,
) -> None:
    """
    Initialize MCP servers and discover available tools.

    FIXED: Simplified tool discovery that populates global tool lists.

    Args:
        filesystem_server: Filesystem MCP server instance
        local_tools_server: Local tools MCP server instance
    """
    global DISCOVERED_FS_TOOLS, DISCOVERED_LT_TOOLS

    print("🔍 Discovering available MCP tools...")

    # Discover filesystem server tools
    fs_tool_names = await discover_tools_with_retry(
        filesystem_server,
        "Filesystem server",
    )
    DISCOVERED_FS_TOOLS.clear()
    DISCOVERED_FS_TOOLS.extend(fs_tool_names)

    # Discover local tools server tools
    lt_tool_names = await discover_tools_with_retry(
        local_tools_server,
        "Local tools server",
    )
    DISCOVERED_LT_TOOLS.clear()
    DISCOVERED_LT_TOOLS.extend(lt_tool_names)

    # Report discovery results
    if DISCOVERED_FS_TOOLS:
        print(
            "✅ Filesystem server tools: "
            + ", ".join(sorted(DISCOVERED_FS_TOOLS))
        )
    else:
        print("⚠️ No filesystem server tools discovered")

    if DISCOVERED_LT_TOOLS:
        print(
            "✅ Local tools server tools: "
            + ", ".join(sorted(DISCOVERED_LT_TOOLS))
        )
    else:
        print("⚠️ No local tools server tools discovered")

    print()  # Blank line for readability


# ========== Main Application Entry Point ==========

async def main() -> None:
    """
    Main application entry point with comprehensive error handling.

    FIXED: Enhanced startup sequence and graceful shutdown handling.
    """
    print(create_startup_banner() + "\n")

    # Initialize filesystem MCP server
    print("🚀 Starting filesystem MCP server...")
    filesystem_server = create_filesystem_server()
    try:
        await filesystem_server.__aenter__()
        print("✅ Filesystem server initialized successfully")
    except Exception as error:
        print("❌ Filesystem server failed to start")
        print("   Check the command shown above (🔧 FS server)")
        print(f"   Error details: {error}")
        print(
            "   Install with: npx -y "
            "@modelcontextprotocol/server-filesystem"
        )
        return

    # Initialize local tools MCP server
    print("🚀 Starting local tools MCP server...")
    local_tools_server = create_local_tools_server()
    try:
        await local_tools_server.__aenter__()
        print("✅ Local tools server initialized successfully")
    except Exception as error:
        print("❌ Local tools server failed to start")
        print("   Check the command shown above (🔧 FastMCP server)")
        print(f"   Error details: {error}")
        print("   Install with: pip install fastmcp httpx")
        await filesystem_server.__aexit__(None, None, None)
        return

    try:
        # Discover available tools from both servers
        await initialize_and_discover_tools(
            filesystem_server,
            local_tools_server,
        )

        if not DISCOVERED_FS_TOOLS and not DISCOVERED_LT_TOOLS:
            print("⚠️ No tools discovered from either MCP server!")
            print("   The assistant will have limited functionality")

        print("🎯 Ready for commands! Type your requests below.\n")

    except Exception as error:
        print(
            "⚠️ Tool discovery error (continuing with "
            f"degraded functionality): {error}\n"
        )

    # Main interactive loop
    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n👋 Goodbye!")
                break

            if not user_input:
                continue

            if user_input.lower() in {"exit", "quit", "bye", "goodbye"}:
                print("👋 Goodbye!")
                break

            try:
                # Parse user intent and execute
                intent, params = parse_natural_language_intent(user_input)
                result = await execute_parsed_intent(
                    filesystem_server,
                    local_tools_server,
                    intent,
                    params,
                )

                if result is not None:
                    output_text = (
                        result
                        if isinstance(result, str)
                        else format_response_content(result)
                    )
                    print(output_text)
                    print()  # Extra spacing for readability

            except Exception as error:
                print(f"❌ Execution error: {error}")
                # Provide debugging information for tool-related failures
                if "tool" in str(error).lower():
                    print(
                        f"   Available FS tools: {DISCOVERED_FS_TOOLS}"
                    )
                    print(
                        f"   Available local tools: {DISCOVERED_LT_TOOLS}"
                    )
                print()

    finally:
        # Clean shutdown sequence
        print("🔄 Shutting down MCP servers...")

        try:
            await local_tools_server.__aexit__(None, None, None)
            print("✅ Local tools server stopped")
        except Exception as error:
            print(f"⚠️ Error stopping local tools server: {error}")

        try:
            await filesystem_server.__aexit__(None, None, None)
            print("✅ Filesystem server stopped")
        except Exception as error:
            print(f"⚠️ Error stopping filesystem server: {error}")


if __name__ == "__main__":
    asyncio.run(main())
