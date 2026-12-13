"""Meridian's managed Bash tool protocol over an episode shell jail."""

# The schema and result wording follow haowjy/meridian-cli managed-bash (Apache-2.0).
import math
import re
from collections.abc import Callable

from halo.environments.sandbox.bubblewrap import BubblewrapSession
from halo.environments.sandbox.limits import SHELL_FOREGROUND_MAX_MINUTES
from halo.environments.sandbox.results import SandboxAgentFault
from halo.environments.tools.definitions import NativeTool, ToolParameter

DEFAULT_TIMEOUT_MIN = 4
_SECONDS_PER_MINUTE = 60
_WAIT_SECONDS = 55 * 60
_ACTIONS = ("list", "output", "kill", "wait", "detach")
BASH_SNIPPET = (
    f"Run shell commands; a foreground command still running after {DEFAULT_TIMEOUT_MIN} minutes is backgrounded "
    "and a completion notice follows (fetch the result with bash_manage). Use background=true from the start for "
    "servers and long-running work."
)
MANAGE_SNIPPET = "Manage background bash tasks with actions list, output, kill, wait, and detach."


def _outcome(label: str, row: dict, output: str = "") -> str:
    code = row["returncode"]
    status = row["status"]
    heading = f"{label}: {status}" + (f" (exit code {code})" if code is not None else "")
    text = f"{heading}\n{output}" if output else heading
    if message := row["cpu_limit_message"]:
        text += f"\n\n{message}"
    if status == "killed" or code not in (None, 0):
        raise RuntimeError(text)
    return text


def _rows(rows: list[dict]) -> str:
    if not rows:
        return "No managed bash tasks."
    lines = [f"{'ID':<10} {'STATE':<12} {'DUR':<8} COMMAND"]
    for row in rows:
        state = row["status"]
        if state == "exited" and row["returncode"]:
            state = f"exited({row['returncode']})"
        minutes, seconds = divmod(int(row["duration"]), 60)
        command = " ".join(row["command"].splitlines())[:60]
        lines.append(f"{row['bash_id']:<10} {state:<12} {f'{minutes}m{seconds:02}s':<8} {command}")
    return "\n".join(lines)


def managed_bash_notices(session: BubblewrapSession) -> str:
    try:
        rows = session.shell_notices()
    except SandboxAgentFault as exc:
        session.stop_shell()
        return f"Managed bash: {exc}. Its jobs were stopped."
    lines = []
    for row in rows:
        bash_id = row["bash_id"]
        minutes, seconds = divmod(int(row["duration"]), 60)
        code = f"exit {row['returncode']}, " if row["status"] == "exited" else ""
        limit = f"{message}\n" if (message := row["cpu_limit_message"]) else ""
        lines.append(
            f"Background bash {bash_id} {row['status']} ({code}{minutes}m{seconds:02}s).\n"
            f'{limit}Full output: bash_manage({{action: "output", bash_id: "{bash_id}"}})'
        )
    return "\n\n".join(lines)


def build_managed_bash_tools(session_getter: Callable[[], BubblewrapSession]) -> tuple[NativeTool, NativeTool]:
    """Register the model-facing Meridian Bash pair, without a terminal or cross-agent jobs."""

    def bash(command: str, timeout_min: float = DEFAULT_TIMEOUT_MIN, background: bool = False) -> str:
        if not 1 <= timeout_min <= SHELL_FOREGROUND_MAX_MINUTES:
            raise ValueError(f"timeout_min must be between 1 and {SHELL_FOREGROUND_MAX_MINUTES}")
        minutes = math.floor(timeout_min)
        seconds = minutes * _SECONDS_PER_MINUTE
        result = session_getter().shell_exchange(
            0 if background else seconds, op="execute", command=command, seconds=seconds, background=background
        )
        if "error" in result:
            raise RuntimeError(result["error"])
        if bash_id := result.get("bash_id"):
            if background:
                return f"{bash_id}: started"
            return (
                f"{bash_id}: backgrounded\n"
                f"Command exceeded timeout_min={minutes} and was moved to the background as {bash_id}. "
                "It is still running; a completion notice will follow. Get its result with bash_manage "
                f"(action='wait' or 'output', bash_id='{bash_id}'). Do not run the command again."
            )
        return _outcome("command", result, result["output"])

    def manage(action: str, bash_id: str = "", include_completed: bool = False) -> str:
        if action not in _ACTIONS:
            raise ValueError(f"unsupported action: {action}")
        bash_id = bash_id.strip()
        if action != "list":
            if not bash_id:
                raise ValueError(f"bash_id is required for action '{action}'")
            if not re.fullmatch(r"b-[0-9a-f]{8}", bash_id):
                raise ValueError(f"unsupported id: {bash_id}")
        result = session_getter().shell_exchange(
            _WAIT_SECONDS if action == "wait" else 0,
            op="manage",
            action=action,
            bash_id=bash_id,
            include_completed=include_completed,
        )
        if "error" in result:
            raise RuntimeError(result["error"])
        if action == "list":
            return _rows(result["rows"])
        if action == "kill":
            return f"{bash_id} killed"
        if action == "detach":
            return f"{bash_id} detached from quiescence tracking."
        if action == "wait" and result["status"] == "running":
            return (
                f"{bash_id}: running\nStill running after {_WAIT_SECONDS // 60} minutes. "
                "Call bash_manage(action='wait') again, or bash_manage(action='kill') to terminate."
            )
        return _outcome(bash_id, result, result["output"])

    bash_tool = NativeTool(
        name="bash",
        description=(
            f"Run a shell command. A foreground command still running after timeout_min (default {DEFAULT_TIMEOUT_MIN}, "
            f"max {SHELL_FOREGROUND_MAX_MINUTES}) is moved to the background and a completion notice follows; fetch the result "
            "with bash_manage. Use background=true from the start for servers and other long-running work. "
            "bash_manage inspects background tasks."
        ),
        parameters=[
            ToolParameter("command", "string", ""),
            ToolParameter("timeout_min", "number", "", required=False),
            ToolParameter("background", "boolean", "", required=False),
        ],
        handler=bash,
    )
    schema = bash_tool.to_openai_schema()["function"]["parameters"]
    schema["properties"]["timeout_min"].update(minimum=1, maximum=SHELL_FOREGROUND_MAX_MINUTES)
    bash_tool.input_schema = schema
    return bash_tool, NativeTool(
        name="bash_manage",
        description="List, inspect, wait for, kill, or detach Meridian-managed background bash tasks.",
        parameters=[
            ToolParameter("action", "string", "", enum=list(_ACTIONS)),
            ToolParameter("bash_id", "string", "", required=False),
            ToolParameter("include_completed", "boolean", "", required=False),
        ],
        handler=manage,
    )
