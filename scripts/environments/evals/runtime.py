"""The episode record, HTTP contract, downloads and one-tool agent loop shared by the benchmark adapters."""

import hashlib
import json
import os
import re
import shutil
from argparse import Namespace
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

THINKING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
    "max_tokens": 8192,
}
HEALTH_FIELDS = (
    "turns",
    "tool_calls",
    "malformed_tool_calls",
    "unparsed_tool_calls",
    "invalid_arguments",
    "hit_limits",
)
# Tool-call markup left in the content means the server's parser did not recognize a call.
UNPARSED_CALL = re.compile(r"<tool_call\b|<function[= >]|\[TOOL_CALLS\]", re.IGNORECASE)
# Container flags every benchmark sandbox shares; each adds its own process and memory limits.
DOCKER_ISOLATION = ("--pull=never", "--network=none", "--security-opt=no-new-privileges", "--cap-drop=ALL")
_RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_ATTEMPTS = 4

# One call's verdict: the tool observation and whether the episode ends with it.
ToolResult = tuple[str, bool]


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_pinned(url: str, path: Path, sha256: str) -> Path:
    """Return `path`, downloading `url` there first if absent; raise unless its SHA-256 is `sha256`."""
    if path.is_file():
        if sha256_file(path) != sha256:
            raise ValueError(f"checksum mismatch for {path}; remove the bad copy before retrying")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        with urlopen(url, timeout=120) as source:
            shutil.copyfileobj(source, tmp)
        tmp.flush()
        temporary_path = Path(tmp.name)
        if sha256_file(temporary_path) != sha256:
            raise ValueError(f"checksum mismatch for {url}")
        temporary_path.replace(path)
    return path


def _append_json(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


class Run:
    def __init__(self, args: Namespace, benchmark: str, version: str):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
            raise ValueError("run name must be a single path component")
        endpoint = urlsplit(args.endpoint)
        if endpoint.scheme not in ("http", "https") or not endpoint.hostname:
            raise ValueError("--endpoint must be an HTTP(S) API base, typically ending in /v1")
        if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            raise ValueError("use OPENAI_API_KEY instead of putting credentials or query parameters in --endpoint")
        self.sampling = {**THINKING, **(args.sampling or {})}
        if self.sampling.keys() != THINKING.keys():
            raise ValueError(f"sampling overrides must use fields from {', '.join(THINKING)}")
        if self.sampling["max_tokens"] < 1:
            raise ValueError("max_tokens must be positive")
        self.args = args
        self.max_workers = args.max_workers
        self.out = args.output_root / benchmark / args.run_name
        self.out.mkdir(parents=True)
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY') or 'local'}",
        }
        self.benchmark = benchmark
        self.version = version
        self.started = monotonic()
        self._lock = Lock()
        self._ids: set[str] = set()
        self._passed = 0
        self._health: Counter[str] = Counter(dict.fromkeys(HEALTH_FIELDS, 0))
        self.details: dict = {}
        self._requests = 0
        self._request_errors = 0
        self._retries = 0

    @property
    def ids(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._ids)

    def append_json(self, path: Path, value: dict) -> None:
        with self._lock:
            _append_json(path, value)

    def _record_request_error(self) -> None:
        with self._lock:
            self._request_errors += 1

    def complete(self, messages: list[dict], tools: list[dict] | None = None, **body) -> dict:
        """Return the raw API object and retain the response before interpreting it.

        Retries a connection failure, timeout, or HTTP 408/429/5xx with exponential backoff; every attempt is
        kept in responses.jsonl.
        """
        payload = {"model": self.args.model, **self.sampling, "messages": messages, **body}
        if tools is not None:
            payload["tools"] = tools
        with self._lock:
            self._requests += 1
            request_id = self._requests
        request = Request(
            self.args.endpoint.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, allow_nan=False).encode(),
            headers=self.headers,
        )
        for attempt in range(1, _ATTEMPTS + 1):
            started = monotonic()
            try:
                with urlopen(request, timeout=self.args.timeout) as response:
                    data = json.load(response)
            except HTTPError as error:
                record = {"status": error.code, "body": error.read(8192).decode(errors="replace")}
                failure = RuntimeError(f"chat completions returned HTTP {error.code}; see responses.jsonl")
                failure.__cause__ = error
                transient = error.code in _RETRY_STATUS
            except (URLError, TimeoutError, ConnectionError) as error:
                record, failure, transient = {"error": str(error)}, error, True
            except (OSError, ValueError) as error:
                record, failure, transient = {"error": str(error)}, error, False
            else:
                break
            self.append_json(self.out / "responses.jsonl", {"request": request_id, "attempt": attempt, **record})
            if not transient or attempt == _ATTEMPTS:
                self._record_request_error()
                raise failure
            with self._lock:
                self._retries += 1
            sleep(2**attempt)
        self.append_json(
            self.out / "responses.jsonl",
            {"request": request_id, "seconds": round(monotonic() - started, 3), "response": data},
        )
        if not isinstance(data, dict) or not data.get("choices"):
            self._record_request_error()
            raise RuntimeError("chat completions response has no choices; see responses.jsonl")
        return data

    def record(self, item: dict, *, requests: int = 0) -> None:
        """Append one graded episode; count requests here only when made by a separate harness."""
        item_id = str(item["id"])
        with self._lock:
            if item_id in self._ids:
                raise ValueError(f"duplicate episode id {item_id}")
            _append_json(self.out / "episodes.jsonl", item)
            self._ids.add(item_id)
            self._passed += int(item["passed"])
            self._health.update(item["health"])
            self._requests += requests

    def finish(self, error: str | None) -> dict:
        """Summarize the run after its workers have exited."""
        count = len(self._ids)
        summary = {
            "benchmark": self.benchmark,
            "benchmark_version": self.version,
            "benchmark_details": self.details,
            "model": self.args.model,
            "endpoint": self.args.endpoint,
            "run_name": self.args.run_name,
            "seed": self.args.seed,
            "sampling": self.sampling,
            "requested_limit": self.args.limit,
            "max_turns": self.args.max_turns,
            "max_workers": self.max_workers,
            "request_timeout_seconds": self.args.timeout,
            "episodes": count,
            "passed": self._passed,
            "accuracy": self._passed / count if count else None,
            "agent_health": dict(self._health),
            "requests_observed": self._requests,
            "request_errors_observed": self._request_errors,
            "request_retries_observed": self._retries,
            "wall_seconds": round(monotonic() - self.started, 3),
            "status": "incomplete" if error else "complete",
            "error": error,
        }
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary


def _parse_call(call: object, tool: dict, health: dict) -> dict | str:
    """Return a call's string arguments, or the observation that tells the model how to call `tool`."""
    function = tool["function"]
    usage = (
        f"Call {function['name']} with a JSON object of string fields {', '.join(function['parameters']['required'])}."
    )
    try:
        arguments = json.loads(call["function"]["arguments"])
    except (KeyError, TypeError, ValueError):
        health["malformed_tool_calls"] += 1
        return usage
    if (
        call.get("type") != "function"
        or call["function"].get("name") != function["name"]
        or not isinstance(arguments, dict)
        or set(arguments) != set(function["parameters"]["required"])
        or not all(isinstance(value, str) for value in arguments.values())
    ):
        health["invalid_arguments"] += 1
        return usage
    return arguments


def play_tool_episode(
    run: Run, messages: list[dict], tool: dict, execute: Callable[[dict, dict], ToolResult]
) -> tuple[list[dict], dict]:
    """Chat with one native tool until the model stops calling it, `execute` ends the episode, or turns run out.

    `execute(arguments, health)` runs one well-formed call and returns the observation and whether to stop.
    Returns the transcript, with each reply's usage and latency under `extra`, and the health counters.
    """
    messages = messages.copy()
    transcript = messages.copy()
    health = dict.fromkeys(HEALTH_FIELDS, 0)
    for _ in range(run.args.max_turns):
        started = monotonic()
        reply = run.complete(messages, tools=[tool], parallel_tool_calls=False)
        choice = reply["choices"][0]
        assistant = choice["message"]
        finish = choice["finish_reason"]
        transcript.append(
            {
                **assistant,
                "extra": {
                    "response": {"usage": reply.get("usage"), "choices": [{"finish_reason": finish}]},
                    "seconds": round(monotonic() - started, 3),
                },
            }
        )
        health["turns"] += 1
        health["hit_limits"] |= finish == "length"
        calls = assistant.get("tool_calls")
        if calls is None or calls == []:
            content = assistant.get("content") or ""
            health["unparsed_tool_calls"] += finish == "tool_calls" or (
                isinstance(content, str) and bool(UNPARSED_CALL.search(content))
            )
            break
        if not isinstance(calls, list):
            health["tool_calls"] += 1
            health["malformed_tool_calls"] += 1
            break
        health["tool_calls"] += len(calls)
        if any(not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"] for call in calls):
            health["malformed_tool_calls"] += 1
            break
        if finish == "length":
            break
        messages.append({key: assistant[key] for key in ("role", "content", "tool_calls") if key in assistant})
        for call in calls:
            arguments = _parse_call(call, tool, health)
            output, done = (arguments, False) if isinstance(arguments, str) else execute(arguments, health)
            observation = {"role": "tool", "tool_call_id": call["id"], "content": output}
            messages.append(observation)
            transcript.append(observation)
            if done:
                return transcript, health
    else:
        health["hit_limits"] = 1
    return transcript, health
