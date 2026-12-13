"""Run Gorilla's BFCL v3 multi-turn simulator through native chat tool calls."""

import json
import keyword
import math
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from bfcl_eval._llm_response_generation import process_multi_turn_test_case
from bfcl_eval.constants.eval_config import POSSIBLE_ANSWER_PATH, PROMPT_PATH
from bfcl_eval.eval_checker.eval_runner import multi_turn_runner
from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
from bfcl_eval.model_handler.base_handler import BaseHandler
from bfcl_eval.model_handler.model_style import ModelStyle
from bfcl_eval.utils import load_file
from jsonschema import Draft202012Validator

from .runtime import HEALTH_FIELDS, UNPARSED_CALL, Run

BENCHMARK_VERSION = "ea13468e4423454d0c213704fb87cf7cb3990433"
CATEGORIES = ("multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context")


def _finite_number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Tool arguments cannot contain non-finite numbers")
    return number


def _safe_name(value: str) -> bool:
    return value.isascii() and value.isidentifier() and not keyword.iskeyword(value)


class TurnLimit(RuntimeError):
    """The episode spent its model-request budget."""


class EndpointHandler(OpenAICompletionsHandler):
    def __init__(self, run: Run) -> None:
        BaseHandler.__init__(self, "endpoint", run.sampling["temperature"])
        self.runtime = run
        self.is_fc_model = True
        self.model_style = ModelStyle.OpenAI_Completions
        self.schemas = {}
        self.messages = []
        self.replies = []
        self.health = dict.fromkeys(HEALTH_FIELDS, 0)

    def transcript(self) -> list[dict]:
        replies = iter(self.replies)
        return [next(replies) if message["role"] == "assistant" else message for message in self.messages]

    def decode_execute(self, result):
        # With no native calls the answer text is only dialogue, never executable input.
        if not isinstance(result, list):
            return []
        return super().decode_execute(result)

    def _query_FC(self, inference_data: dict):
        self.messages = inference_data["message"]
        if self.health["turns"] == self.runtime.args.max_turns:
            self.health["hit_limits"] += 1
            raise TurnLimit
        tools = inference_data["tools"]
        self.schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
        self.health["turns"] += 1
        started = time.monotonic()
        response = self.runtime.complete(inference_data["message"], tools or None)
        return response, time.monotonic() - started

    def _parse_query_response_FC(self, api_response: dict) -> dict:
        choice = api_response["choices"][0]
        message = choice["message"]
        self.replies.append(message)
        if choice.get("finish_reason") == "length":
            self.health["hit_limits"] += 1
        content = message.get("content")
        if isinstance(content, str):
            self.health["unparsed_tool_calls"] += len(UNPARSED_CALL.findall(content))

        calls = message.get("tool_calls")
        accepted = []
        if calls is not None and not isinstance(calls, list):
            self.health["tool_calls"] += 1
            self.health["malformed_tool_calls"] += 1
        elif calls:
            seen = set()
            for call in calls:
                self.health["tool_calls"] += 1
                function = call.get("function") if isinstance(call, dict) else None
                identifier = call.get("id") if isinstance(call, dict) else None
                if (
                    not isinstance(function, dict)
                    or call.get("type") != "function"
                    or not isinstance(identifier, str)
                    or not identifier
                    or identifier in seen
                ):
                    self.health["malformed_tool_calls"] += 1
                    continue
                seen.add(identifier)
                name, raw_arguments = function.get("name"), function.get("arguments")
                if not isinstance(name, str) or not isinstance(raw_arguments, str):
                    self.health["malformed_tool_calls"] += 1
                    continue
                schema = self.schemas.get(name)
                if schema is None or not _safe_name(name):
                    self.health["malformed_tool_calls"] += 1
                    continue
                try:
                    arguments = json.loads(raw_arguments, parse_float=_finite_number, parse_constant=_finite_number)
                except (ValueError, RecursionError):
                    self.health["invalid_arguments"] += 1
                    continue
                # Gorilla interpolates names and argument keys into Python before executing its simulator.
                if not isinstance(arguments, dict) or not all(map(_safe_name, arguments)):
                    self.health["invalid_arguments"] += 1
                    continue
                if arguments.keys() - schema["properties"].keys() or not Draft202012Validator(schema).is_valid(
                    arguments
                ):
                    self.health["invalid_arguments"] += 1
                accepted.append(
                    {
                        "id": identifier,
                        "type": "function",
                        "function": {"name": name, "arguments": raw_arguments},
                    }
                )

        assistant = {"role": "assistant", "content": content or ""}
        if accepted:
            assistant["tool_calls"] = accepted
        usage = api_response.get("usage") or {}
        return {
            "model_responses": [{call["function"]["name"]: call["function"]["arguments"]} for call in accepted],
            "model_responses_message_for_chat_history": assistant,
            "tool_call_ids": [call["id"] for call in accepted],
            "input_token": usage.get("prompt_tokens", 0),
            "output_token": usage.get("completion_tokens", 0),
            "reasoning_content": message.get("reasoning_content") or message.get("reasoning") or "",
        }


def _play_entry(run: Run, entry: dict) -> tuple[dict, dict]:
    handler = EndpointHandler(run)
    try:
        result, meta = handler.inference(entry, include_input_log=False, exclude_state_log=True)
    except TurnLimit:
        result, meta = [], {}
    if any(
        log.get("content", "").startswith("Model has been forced to quit")
        for turn in meta.get("inference_log", [])
        for key, step in turn.items()
        if key.startswith("step_")
        for log in step
        if log["role"] == "handler_log"
    ):
        handler.health["hit_limits"] += 1
    row = {"id": entry["id"], "result": result, "messages": handler.transcript(), **meta}
    return row, handler.health


def run(run: Run) -> None:
    """Score ordered selections with Gorilla's checker and keep its transcripts."""
    remaining = run.args.limit
    gorilla = run.out / "gorilla"
    gorilla.mkdir()
    for category in CATEGORIES:
        filename = f"BFCL_v3_{category}.json"
        prompts = load_file(PROMPT_PATH / filename)[:remaining]
        answers = {row["id"]: row for row in load_file(POSSIBLE_ANSWER_PATH / filename)}
        results, health = [], {}
        with (gorilla / f"{category}.jsonl").open("x") as raw:
            entries = process_multi_turn_test_case(deepcopy(prompts))
            # Gorilla keys simulator instances by test ID.
            if len({entry["id"] for entry in entries}) != len(entries):
                raise ValueError(f"duplicate BFCL test IDs in {category}")
            with ThreadPoolExecutor(max_workers=run.max_workers) as pool:
                for row, counters in pool.map(lambda entry: _play_entry(run, entry), entries):
                    raw.write(json.dumps(row) + "\n")
                    raw.flush()
                    results.append(row)
                    health[row["id"]] = counters

        multi_turn_runner(
            EndpointHandler(run),
            results,
            prompts,
            [answers[prompt["id"]] for prompt in prompts],
            "endpoint",
            category,
            gorilla / "scores",
        )
        scores = load_file(gorilla / "scores" / "endpoint" / f"BFCL_v3_{category}_score.json")
        failures = {row["id"]: row["error"] for row in scores[1:]}
        for result in results:
            item_id = result["id"]
            run.record(
                {
                    "id": item_id,
                    "passed": item_id not in failures,
                    "health": health[item_id],
                    "messages": result["messages"],
                    "category": category,
                    "error": failures.get(item_id),
                }
            )
        if remaining is not None:
            remaining -= len(prompts)
            if remaining == 0:
                break
