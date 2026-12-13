"""Run a fixed SWE-bench Verified slice with mini-SWE-agent and the official grader."""

import json
import os
import subprocess
import sys
from contextlib import closing, suppress
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime import Run

DATASET = "princeton-nlp/SWE-bench_Verified"
REVISION = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
MINI_VERSION = "2.4.6"
HARNESS_VERSION = "4.1.0"
BENCHMARK_VERSION = f"{DATASET}@{REVISION} test; mini-SWE-agent {MINI_VERSION}; SWE-bench {HARNESS_VERSION}"
GRADE_TIMEOUT_SECONDS = 300


def _health(trajectory: dict) -> dict:
    info = trajectory["info"]
    health = {
        "turns": info["model_stats"]["api_calls"],
        "tool_calls": 0,
        "malformed_tool_calls": 0,
        "unparsed_tool_calls": 0,
        "invalid_arguments": 0,
        "hit_limits": info["exit_status"] in ("LimitsExceeded", "TimeExceeded"),
    }
    for message in trajectory["messages"]:
        response = message.get("extra", {}).get("response")
        if not isinstance(response, dict):
            continue
        choice = response["choices"][0]
        health["hit_limits"] |= choice["finish_reason"] == "length"
        calls = choice["message"].get("tool_calls") or []
        health["unparsed_tool_calls"] += not calls
        health["tool_calls"] += len(calls)
        for call in calls:
            function = call.get("function", {})
            try:
                arguments = json.loads(function["arguments"])
            except (KeyError, TypeError, ValueError):
                health["malformed_tool_calls"] += 1
                continue
            if (
                function.get("name") != "bash"
                or not isinstance(arguments, dict)
                or not isinstance(arguments.get("command"), str)
            ):
                health["invalid_arguments"] += 1
    return health


def _worker(settings: dict) -> None:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from minisweagent.agents.default import DefaultAgent  # noqa: PLC0415
    from minisweagent.config import builtin_config_dir, get_config_from_spec  # noqa: PLC0415
    from minisweagent.environments.docker import DockerEnvironment  # noqa: PLC0415
    from minisweagent.models.litellm_model import LitellmModel  # noqa: PLC0415
    from pyarrow.parquet import read_table  # noqa: PLC0415
    from swebench.harness.run_evaluation import run_instance  # noqa: PLC0415
    from swebench.harness.test_spec.test_spec import make_test_spec  # noqa: PLC0415

    import docker  # noqa: PLC0415
    from docker.models.containers import ContainerCollection  # noqa: PLC0415

    class OfflineContainers(ContainerCollection):
        def create(self, image, command=None, **kwargs):
            kwargs.update(
                network_disabled=True,
                security_opt=["no-new-privileges"],
                cap_drop=["ALL"],
                pids_limit=256,
                mem_limit="4g",
            )
            return super().create(image, command, **kwargs)

    class OfflineDocker(docker.DockerClient):
        @property
        def containers(self):
            return OfflineContainers(client=self)

    for name, pin in (("mini-swe-agent", MINI_VERSION), ("swebench", HARNESS_VERSION)):
        if version(name) != pin:
            raise RuntimeError(f"Install {name}=={pin} in the SWE benchmark environment")

    ids = Path(__file__).with_name("swe_slice.txt").read_text().splitlines()
    if len(set(ids)) != len(ids) or len(ids) != 50:
        raise ValueError("SWE-bench Verified slice must have 50 distinct IDs")
    ids = ids[: settings["limit"]]
    data = hf_hub_download(
        DATASET,
        filename="data/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision=REVISION,
        cache_dir=settings["cache"],
        token=False,
    )
    rows = {row["instance_id"]: row for row in read_table(data).to_pylist() if row["instance_id"] in ids}
    config = get_config_from_spec(builtin_config_dir / "benchmarks" / "swebench.yaml")

    # LiteLLM forwards OpenAI parameters normally and merges extra_body into the request.
    openai_keys = {"temperature", "top_p", "max_tokens", "presence_penalty", "frequency_penalty", "seed"}
    standard = {key: value for key, value in settings["sampling"].items() if key in openai_keys}
    extra = {key: value for key, value in settings["sampling"].items() if key not in openai_keys}
    model_config = {
        **config["model"],
        "model_name": f"openai/{settings['model']}",
        "cost_tracking": "ignore_errors",
        "model_kwargs": {
            "api_base": settings["endpoint"],
            "timeout": settings["timeout"],
            "parallel_tool_calls": False,
            "extra_body": extra,
            **standard,
        },
    }
    agent_config = {
        **config["agent"],
        "step_limit": settings["max_turns"],
        "wall_time_limit_seconds": 1800,
    }
    env_config = {
        **{k: v for k, v in config["environment"].items() if k != "environment_class"},
        "run_args": [
            "--rm",
            "--pull=never",
            "--network=none",
            "--security-opt=no-new-privileges",
            "--cap-drop=ALL",
            "--pids-limit=256",
            "--memory=4g",
        ],
    }
    with closing(OfflineDocker.from_env()) as client, Path("items.jsonl").open("w", encoding="utf-8") as items:
        specs = {iid: make_test_spec(rows[iid], namespace="swebench") for iid in ids}
        for iid in ids:
            started = monotonic()
            spec = specs[iid]
            try:
                image = client.images.get(spec.instance_image_key)
            except docker.errors.ImageNotFound:
                image = client.images.pull(spec.instance_image_key)
            Path(iid).mkdir()
            environment = DockerEnvironment(image=spec.instance_image_key, **env_config)
            try:
                agent = DefaultAgent(LitellmModel(**model_config), environment, **agent_config)
                try:
                    outcome = agent.run(rows[iid]["problem_statement"])
                finally:
                    raw = agent.save(Path(iid, "trajectory.json"))
            finally:
                if environment.container_id is not None:
                    with suppress(docker.errors.NotFound):
                        client.containers.get(environment.container_id).remove(force=True)
                    environment.container_id = None
            prediction = {
                "instance_id": iid,
                "model_name_or_path": "candidate",
                "model_patch": outcome["submission"],
            }
            Path(iid, "prediction.json").write_text(json.dumps(prediction) + "\n")
            grade = {"completed": False, "resolved": False}
            if prediction["model_patch"]:
                grade = run_instance(spec, prediction, False, False, client, "grade", timeout=GRADE_TIMEOUT_SECONDS)
            result = {
                "id": iid,
                "passed": grade["resolved"],
                "messages": raw["messages"],
                "health": _health(raw),
                "exit_status": outcome["exit_status"],
                "grade_completed": grade["completed"],
                "wall_seconds": round(monotonic() - started, 3),
                "image_id": image.id,
                "image_digests": image.attrs.get("RepoDigests", []),
            }
            items.write(json.dumps(result) + "\n")
            items.flush()
            print(f"{iid}: {result['exit_status']}; resolved={result['passed']}", flush=True)


def run(run: "Run") -> None:
    python = run.args.cache / "swe-venv" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(
            f"Create the SWE benchmark environment with uv venv --python 3.12 {python.parent.parent}, then "
            f"uv pip install --python {python} mini-swe-agent=={MINI_VERSION} swebench=={HARNESS_VERSION}"
        )
    settings = {
        "endpoint": run.args.endpoint.rstrip("/"),
        "model": run.args.model,
        "timeout": run.args.timeout,
        "sampling": run.sampling,
        "max_turns": run.args.max_turns,
        "limit": run.args.limit,
        "cache": str(run.args.cache.resolve() / "swe-dataset"),
    }
    token = run.headers.get("Authorization", "").removeprefix("Bearer ")
    env = {
        **os.environ,
        "OPENAI_API_KEY": token or "local",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "MSWEA_GLOBAL_CONFIG_DIR": str(run.out.resolve() / "mini-config"),
    }
    with (run.out / "worker.log").open("w", encoding="utf-8") as log:
        status = subprocess.run(
            [str(python.absolute()), str(Path(__file__).resolve())],
            input=json.dumps(settings),
            text=True,
            env=env,
            cwd=run.out,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if (items := run.out / "items.jsonl").exists():
        for line in items.read_text().splitlines():
            episode = json.loads(line)
            run.record(episode, requests=episode["health"]["turns"])
    if status.returncode:
        raise RuntimeError(f"SWE benchmark worker exited {status.returncode}; see {run.out / 'worker.log'}")


if __name__ == "__main__":
    _worker(json.load(sys.stdin))
