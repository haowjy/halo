"""Run a screened Terminal-Bench-Science slice with isolated Harbor verifiers."""

import subprocess
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from time import monotonic
from uuid import uuid4

from .runtime import DOCKER_ISOLATION, Run, ToolResult, play_tool_episode

DATASET = "harborframework/terminal-bench-science"
REVISION = "3fa37d3e709a156f5e61e0c6f03d110362172a12"
BENCHMARK_VERSION = f"{DATASET}@{REVISION}"

# Admit only reviewed CPU tasks with separate graders and fixed, regular-file artifacts.
TASK_PATHS = (
    "tasks/earth-sciences/atmospheric-sciences/sparse-network-assimilation",
    "tasks/engineering-sciences/mechanical-engineering/inelastic-constitutive-discovery",
    "tasks/life-sciences/biology/cilia-segmentation",
    "tasks/life-sciences/medicine/dapi-he-alignment",
    "tasks/life-sciences/neuroscience/eeg-erp-recovery",
    "tasks/life-sciences/neuroscience/mri-harmonization",
    "tasks/mathematical-sciences/applied-mathematics/ode-law-discovery",
    "tasks/physical-sciences/astronomy/variable-star-vetting",
)
DOMAINS = tuple(sorted({path.split("/")[1] for path in TASK_PATHS}))

_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command in the task container. Use bash to inspect or edit files in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}
_TOOL_OUTPUT_BYTES = 64 * 1024
_ARTIFACT_BYTES = 64 * 1024 * 1024
_REWARD = "/logs/verifier/reward.txt"


@dataclass(frozen=True)
class Task:
    path: Path
    domain: str
    instruction: str
    artifacts: tuple[str, ...]
    cpus: int
    memory_mb: int
    build_timeout: float
    grade_timeout: float
    agent_env: dict[str, str]
    verifier_env: dict[str, str]


def select_paths(domain: str | None, limit: int | None) -> list[Path]:
    paths = [Path(path) for path in sorted(TASK_PATHS) if domain is None or path.split("/")[1] == domain]
    if not paths:
        raise ValueError(f"No screened tasks for domain {domain!r}")
    return paths[:limit]


def download(cache: Path, paths: list[Path]) -> Path:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    # local_dir materializes files, rather than the Hub cache's links to blobs outside the Docker build contexts.
    return Path(
        snapshot_download(
            DATASET,
            repo_type="dataset",
            revision=REVISION,
            token=False,
            local_dir=cache / "tb-science" / REVISION,
            allow_patterns=[
                f"{path}/{part}"
                for path in paths
                for part in ("task.toml", "instruction.md", "environment/*", "tests/*")
            ],
        )
    )


def read_task(root: Path, relative: Path) -> Task:
    path = root / relative
    with (path / "task.toml").open("rb") as stream:
        config = tomllib.load(stream)
    environment, verifier = config["environment"], config["verifier"]
    if environment.get("gpus", 0) or verifier["environment_mode"] != "separate":
        raise ValueError(f"{relative}: expected a CPU task with a separate verifier")
    artifacts = config["artifacts"]
    if not artifacts or not all(
        isinstance(p, str)
        and p.startswith(("/app/", "/root/", "/results/"))
        and not p.endswith("/")
        and str(PurePosixPath(p)) == p
        and ".." not in PurePosixPath(p).parts
        for p in artifacts
    ):
        raise ValueError(f"{relative}: expected absolute file artifacts inside the task workspace")
    agent_context, verifier_context = path / "environment", path / "tests"
    for required in (agent_context / "Dockerfile", verifier_context / "Dockerfile", verifier_context / "test.sh"):
        if not required.is_file():
            raise FileNotFoundError(required)
    return Task(
        path=path,
        domain=relative.parts[1],
        instruction=(path / "instruction.md").read_text(encoding="utf-8"),
        artifacts=tuple(artifacts),
        cpus=environment["cpus"],
        memory_mb=environment["memory_mb"],
        build_timeout=environment["build_timeout_sec"],
        grade_timeout=verifier["timeout_sec"],
        agent_env=environment.get("env", {}),
        verifier_env=verifier.get("env", {}),
    )


def _docker(args: list[str], *, timeout: float, check: bool = True, input: bytes | None = None):
    result = subprocess.run(["docker", *args], input=input, capture_output=True, timeout=timeout, check=False)
    if check and result.returncode:
        error = result.stderr.decode(errors="replace")[-4000:]
        raise RuntimeError(f"docker {args[0]} exited {result.returncode}: {error}")
    return result


@contextmanager
def _container(image: str, task: Task, env: dict[str, str]):
    name = f"halo-tb-science-{uuid4().hex}"
    try:
        _docker(
            [
                "run",
                "-d",
                "--name",
                name,
                "--init",
                *DOCKER_ISOLATION,
                "--pids-limit=256",
                f"--cpus={task.cpus}",
                f"--memory={task.memory_mb}m",
                *(arg for key, value in env.items() for arg in ("--env", f"{key}={value}")),
                "--entrypoint",
                "/bin/bash",
                image,
                "-c",
                "exec sleep infinity",
            ],
            timeout=60,
        )
        yield name
    finally:
        _docker(["rm", "-f", name], timeout=30, check=False)


def _bash(container: str, command: str) -> tuple[str, bool]:
    result = _docker(
        [
            "exec",
            container,
            "bash",
            "-o",
            "pipefail",
            "-c",
            f'timeout -k 5s 120s bash -c "$1" 2>&1 | head -c {_TOOL_OUTPUT_BYTES + 1}',
            "bash",
            command,
        ],
        timeout=135,
        check=False,
    )
    output = result.stdout[:_TOOL_OUTPUT_BYTES].decode(errors="replace") + result.stderr.decode(errors="replace")
    if len(result.stdout) > _TOOL_OUTPUT_BYTES:
        output += "\n[Output limit reached]"
    return f"Exit code: {result.returncode}\n{output}", result.returncode in (124, 137)


def _grade(agent: str, verifier: str, task: Task) -> dict:
    missing = []
    for path in task.artifacts:
        # Copy bytes only: no agent-controlled tar entries, directories, or symlinks enter the verifier.
        source = _docker(
            [
                "exec",
                agent,
                "bash",
                "-c",
                f'[[ -f "$1" && ! -L "$1" ]] || exit 3; head -c {_ARTIFACT_BYTES + 1} -- "$1"',
                "bash",
                path,
            ],
            timeout=60,
            check=False,
        )
        if source.returncode == 3 or len(source.stdout) > _ARTIFACT_BYTES:
            missing.append(path)
            continue
        if source.returncode:
            raise RuntimeError(f"Could not read agent artifact {path}: {source.stderr.decode(errors='replace')}")
        _docker(["exec", "-i", verifier, "bash", "-c", 'cat > "$1"', "bash", path], timeout=60, input=source.stdout)
    result = _docker(["exec", verifier, "bash", "/tests/test.sh"], timeout=task.grade_timeout, check=False)
    # Harbor verdicts come from the reward file, not test.sh's exit status.
    raw = _docker(["exec", verifier, "cat", _REWARD], timeout=10, check=False)
    try:
        reward = float(raw.stdout)
    except ValueError:
        reward = None
    if raw.returncode or reward not in (0.0, 1.0):
        output = (result.stdout + result.stderr).decode(errors="replace")[-4000:]
        raise RuntimeError(
            f"{task.path.name}: verifier did not produce a binary reward (exit {result.returncode}): {output}"
        )
    return {"reward": reward, "exit_code": result.returncode, "missing_artifacts": missing}


def _play(session: Run, task: Task, agent: str) -> tuple[list[dict], dict]:
    messages = [
        {
            "role": "system",
            "content": (
                "Solve the task in the container using bash. The container has no network. "
                "Leave the required files at the requested paths, then end with a brief final response."
            ),
        },
        {"role": "user", "content": task.instruction},
    ]

    def execute(arguments: dict, health: dict) -> ToolResult:
        command = arguments["command"]
        if not command.strip() or "\0" in command or len(command.encode()) > _TOOL_OUTPUT_BYTES:
            health["invalid_arguments"] += 1
            return "Call bash with one nonempty command string (up to 64 KiB, no NUL bytes).", False
        output, timed_out = _bash(agent, command)
        health["hit_limits"] |= timed_out
        return output, False

    return play_tool_episode(session, messages, _TOOL, execute)


def run(run: Run) -> None:
    args = run.args
    paths = select_paths(args.tb_science_domain, args.limit)
    root = download(args.cache, paths)
    run.details.update(domain=args.tb_science_domain, selected_ids=[path.name for path in paths], network="none")

    def score(relative: Path) -> dict:
        started = monotonic()
        task = read_task(root, relative)
        agent_image, verifier_image = (
            _docker(["build", "--quiet", str(task.path / context)], timeout=task.build_timeout).stdout.decode().strip()
            for context in ("environment", "tests")
        )
        with _container(agent_image, task, task.agent_env) as agent:
            transcript, health = _play(run, task, agent)
            with _container(verifier_image, task, task.verifier_env) as verifier:
                grade = _grade(agent, verifier, task)
        return {
            "id": relative.name,
            "domain": task.domain,
            "passed": grade["reward"] == 1.0,
            "messages": transcript,
            "health": health,
            "grade": grade,
            "wall_seconds": round(monotonic() - started, 3),
            "image_ids": {"agent": agent_image, "verifier": verifier_image},
        }

    with ThreadPoolExecutor(max_workers=run.max_workers) as pool:
        for item in pool.map(score, paths):
            run.record(item)
