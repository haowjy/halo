"""Evaluate a fixed deterministic ScienceAgentBench subset with offline Python execution."""

import base64
import json
import os
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from .runtime import DOCKER_ISOLATION, Run, ToolResult, download_pinned, play_tool_episode, sha256_file

_DATASET_REVISION = "9c6e96c9e74572e979b0930ee735041cef528cb7"
_HARNESS_REVISION = "12698ad45efc09ba85c347831145f24425aa4eee"
BENCHMARK_VERSION = (
    f"osunlp/ScienceAgentBench@{_DATASET_REVISION}:verified; 36/38 Harbor Category A@{_HARNESS_REVISION}"
)
_DATASET_URL = (
    f"https://huggingface.co/datasets/osunlp/ScienceAgentBench/resolve/{_DATASET_REVISION}/"
    "data/verified-00000-of-00001.parquet"
)
_DATASET_SHA256 = "c6f937863a220bd1762a00c20a0f79cc8dfca900b819bdb552150310731ae147"
# Omit 22 (a model-produced pickle) and 78 (protein engineering). Start with the CPU smoke tasks.
_TASK_IDS = (
    2,
    3,
    21,
    1,
    5,
    11,
    12,
    13,
    15,
    16,
    18,
    19,
    26,
    29,
    34,
    35,
    37,
    40,
    41,
    44,
    45,
    51,
    53,
    58,
    60,
    67,
    71,
    72,
    85,
    87,
    90,
    92,
    95,
    97,
    101,
    102,
)
_EXTRA_OUTPUTS = {
    53: ("protected_status_reclassified.tif",),
    90: tuple(f"fit_result_conscientiousness_{matrix}.npy" for matrix in ("H_low", "W_high", "W_low")),
}
_TOOL = {
    "type": "function",
    "function": {
        "name": "run_program",
        "description": "Write and run a complete Python script. Returns diagnostics and checks for the expected files.",
        "parameters": {
            "type": "object",
            "properties": {"source": {"type": "string", "description": "Complete Python source code"}},
            "required": ["source"],
            "additionalProperties": False,
        },
    },
}
_EXECUTE = r"""
import base64, ctypes, json, os, signal, stat, subprocess, sys

def read_output(path, remaining):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= remaining:
            raise ValueError(f"{path}: empty, too large, or not a regular file")
        data = stream.read(remaining + 1)
    if len(data) > remaining:
        raise ValueError(f"{path}: exceeded total output budget")
    return data

timeout = int(sys.argv[1])
expected = json.loads(sys.argv[2])
timed_out = False
if ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
    raise OSError(ctypes.get_errno(), "Cannot protect the execution wrapper's file descriptors")
with open("/tmp/program.log", "w+b") as log:
    child = subprocess.Popen(
        [sys.executable, "/testbed/solution.py"], stdin=subprocess.DEVNULL, stdout=log,
        stderr=subprocess.STDOUT, start_new_session=True,
    )
    try:
        child.wait(timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
    log.seek(max(0, log.tell() - 4000))
    diagnostics = log.read(4000).decode(errors="replace")
result = {"returncode": child.returncode, "timed_out": timed_out, "diagnostics": diagnostics, "outputs": {}}
if child.returncode == 0:
    remaining = 64 * 1024 * 1024
    try:
        for name in expected:
            data = read_output(f"/testbed/pred_results/{name}", remaining)
            remaining -= len(data)
            result["outputs"][name] = base64.b64encode(data).decode()
    except (OSError, ValueError) as exc:
        result["diagnostics"] += f"\n{exc}"
        result["outputs"].clear()
print(json.dumps(result))
"""
_VERIFY = """
import contextlib, importlib, json, sys
from pathlib import Path

sys.path.insert(0, "/testbed")
with contextlib.redirect_stdout(sys.stderr):
    for name in Path("pred_results").glob("*.npy"):
        import numpy
        try:
            numpy.load(name, allow_pickle=False, mmap_mode="r")
        except (ValueError, OSError) as exc:
            print(json.dumps({"success": False, "details": f"{name}: {exc}"}), file=sys.__stdout__)
            sys.exit(0)
    success, details = importlib.import_module(f"benchmark.eval_programs.{sys.argv[1]}").eval()
if success not in (0, 1):
    raise ValueError(f"expected a binary grade, got {success!r}")
print(json.dumps({"success": bool(success), "details": str(details)}))
"""


def _load_tasks(cache: Path) -> list[dict]:
    from pyarrow import parquet  # noqa: PLC0415  -- optional dependency of this runner

    parquet_file = download_pinned(
        _DATASET_URL, cache / f"science-verified-{_DATASET_REVISION}.parquet", _DATASET_SHA256
    )
    rows = {int(row["instance_id"]): row for row in parquet.read_table(parquet_file).to_pylist()}
    if len(rows) != 102 or any(task_id not in rows for task_id in _TASK_IDS):
        raise ValueError("ScienceAgentBench verified task IDs differ from the pinned snapshot")
    return [rows[task_id] for task_id in _TASK_IDS]


def _extract_assets(archive: Path, digest: str, target: Path, tasks: list[dict]) -> Path:
    if sha256_file(archive) != digest.lower():
        raise ValueError("ScienceAgentBench archive digest differs from --science-sha256")
    datasets = {task["dataset_folder_tree"].splitlines()[0].removeprefix("|-- ").rstrip("/") for task in tasks}
    scripts = {task["eval_script_name"] for task in tasks}
    benchmark = target / "benchmark"
    benchmark.mkdir()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            parts = PurePosixPath(member.filename).parts
            if member.is_dir() or member.filename.startswith("/") or ".." in parts:
                continue
            for i, part in enumerate(parts[:-1]):
                if part not in {"datasets", "eval_programs"}:
                    continue
                tail = parts[i + 1 :]
                wanted = (
                    part == "datasets"
                    and tail[0] in datasets
                    or part == "eval_programs"
                    and (tail[0] in scripts or tail[0] == "gold_results")
                )
                if wanted:
                    path = benchmark.joinpath(part, *tail)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(member, pwd=b"scienceagentbench") as src, path.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                break
    for directory, members in (("datasets", datasets), ("eval_programs", scripts)):
        for name in members:
            if not (benchmark / directory / name).exists():
                raise ValueError(f"Missing {directory}/{name} in the verified ScienceAgentBench archive")
    return benchmark


def _docker(image: str, mounts: dict[Path, str], program: str, arguments: list[str], timeout: int) -> dict:
    name = f"halo-sab-{uuid.uuid4().hex}"
    cmd = [
        "docker",
        "run",
        "--rm",
        *DOCKER_ISOLATION,
        "--pids-limit=128",
        "--memory=12g",
        "--name",
        name,
        "--read-only",
        "--cpus",
        "2",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=2g",
        "--env",
        "HOME=/tmp",
        "--env",
        "NVIDIA_VISIBLE_DEVICES=void",
        "--env",
        "OPENBLAS_NUM_THREADS=2",
        "--env",
        "OMP_NUM_THREADS=2",
        "--env",
        "MKL_NUM_THREADS=2",
        "--log-driver",
        "none",
        "--workdir",
        "/testbed",
    ]
    if "/testbed/pred_results" not in mounts.values():
        cmd += ["--tmpfs", "/testbed/pred_results:rw,nosuid,nodev,noexec,size=256m,mode=1777"]
    for local, remote in mounts.items():
        cmd += ["--mount", f"type=bind,source={local.resolve()},target={remote},readonly"]
    cmd += ["--entrypoint", "python", image, "-I", "-B", "-c", program, *arguments]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30, check=False)
        raise
    if proc.returncode:
        stderr = proc.stderr[-4000:].decode(errors="replace")
        raise RuntimeError(f"ScienceAgentBench Docker wrapper failed ({proc.returncode}): {stderr}")
    return json.loads(proc.stdout)


def _solve_task(session: Run, image: str, benchmark: Path, task: dict, workspace: Path) -> dict:
    task_id = int(task["instance_id"])
    output_names = [PurePosixPath(task["output_fname"]).name, *_EXTRA_OUTPUTS.get(task_id, ())]
    dataset_name = task["dataset_folder_tree"].splitlines()[0].removeprefix("|-- ").rstrip("/")
    dataset_path = f"benchmark/datasets/{dataset_name}"
    messages = [
        {
            "role": "system",
            "content": (
                "Solve the task by calling run_program with a complete Python script. The working directory is "
                "/testbed. The input data is read-only and the container has no network. If execution fails, "
                "read the diagnostics, fix the program, and call run_program again. You need not explain your answer."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{task['task_inst']}\n\nData: {dataset_path}\n{task['dataset_folder_tree']}\n"
                f"{task['dataset_preview']}\n\nExpected files in pred_results/: {', '.join(output_names)}"
            ),
        },
    ]
    attempts = []
    source_file = workspace / "solution.py"
    outputs = workspace / "pred_results"
    outputs.mkdir()
    result = {"passed": False, "grade": {"success": False, "details": "No valid program produced the required files"}}

    def execute(arguments: dict, health: dict) -> ToolResult:
        candidate = arguments["source"]
        if not 0 < len(candidate) <= 100_000:
            health["invalid_arguments"] += 1
            return "Call run_program with one nonempty source string (at most 100000 characters).", False
        if source_file.exists() and source_file.read_text() == candidate:
            result.update(
                stall=True, grade={"success": False, "details": "Program did not change after a failed execution"}
            )
            return "The program did not change.", True
        source_file.write_text(candidate)
        execution = _docker(
            image,
            {benchmark / "datasets" / dataset_name: f"/testbed/{dataset_path}", source_file: "/testbed/solution.py"},
            _EXECUTE,
            ["900", json.dumps(output_names)],
            timeout=945,
        )
        files = execution.pop("outputs")
        attempts.append(execution)
        diagnostics = execution["diagnostics"]
        if execution["timed_out"]:
            health["hit_limits"] = 1
            diagnostics += "\nProgram execution exceeded 900 seconds."
        elif execution["returncode"]:
            diagnostics += f"\nProgram exited with code {execution['returncode']}."
        if not files:
            return diagnostics[-4000:], False
        for name in output_names:
            (outputs / name).write_bytes(base64.b64decode(files[name], validate=True))
        stem = PurePosixPath(task["eval_script_name"]).stem
        grade = _docker(
            image, {benchmark: "/testbed/benchmark", outputs: "/testbed/pred_results"}, _VERIFY, [stem], timeout=930
        )
        result.update(passed=grade["success"], grade=grade)
        return diagnostics[-4000:] or "Program produced the required files.", True

    transcript, health = play_tool_episode(session, messages, _TOOL, execute)
    return {"id": task_id, **result, "health": health, "attempts": attempts, "messages": transcript}


def run(run: Run) -> None:
    """Run verified, machine-graded tasks with the supplied archive and a local scientific Python image."""
    args = run.args
    if not (args.science_archive and args.science_sha256 and args.science_image):
        raise ValueError("Set --science-archive, --science-sha256 and --science-image to run ScienceAgentBench")
    inspection = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", args.science_image],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    image = inspection.stdout.strip()
    tasks = _load_tasks(args.cache)[: args.limit]
    archive = Path(args.science_archive)
    with tempfile.TemporaryDirectory(dir=run.out) as scratch:
        benchmark = _extract_assets(archive, args.science_sha256, Path(scratch), tasks)

        def score(task: dict) -> dict:
            workspace = run.out / f"task-{task['instance_id']}"
            workspace.mkdir()
            result = _solve_task(run, image, benchmark, task, workspace)
            return {**result, "archive_sha256": args.science_sha256, "image_id": image}

        # Each running program or grader can use up to 12 GiB.
        with ThreadPoolExecutor(max_workers=min(run.max_workers, 2)) as pool:
            for item in pool.map(score, tasks):
                run.record(item)
