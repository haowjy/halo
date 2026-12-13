"""Run and manage episode shell commands inside one Bubblewrap PID namespace."""

import ctypes
import json
import math
import os
import resource
import select
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from threading import Lock, Thread
from uuid import uuid4

from halo.environments.sandbox.limits import LOCAL_FSIZE_LIMIT

_WAIT_SECONDS = 55 * 60


def _exited(pidfd: int, seconds: float | None) -> bool:
    poller = select.poll()
    poller.register(pidfd, select.POLLIN)
    return bool(poller.poll(None if seconds is None else min(2_147_483_647, math.ceil(seconds * 1000))))


def _finish(proc: subprocess.Popen) -> int:
    # The unreaped leader reserves its group id through the kill.
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    code = proc.wait()
    return code if code >= 0 else 128 - code


def _process(command: str, capture, cpu_limits: tuple[int, int]) -> subprocess.Popen:
    soft, hard = cpu_limits
    # A preexec_fn can deadlock against a background job's reaper thread.
    setup = 'ulimit -St "$1" && ulimit -Ht "$2" && exec bash -c "$3"'
    return subprocess.Popen(
        ["bash", "-c", setup, "halo-shell", str(soft), str(hard), command],
        stdin=subprocess.DEVNULL,
        stdout=capture,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _output(capture, *, tail: int | None = None) -> str:
    # pread does not move the child's write offset.
    fd = capture.fileno()
    offset = max(0, os.fstat(fd).st_size - tail) if tail is not None else 0
    data = os.pread(fd, LOCAL_FSIZE_LIMIT if tail is None else tail, offset)
    if offset:
        start = 0
        while start < len(data) and data[start] & 0b11000000 == 0b10000000:
            start += 1
        data = data[start:]
    return data.decode(errors="replace").removeprefix("\ufeff")


def _cpu_limit_message(code: int | None, seconds: int) -> str | None:
    if code != 128 + signal.SIGXCPU:
        return None
    unit = "second" if seconds == 1 else "seconds"
    return f"Command returned a SIGXCPU status (shell jail CPU time limit of {seconds} {unit})."


def _run(request: dict, cpu_limits: tuple[int, int]) -> dict:
    path = request["log"]
    keep = False
    created = False
    try:
        with open(path, "x+b") if path else tempfile.TemporaryFile() as capture:
            created = True
            proc = _process(request["command"], capture, cpu_limits)
            pidfd = os.pidfd_open(proc.pid)
            try:
                ended = _exited(pidfd, request["seconds"])
            finally:
                os.close(pidfd)
            code = _finish(proc)
            output = _output(capture)
            keep = path is not None and (
                len(output.encode()) > request["max_bytes"]
                or output.count("\n") + int(bool(output) and not output.endswith("\n")) > request["max_lines"]
            )
            return {
                "output": output,
                "returncode": code,
                "timed_out": not ended,
                "cpu_limit_message": _cpu_limit_message(code, cpu_limits[0]) if ended else None,
            }
    finally:
        if path and created and not keep:
            with suppress(FileNotFoundError):
                os.unlink(path)


class _Job:
    def __init__(self, command: str, cpu_limits: tuple[int, int]):
        self.command = command
        self.cpu_seconds = cpu_limits[0]
        self.started = time.monotonic()
        self.capture = tempfile.TemporaryFile(dir="/tmp")  # noqa: SIM115 — background jobs keep their output after exit
        self.lock = Lock()
        self.status = "running"
        self.returncode = None
        self.ended = None
        try:
            self.proc = _process(command, self.capture, cpu_limits)
            try:
                self.pidfd = os.pidfd_open(self.proc.pid)
            except OSError:
                _finish(self.proc)
                raise
        except OSError:
            self.capture.close()
            raise

    def wait(self, seconds: float | None) -> bool:
        with self.lock:
            if self.ended is not None:
                return True
            # The reaper can close its pidfd while a wait is starting.
            pidfd = os.dup(self.pidfd)
        try:
            return _exited(pidfd, seconds)
        finally:
            os.close(pidfd)

    def finish(self, *, kill: bool = False) -> bool:
        with self.lock:
            if self.ended is not None:
                return False
            ended = _exited(self.pidfd, 0)
            if not ended and not kill:
                return False
            self.returncode = _finish(self.proc)
            self.ended = time.monotonic()
            self.status = "exited" if ended else "killed"
            os.close(self.pidfd)
            return not ended

    def reap(self) -> None:
        self.wait(None)
        self.finish()

    def describe(self) -> dict:
        self.finish()
        with self.lock:
            return {
                "status": self.status,
                "returncode": self.returncode,
                "cpu_limit_message": _cpu_limit_message(self.returncode, self.cpu_seconds),
                "command": self.command,
                "duration": (self.ended or time.monotonic()) - self.started,
            }


class _Jobs:
    def __init__(self, cpu_limits: tuple[int, int]):
        self.cpu_limits = cpu_limits
        self.jobs: dict[str, _Job] = {}
        self.pending: dict[str, _Job] = {}

    def execute(self, command: str, seconds: float, background: bool) -> dict:
        job = _Job(command, self.cpu_limits)
        if not background and job.wait(seconds):
            with job.capture:
                return {**job.describe(), "output": _output(job.capture, tail=4096)}
        bash_id = "b-" + uuid4().hex[:8]
        while bash_id in self.jobs:
            bash_id = "b-" + uuid4().hex[:8]
        self.jobs[bash_id] = job
        self.pending[bash_id] = job
        Thread(target=job.reap, daemon=True).start()
        return {"bash_id": bash_id}

    def manage(self, action: str, bash_id: str, include_completed: bool) -> dict:
        if action == "list":
            rows = [{"bash_id": key, **job.describe()} for key, job in reversed(self.jobs.items())]
            return {"rows": rows if include_completed else [row for row in rows if row["status"] == "running"]}
        job = self.jobs.get(bash_id)
        if job is None:
            return {"error": f"bash_id not found: {bash_id}"}
        if action == "detach":
            self.pending.pop(bash_id, None)
            return {}
        if action == "kill":
            if job.finish(kill=True):
                self.pending.pop(bash_id, None)
                return {}
            return {"error": f"{bash_id} is already {job.describe()['status']}"}
        if action == "wait":
            job.wait(_WAIT_SECONDS)
        row = job.describe()
        if row["status"] != "running":
            self.pending.pop(bash_id, None)
        return {**row, "output": _output(job.capture, tail=2048 if action == "wait" else 4096)}

    def notices(self) -> dict:
        rows = []
        for bash_id, job in tuple(self.pending.items()):
            if (row := job.describe())["status"] != "running":
                rows.append({"bash_id": bash_id, **row})
                del self.pending[bash_id]
        return {"rows": rows, "pending": bool(self.pending)}


def main() -> None:
    # A child with the jail's uid must not be able to open the supervisor's protocol fds via /proc.
    if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0):  # PR_SET_DUMPABLE
        raise SystemExit("could not protect the shell supervisor's file descriptors")
    soft = int(sys.argv[1])
    # Leave one CPU second for SIGXCPU to distinguish this from an ordinary kill.
    hard = soft + 1
    inherited_hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
    if inherited_hard != resource.RLIM_INFINITY:
        soft, hard = min(soft, inherited_hard), min(hard, inherited_hard)
    cpu_limits = (soft, hard)
    jobs = _Jobs(cpu_limits)
    sys.stdout.write("ready\n")
    sys.stdout.flush()
    for line in sys.stdin:
        request = json.loads(line)
        op = request.pop("op")
        try:
            if op == "run":
                reply = _run(request, cpu_limits)
            elif op == "execute":
                reply = jobs.execute(**request)
            elif op == "manage":
                reply = jobs.manage(**request)
            elif op == "notices":
                reply = jobs.notices()
            else:
                raise ValueError(f"Unknown shell operation: {op}")
        except OSError as exc:
            reply = {"error": str(exc)}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
