#!/usr/bin/env python
"""Exercise pi's model-facing text protocol against a real sandbox session."""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from halo.environments.sandbox import bubblewrap
from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from halo.environments.sandbox.local import ExecutionGate
from halo.environments.tools import pi_managed_bash
from halo.environments.tools.pi import build_pi_system_prompt, build_pi_tools
from tests.common.bubblewrap import has_bubblewrap_namespaces

pytestmark = pytest.mark.skipif(not has_bubblewrap_namespaces(), reason="test host cannot create a Bubblewrap jail")


@pytest.fixture
def tools():
    with BubblewrapSandbox().open_session() as session:
        yield build_pi_tools(lambda: session, include_search=True)


def test_default_registry_and_prompt_do_not_enable_search():
    assert build_pi_tools(lambda: None).names() == ["read", "bash", "edit", "write"]
    assert "- grep:" not in build_pi_system_prompt()


def test_read_limits_and_offsets(tools):
    read = tools.get("read").execute
    write = tools.get("write").execute
    write(path="long.txt", content="".join(f"{n}\n" for n in range(1, 2002)))
    head, notice = read(path="long.txt", offset=None, limit=None).split("\n\n")
    with pytest.raises(ValueError, match="limit must be at least 1"):
        read(path="long.txt", offset=2, limit=-1)
    assert head.splitlines() == [str(n) for n in range(1, 2001)]
    assert notice == "[Showing lines 1-2000 of 2002. Use offset=2001 to continue.]"
    assert (
        read(path="long.txt", offset=2001, limit=1) == "2001\n\n[1 more lines in file. Use offset=2002 to continue.]"
    )
    with pytest.raises(ValueError, match=r"Offset 2003 is beyond end of file \(2002 lines total\)"):
        read(path="long.txt", offset=2003)

    write(path="wide.txt", content="a\n" + "é" * 25601)
    assert read(path="wide.txt") == "a\n\n[Showing lines 1-1 of 2 (50.0KB limit). Use offset=2 to continue.]"
    assert read(path="wide.txt", offset=2) == (
        "[Line 2 is 50.0KB, exceeds 50.0KB limit. Use bash: sed -n '2p' wide.txt | head -c 51200]"
    )


def test_edit_matches_the_original_and_never_writes_after_an_error(tools):
    path = "nested/sample.txt"
    original = "\ufeffalpha\r\nbeta\r\nrepeat\r\nrepeat\r\n"
    tools.get("write").execute(path=path, content=original)
    read = tools.get("read").execute
    edit = tools.get("edit").execute
    with pytest.raises(ValueError, match=r"Could not find edits\[1\] in nested/sample.txt."):
        edit(path=path, edits=[{"oldText": "alpha", "newText": "new"}, {"oldText": "new", "newText": "bad"}])
    with pytest.raises(
        ValueError, match=r"Found 2 occurrences of the text in nested/sample.txt. The text must be unique."
    ):
        edit(path=path, edits=[{"oldText": "repeat", "newText": "new"}])
    with pytest.raises(ValueError, match=r"edits\[0\] and edits\[1\] overlap in nested/sample.txt."):
        edit(path=path, edits=[{"oldText": "alpha\nbeta", "newText": "new"}, {"oldText": "beta", "newText": "bad"}])
    assert read(path=path) == original.replace("\r\n", "\n")
    assert edit(
        path=path, edits=[{"oldText": "beta", "newText": "two\nlines"}, {"oldText": "alpha", "newText": "one"}]
    ) == ("Successfully replaced 2 block(s) in nested/sample.txt.")
    assert read(path=path) == "\ufeffone\ntwo\nlines\nrepeat\nrepeat\n"


def test_edit_fuzzy_match_only_rewrites_touched_lines(tools):
    tools.get("write").execute(path="quotes.txt", content="unchanged  \r\nkey = “old”  \r\n")
    tools.get("edit").execute(path="quotes.txt", edits=[{"oldText": '"old"', "newText": '"new"'}])
    assert tools.get("read").execute(path="quotes.txt") == 'unchanged  \nkey = "new"\n'


@pytest.mark.parametrize("end", ["", "\n"])
def test_bash_tail_and_full_output(tools, end):
    bash = tools.get("bash").execute
    result = bash(command="seq 1 2001")
    tail, notice = result.split("\n\n")
    assert tail.splitlines() == [str(n) for n in range(2, 2002)]
    prefix = "[Showing lines 2-2001 of 2001. Full output: "
    assert notice.startswith(prefix) and notice.endswith("]")
    path = notice[len(prefix) : -1]
    assert tools.get("read").execute(path=path, limit=1).splitlines()[0] == "1"

    result = bash(command=f"""python -c 'print("é" * 30000, end={json.dumps(end)})'""")
    tail, notice = result.split("\n\n")
    assert tail == "é" * 25600
    assert notice.startswith("[Showing last 50.0KB of line 1 (line is 58.6KB). Full output: ")


def test_bash_exit_and_timeout_keep_output(tools):
    bash = tools.get("bash").execute
    assert bash(command="true") == "(no output)"
    with pytest.raises(RuntimeError) as exc:
        bash(command="printf out; printf err >&2; printf end; exit 7")
    assert str(exc.value) == "outerrend\n\nCommand exited with code 7"
    with pytest.raises(RuntimeError) as exc:
        bash(command="printf waiting; sleep .5; touch too-late", timeout=0.2)
    assert str(exc.value) == "waiting\n\nCommand timed out after 0.2 seconds"
    assert bash(command="sleep .4; test ! -e too-late && echo stopped", timeout=2) == "stopped\n"
    with pytest.raises(ValueError, match="Invalid timeout: must be a finite number of seconds"):
        bash(command="true", timeout=0)


def test_grep_matches_and_context(tools):
    tools.get("write").execute(path="src/notes.txt", content="before\nTARGET\nafter\n")
    assert tools.get("grep").execute(pattern="target", path="src", ignoreCase=True, context=1, limit=None) == (
        "notes.txt-1- before\nnotes.txt:2: TARGET\nnotes.txt-3- after"
    )


def test_find_glob_and_limit(tools):
    write = tools.get("write").execute
    for name in ["src/one.txt", "src/two.txt", "src/three.py", "nested/src/four.txt"]:
        write(path=name, content="")
    write(path=".gitignore", content="ignored.txt\n")
    write(path="src/ignored.txt", content="")
    find = tools.get("find").execute
    assert set(find(pattern="src/*.txt", limit=None).splitlines()) == {"src/one.txt", "src/two.txt"}
    result = find(pattern="src/*.txt", limit=1)
    item, notice = result.split("\n\n")
    assert item in {"src/one.txt", "src/two.txt"}
    assert notice == "[1 results limit reached. Use limit=2 for more, or refine pattern]"


def test_grep_pattern_hidden_files_and_limits(tools):
    write = tools.get("write").execute
    write(path="src/notes.txt", content="before\nA.B\naXb\n" + "x" * 510 + "\na.b\n")
    write(path="src/.hidden.txt", content="a.b\n")
    write(path="src/signal.txt", content="a.b\n\0")
    write(path="src/other.csv", content="a.b\n")
    grep = tools.get("grep").execute
    assert grep(pattern="^a.b$", path="src", glob="*.txt", ignoreCase=True) == (
        ".hidden.txt:1: a.b\nnotes.txt:2: A.B\nnotes.txt:3: aXb\nnotes.txt:5: a.b"
    )
    assert grep(pattern="a.b", path="src", glob="notes.txt", literal=True, ignoreCase=True, context=1, limit=1) == (
        "notes.txt-1- before\nnotes.txt:2: A.B\nnotes.txt-3- aXb\n\n"
        "[1 matches limit reached. Use limit=2 for more, or refine pattern]"
    )
    assert grep(pattern="a.b", path="src/notes.txt", literal=True) == "notes.txt:5: a.b"
    assert grep(pattern="^x", path="src", glob="*.txt") == (
        "notes.txt:4: " + "x" * 500 + "... [truncated]\n\n"
        "[Some lines truncated to 500 chars. Use read tool to see full lines]"
    )
    assert grep(pattern="nothing") == "No matches found"
    write(path="wide.txt", content=("y" * 500 + "\n") * 102)
    body, notice = grep(pattern="^y", path="wide.txt", limit=102).split("\n\n")
    assert len(body.splitlines()) == 99
    assert notice == "[50.0KB limit reached]"


def test_find_path_glob_sort_and_limit(tools):
    write = tools.get("write").execute
    for path in ("src/z.txt", "src/A.txt", "src/Sub/B.txt", "src/ignored.txt", "elsewhere/src/C.txt"):
        write(path=path, content="")
    write(path=".gitignore", content="ignored.txt\n")
    find = tools.get("find").execute
    assert find(pattern="src/*.txt") == "src/A.txt\nsrc/z.txt"
    assert find(pattern="**/*.txt", path="/sandbox/src") == "A.txt\nSub/B.txt\nz.txt"
    assert find(pattern="*.txt", path="src", limit=1) == (
        "A.txt\n\n[1 results limit reached. Use limit=2 for more, or refine pattern]"
    )
    assert find(pattern="sub", path="src") == "Sub/"
    assert find(pattern="*.pdf") == "No files found matching pattern"


@pytest.mark.parametrize("name", ["find", "grep"])
def test_search_stays_in_workspace(tools, name):
    tools.get("bash").execute(command="ln -s /usr/bin external; ln -s /etc/passwd passwd; mkfifo pipe")
    execute = tools.get(name).execute
    with pytest.raises(RuntimeError, match="Path not found"):
        execute(pattern="*", path="missing")
    with pytest.raises(ValueError, match="path"):
        execute(pattern="*", path="../etc")
    for path in ("external", "external/bash"):
        with pytest.raises(RuntimeError, match="Symbolic links are not allowed"):
            execute(pattern="*", path=path)
    if name == "grep":
        assert execute(pattern="root:", literal=True) == "No matches found"
    else:
        assert execute(pattern="external/*") == "No files found matching pattern"


def test_ls_lists_root_and_dotfiles(tools):
    write = tools.get("write").execute
    for name in [".hidden", "bee.txt", "Ant/leaf.txt"]:
        write(path=name, content="")
    ls = tools.get("ls").execute
    assert ls(path=".", limit=None) == ls() == ".hidden\nAnt/\nbee.txt"
    assert ls(path="Ant") == "leaf.txt"
    assert ls(path="./", limit=1) == ".hidden\n\n[1 entries limit reached. Use limit=2 for more]"


def test_managed_bash_background_output_wait_and_kill(monkeypatch):
    monkeypatch.setattr(pi_managed_bash, "_SECONDS_PER_MINUTE", 0.1)
    with BubblewrapSandbox().open_session() as session:
        tools = build_pi_tools(lambda: session, managed_bash=True)
        bash = tools.get("bash").execute
        manage = tools.get("bash_manage").execute
        started = bash(
            command="echo started; while [ ! -f ready ]; do sleep .02; done; echo done",
            timeout_min=1,
        )
        bash_id = re.fullmatch(r"(b-[a-f0-9]{8}): backgrounded", started.splitlines()[0])[1]
        assert "exceeded timeout_min=1" in started
        assert manage(action="output", bash_id=bash_id) == f"{bash_id}: running\nstarted\n"
        assert bash_id in manage(action="list")
        tools.get("write").execute(path="ready", content="")
        assert manage(action="wait", bash_id=bash_id) == f"{bash_id}: exited (exit code 0)\nstarted\ndone\n"
        assert manage(action="list") == "No managed bash tasks."
        assert bash_id in manage(action="list", include_completed=True)

        started = bash(command="sleep 20", background=True)
        bash_id = re.fullmatch(r"(b-[a-f0-9]{8}): started", started)[1]
        assert manage(action="kill", bash_id=bash_id) == f"{bash_id} killed"
        assert pi_managed_bash.managed_bash_notices(session) == ""
        with pytest.raises(RuntimeError, match=rf"{bash_id}: killed"):
            manage(action="wait", bash_id=bash_id)


def test_managed_bash_defaults_null_and_rejects_non_booleans():
    with BubblewrapSandbox().open_session() as session:
        tools = build_pi_tools(lambda: session, managed_bash=True)
        bash = tools.get("bash").execute
        manage = tools.get("bash_manage").execute
        assert bash(command="echo ok", timeout_min=None, background=None).endswith("\nok\n")
        with pytest.raises(TypeError, match="background must be a boolean"):
            bash(command="true", background="false")
        with pytest.raises(TypeError, match="include_completed must be a boolean"):
            manage(action="list", include_completed="false")
        assert manage(action="list", include_completed=None) == "No managed bash tasks."


def test_close_stops_managed_background_job():
    session = BubblewrapSandbox().open_session()
    with session:
        tools = build_pi_tools(lambda: session, managed_bash=True)
        bash = tools.get("bash").execute
        manage = tools.get("bash_manage").execute
        result = bash(command="while :; do echo heartbeat; sleep .02; done > beat", background=True)
        bash_id = result.split(":")[0]
        assert manage(action="detach", bash_id=bash_id) == f"{bash_id} detached from quiescence tracking."
        bash(command="until [ -s beat ]; do sleep .02; done")
        with open(os.path.join(session.workdir, "beat"), "rb") as log:
            session.close()
            before = os.fstat(log.fileno()).st_size
            time.sleep(0.15)
            assert before > 0 and os.fstat(log.fileno()).st_size == before


@pytest.mark.parametrize("operation", ["foreground", "wait", "stock"])
def test_interactive_shell_does_not_wait_for_a_grading_slot(monkeypatch, operation):
    gate = ExecutionGate(1)
    monkeypatch.setattr(bubblewrap, "sandbox_execution_gate", gate)
    with BubblewrapSandbox().open_session() as session, ThreadPoolExecutor(max_workers=1) as threads:
        tools = build_pi_tools(lambda: session, managed_bash=operation != "stock")
        bash = tools.get("bash").execute
        bash(command="true")
        if operation == "wait":
            bash_id = bash(command="sleep .1; echo interactive", background=True).split(":")[0]
            handler, args = tools.get("bash_manage").execute, {"action": "wait", "bash_id": bash_id}
        else:
            handler, args = bash, {"command": "sleep .1; echo interactive"}
        with gate.slot():
            assert "interactive" in threads.submit(handler, **args).result(timeout=3)


def test_shell_tmpfs_is_bounded():
    with BubblewrapSandbox().open_session() as session:
        tools = build_pi_tools(lambda: session, managed_bash=True)
        bash = tools.get("bash").execute
        stat = "stat -f -c '%S %b %f' /tmp"
        before = bash(command=stat)
        size, blocks, _ = map(int, before.splitlines()[-1].split())
        assert size * blocks <= 128 * 1024**2


def test_completed_foreground_captures_release_tmpfs_space():
    with BubblewrapSandbox().open_session() as session:
        tools = build_pi_tools(lambda: session, managed_bash=True)
        bash = tools.get("bash").execute
        stat = "stat -f -c %f /tmp"
        before = bash(command=stat)
        assert bash(command="head -c 1048576 /dev/zero").endswith("\0" * 4096)
        assert bash(command=stat) == before
        assert tools.get("bash_manage").execute(action="list", include_completed=True) == "No managed bash tasks."


@pytest.mark.parametrize("override", [None, "1"])
def test_shell_cpu_limit_is_inherited_by_commands_and_children(monkeypatch, override):
    if override is None:
        monkeypatch.delenv("HALO_SANDBOX_SHELL_CPU_SECONDS", raising=False)
    else:
        monkeypatch.setenv("HALO_SANDBOX_SHELL_CPU_SECONDS", override)
    with BubblewrapSandbox().open_session() as session:
        command = """ulimit -St; bash -c 'ulimit -Ht'"""
        stock = build_pi_tools(lambda: session).get("bash").execute
        managed = build_pi_tools(lambda: session, managed_bash=True).get("bash").execute
        soft = int(override) if override is not None else 59 * 60
        for output in (stock(command=command), managed(command=command)):
            assert list(map(int, output.splitlines()[-2:])) == [soft, soft + 1]


@pytest.mark.parametrize("mode", ["stock", "foreground", "background"])
def test_bash_reports_cpu_limit(monkeypatch, mode):
    monkeypatch.setenv("HALO_SANDBOX_SHELL_CPU_SECONDS", "1")
    with BubblewrapSandbox().open_session() as session:
        tools = build_pi_tools(lambda: session, managed_bash=mode != "stock")
        bash = tools.get("bash").execute
        command = """echo starting; python -c '
import time
end = time.process_time() + 2
while time.process_time() < end:
    pass
'"""
        if mode == "background":
            bash_id = bash(command=command, background=True).split(":")[0]
            deadline = time.monotonic() + 10
            while not (notice := pi_managed_bash.managed_bash_notices(session)) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert "CPU time limit of 1 second" in notice
            handler, args = tools.get("bash_manage").execute, {"action": "output", "bash_id": bash_id}
        else:
            handler, args = bash, {"command": command}
        with pytest.raises(RuntimeError, match="CPU time limit of 1 second") as error:
            handler(**args)
        assert "starting" in str(error.value)
        assert bash(command="echo still alive").splitlines()[-1] == "still alive"


def test_managed_tail_starts_at_a_utf8_boundary():
    with BubblewrapSandbox().open_session() as session:
        bash = build_pi_tools(lambda: session, managed_bash=True).get("bash").execute
        assert bash(command="""python -c 'print("€" * 1500, end="")'""").split("\n")[1] == "€" * 1365


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
