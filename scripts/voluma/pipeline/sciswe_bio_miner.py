#!/usr/bin/env python3
"""SciSWE-Bio Commit Miner & Offline Halo Container Verifier.

Mines real scientific, numerical, and biomedical-imaging bug-fix commits from
pure-Python open-source repositories, strictly verifies every candidate inside
`public.ecr.aws/whitecircle/halo:blackwell-1.3.1` with `--network none` and zero
`pip install` (requiring `F2P > 0` and `P2F = 0`), and writes:
  - `<work-root>/sciswe_bio_tasks.jsonl`
  - `<work-root>/summary.json`
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DOCKER_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
WORK_ROOT = Path(os.environ.get("SCI_SWE_WORK_ROOT", "sciswe_bio_work"))
REPOS_DIR = WORK_ROOT / "repos"
TMP_VERIFY_DIR = WORK_ROOT / "tmp_verify"
OUT_JSONL = WORK_ROOT / "sciswe_bio_tasks.jsonl"
OUT_SUMMARY = WORK_ROOT / "summary.json"


@dataclass(frozen=True)
class RepoSpec:
    repo: str
    local_name: str
    rev_ref: str
    pythonpath: str
    extra_pytest_args: tuple[str, ...]
    cap: int
    max_candidates: int
    domain_desc: str


REPO_SPECS: list[RepoSpec] = [
    RepoSpec(
        repo="nipy/nibabel",
        local_name="nibabel",
        rev_ref="HEAD",
        pythonpath=".",
        extra_pytest_args=(),
        cap=22,
        max_candidates=160,
        domain_desc="neuroimaging file formats, voxel/affine geometry, and header math (NIfTI, GIFTI, MGH, PAR/REC)",
    ),
    RepoSpec(
        repo="Project-MONAI/MONAI",
        local_name="MONAI",
        rev_ref="HEAD",
        pythonpath=".",
        extra_pytest_args=(),
        cap=18,
        max_candidates=160,
        domain_desc="medical imaging deep learning, 3D spatial/intensity transforms, segmentation losses, and clinical evaluation metrics",
    ),
    RepoSpec(
        repo="pydicom/pydicom",
        local_name="pydicom",
        rev_ref="f5eeee0^",  # pre-v3 commits (pure PYTHONPATH=. without importlib.metadata)
        pythonpath=".",
        extra_pytest_args=(),
        cap=22,
        max_candidates=160,
        domain_desc="medical DICOM imaging datasets, pixel arrays, rescale/LUT transforms, value representations, and metadata",
    ),
    RepoSpec(
        repo="ccpem/mrcfile",
        local_name="mrcfile",
        rev_ref="HEAD",
        pythonpath=".:src",
        extra_pytest_args=(),
        cap=18,
        max_candidates=160,
        domain_desc="Cryo-EM 3D biomedical imaging volumes (MRC2014 headers, voxel sizes, extended headers, and array I/O)",
    ),
    RepoSpec(
        repo="jeetsukumaran/DendroPy",
        local_name="DendroPy",
        rev_ref="HEAD",
        pythonpath=".:src",
        extra_pytest_args=(),
        cap=15,
        max_candidates=160,
        domain_desc="computational phylogenetics and evolutionary biology (Newick/NEXUS trees, bipartitions, coalescent, and birth-death models)",
    ),
    RepoSpec(
        repo="networkx/networkx",
        local_name="networkx",
        rev_ref="HEAD",
        pythonpath=".",
        extra_pytest_args=(),
        cap=25,
        max_candidates=180,
        domain_desc="scientific and biological graph algorithms (shortest paths, flow, centrality, trees, matching, and spectral methods)",
    ),
    RepoSpec(
        repo="pydata/xarray",
        local_name="xarray",
        rev_ref="HEAD",
        pythonpath=".",
        extra_pytest_args=("-c", "/dev/null", "--rootdir=."),
        cap=25,
        max_candidates=180,
        domain_desc="scientific N-dimensional labeled arrays (coordinate indexing, alignment, interpolation, rolling/groupby, and NaN handling)",
    ),
]

# Keywords indicating a real bug fix vs pure feature/chore
BUG_INTENT_RE = re.compile(
    r"\b("
    r"fix(?:es|ed|ing)?|bug(?:fix)?|wrong|incorrect(?:ly)?|broken|regress(?:ion)?|"
    r"prevent(?:s|ed|ing)?|correct(?:s|ed|ing)?|error|crash(?:es|ed|ing)?|"
    r"fail(?:s|ed|ing|ure)?|nan|inf|overflow|underflow|corrupt(?:ed|ion)?|"
    r"invalid|mismatch|off[- ]by[- ]one|edge[- ]case|handle[sd]?|avoid(?:s|ed|ing)?|"
    r"issue|problem|properly|unexpected|spurious|silent(?:ly)?|missing|lost|drop(?:ped|s)?"
    r")\b",
    re.IGNORECASE,
)

SCI_DOMAIN_RE = re.compile(
    r"\b("
    r"nan|inf|affine|voxel|spacing|rescale|dtype|overflow|underflow|shape|slice|index|"
    r"boundary|sign|order|transpose|orientation|precision|rounding|tolerance|censor|"
    r"weight|mask|coord(?:inate)?s?|unit|header|pixel|frame|sequence|parse|corrupt|"
    r"dim(?:ension)?s?|axis|axes|broadcast|align|interp(?:olat\w*)?|window|lut|"
    r"endian|matrix|quaternion|sform|qform|zoom|pad|crop|tree|node|edge|graph|path|"
    r"cycle|flow|distance|split|bipartition|newick|nexus|mrc|nifti|gifti|dicom|vr|"
    r"uid|tag|charset|encode|decode|compress|zero|empty|negative|singular|degenerate|"
    r"duplicate|scalar|array|float|int|uint|byte|buffer|offset|stride|scale|slope|"
    r"intercept|norm|metric|kernel|rolling|coarsen|groupby|resample|chunk|memory|memmap"
    r")\b",
    re.IGNORECASE,
)

EXCLUDE_SUBJECT_RE = re.compile(
    r"("
    r"^(?:REL|DOC|DOCS|MNT|MAINT|STY|STYLE|BLD|BUILD|CI|CHORE|TYPING|TEST|TESTS|DEP|DEPREC|ENH|FEAT|API|RF|REF|REFACTOR)\s*[:(]|"
    r"^(?:revert|maintenance|refactor)\b|"
    r"\b(?:mypy|flake8|ruff|black|isort|pre-commit|linter|linting|pyright|pylint|"
    r"type\s*hint|type\s*annotation|typing|docstring|typo|deprecat\w*|futurewarning|"
    r"pendingdeprecation|pyproject|setup\.cfg|setup\.py|github\s*actions|workflow|"
    r"bump\s*version|release\s+\d|changelog|whatsnew|what's\s*new|"
    r"python\s*2|python\s*3\.[6789]|drop\s*support|pkg_resources|distutils|"
    r"np\.int\b|np\.bool\b|np\.float\b|np\.str\b|np\.object\b|"
    r"refactor\s*test|clean\s*up\s*test|merge\s*pull\s*request|merge\s*branch|"
    r"add\s*support\s*for|implement\s+new|new\s+feature)\b"
    r")",
    re.IGNORECASE,
)

EXCLUDED_PATH_PARTS = (
    "docs/",
    "doc/",
    "examples/",
    "example/",
    "benchmarks/",
    "benchmark/",
    "scripts/",
    "tools/",
    "ci/",
    ".github/",
)

NON_SOURCE_FILES = {
    "setup.py",
    "conftest.py",
    "_version.py",
    "version.py",
    "versioneer.py",
}


def is_test_py(path: str) -> bool:
    if not path.endswith(".py"):
        return False
    p = path.replace("\\", "/")
    base = os.path.basename(p)
    parts = p.split("/")
    if base == "conftest.py":
        return False
    if base.startswith("test_") or base.endswith("_test.py"):
        return True
    if any(part in ("tests", "test", "testsuite", "Tests") for part in parts[:-1]):
        return base.startswith("test") or base.endswith("_test.py")
    return False


def is_src_py(path: str) -> bool:
    if not path.endswith(".py"):
        return False
    if is_test_py(path):
        return False
    p = path.replace("\\", "/")
    base = os.path.basename(p)
    if base in NON_SOURCE_FILES:
        return False
    if any(p.startswith(prefix) or f"/{prefix}" in p for prefix in EXCLUDED_PATH_PARTS):
        return False
    parts = p.split("/")
    return not any(part in ("tests", "test", "testsuite", "Tests", "testing") for part in parts[:-1])


@dataclass
class CommitCandidate:
    spec: RepoSpec
    sha: str
    parent_sha: str
    date: str
    subject: str
    body: str
    src_files: list[str]
    test_files: list[str]
    src_churn: int
    sci_score: int


def run_git(repo_dir: Path, args: list[str], check: bool = True) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo_dir)] + args,
        capture_output=True,
        text=True,
        errors="replace",
    )
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def scan_repo_candidates(spec: RepoSpec, stats: dict[str, int]) -> list[CommitCandidate]:
    repo_dir = REPOS_DIR / spec.local_name
    # Record format: RS + sha + US + parents + US + date + US + subject + US + body + GS
    fmt = "%x1e%H%x1f%P%x1f%cI%x1f%s%x1f%b%x1d"
    out = run_git(repo_dir, ["log", "--no-merges", "--numstat", f"--format={fmt}", spec.rev_ref])
    records = out.split("\x1e")
    candidates: list[CommitCandidate] = []

    for rec in records:
        if not rec.strip():
            continue
        header_part, _, numstat_part = rec.partition("\x1d")
        fields = header_part.split("\x1f")
        if len(fields) < 5:
            continue
        sha, parents_str, date_str, subject, body = (
            fields[0].strip(),
            fields[1].strip(),
            fields[2].strip(),
            fields[3].strip(),
            fields[4].strip(),
        )
        stats["scanned_commits"] += 1
        parents = parents_str.split()
        if len(parents) != 1:
            stats["reject_not_single_parent"] += 1
            continue
        parent_sha = parents[0]

        src_files: list[str] = []
        test_files: list[str] = []
        src_churn = 0
        binary_src = False

        for line in numstat_part.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            added_s, deleted_s, fpath = parts[0], parts[1], parts[2]
            if "=>" in fpath:
                # Rename: skip complex renames
                binary_src = True
                break
            if is_test_py(fpath):
                test_files.append(fpath)
            elif is_src_py(fpath):
                if added_s == "-" or deleted_s == "-":
                    binary_src = True
                    break
                src_files.append(fpath)
                src_churn += int(added_s) + int(deleted_s)

        if binary_src:
            stats["reject_rename_or_binary"] += 1
            continue
        if not (1 <= len(src_files) <= 4):
            stats["reject_src_file_count"] += 1
            continue
        if not (1 <= len(test_files) <= 4):
            stats["reject_test_file_count"] += 1
            continue
        if not (1 <= src_churn <= 250):
            stats["reject_src_churn"] += 1
            continue

        if EXCLUDE_SUBJECT_RE.search(subject):
            stats["reject_excluded_subject"] += 1
            continue

        full_msg = f"{subject}\n{body}"
        if not BUG_INTENT_RE.search(full_msg):
            stats["reject_no_bug_signal"] += 1
            continue

        sci_hits = len({m.group(0).lower() for m in SCI_DOMAIN_RE.finditer(full_msg)})
        if sci_hits == 0:
            stats["reject_no_sci_signal"] += 1
            continue

        candidates.append(
            CommitCandidate(
                spec=spec,
                sha=sha,
                parent_sha=parent_sha,
                date=date_str,
                subject=subject,
                body=body,
                src_files=sorted(src_files),
                test_files=sorted(test_files),
                src_churn=src_churn,
                sci_score=sci_hits,
            )
        )

    # Sort: prefer higher scientific keyword density and newer commits
    candidates.sort(key=lambda c: (min(c.sci_score, 4), c.date), reverse=True)
    return candidates[: spec.max_candidates]


def has_substantive_code_change(diff_text: str) -> bool:
    for line in diff_text.splitlines():
        if not (line.startswith("+") or line.startswith("-")):
            continue
        if line.startswith("+++") or line.startswith("---"):
            continue
        code = line[1:].strip()
        if not code:
            continue
        if code.startswith("#") or code.startswith('"""') or code.startswith("'''"):
            continue
        if code.startswith("from __future__"):
            continue
        return True
    return False


def archive_commit(repo_dir: Path, sha: str, dest: Path) -> bool:
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    p1 = subprocess.Popen(
        ["git", "-C", str(repo_dir), "archive", sha],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    p2 = subprocess.Popen(
        ["tar", "-x", "-C", str(dest)],
        stdin=p1.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert p1.stdout is not None
    p1.stdout.close()
    _, err2 = p2.communicate(timeout=30)
    _, err1 = p1.communicate(timeout=30)
    return p1.returncode == 0 and p2.returncode == 0


def parse_junit_xml(xml_path: Path) -> tuple[dict[str, str], dict[str, str], int, int]:
    """Return (status_by_id, failure_msg_by_id, n_failures, n_errors)."""
    status_by_id: dict[str, str] = {}
    msg_by_id: dict[str, str] = {}
    n_fail = 0
    n_err = 0
    if not xml_path.exists():
        return status_by_id, msg_by_id, 0, 1
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError:
        return status_by_id, msg_by_id, 0, 1
    root = tree.getroot()
    for tc in root.iter("testcase"):
        cls = tc.attrib.get("classname", "")
        name = tc.attrib.get("name", "")
        tid = f"{cls}::{name}" if cls else name
        failure = tc.find("failure")
        error = tc.find("error")
        skipped = tc.find("skipped")
        if failure is not None:
            status_by_id[tid] = "failed"
            msg_by_id[tid] = (failure.attrib.get("message", "") + "\n" + (failure.text or "")).strip()
            n_fail += 1
        elif error is not None:
            status_by_id[tid] = "error"
            msg_by_id[tid] = (error.attrib.get("message", "") + "\n" + (error.text or "")).strip()
            n_err += 1
        elif skipped is not None:
            status_by_id[tid] = "skipped"
        else:
            status_by_id[tid] = "passed"
    return status_by_id, msg_by_id, n_fail, n_err


NODEID_STATUS_RE = re.compile(r"^(.+?::.+?)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b")


def parse_pytest_verbose(stdout: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in stdout.splitlines():
        m = NODEID_STATUS_RE.match(line.strip())
        if m:
            out[m.group(1).strip()] = m.group(2).lower()
    return out


NEW_API_FAILURE_RE = re.compile(
    r"("
    r"\bImportError\b|\bModuleNotFoundError\b|\bSyntaxError\b|"
    r"AttributeError:\s*module\s+['\"][^'\"]+['\"]\s+has no attribute|"
    r"TypeError:\s*\w+\(\)\s+got an unexpected keyword argument"
    r")"
)


def run_pytest_in_container(
    container_name: str,
    rel_work_dir: str,
    pythonpath: str,
    test_files: list[str],
    extra_args: tuple[str, ...],
    rel_xml_path: str,
    timeout_s: int = 30,
) -> tuple[int, str, float, bool]:
    cmd = [
        "docker",
        "exec",
        "-w",
        f"/work/{rel_work_dir}",
        "-e",
        f"PYTHONPATH={pythonpath}",
        container_name,
        "python",
        "-m",
        "pytest",
        *test_files,
        "-v",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        *extra_args,
        f"--junitxml=/work/{rel_xml_path}",
    ]
    t0 = time.monotonic()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout_s)
        dt = time.monotonic() - t0
        return r.returncode, r.stdout + "\n" + r.stderr, dt, False
    except subprocess.TimeoutExpired:
        dt = time.monotonic() - t0
        return -1, "TIMEOUT", dt, True


def verify_candidate(
    cand: CommitCandidate,
    container_name: str,
) -> tuple[str, dict[str, Any] | None]:
    repo_dir = REPOS_DIR / cand.spec.local_name
    short_sha = cand.sha[:10]
    tag = f"{cand.spec.local_name}_{short_sha}"
    fix_rel = f"tmp_verify/{tag}_fix"
    parent_rel = f"tmp_verify/{tag}_parent"
    fix_xml_rel = f"tmp_verify/{tag}_fix.xml"
    parent_xml_rel = f"tmp_verify/{tag}_parent.xml"

    fix_dir = WORK_ROOT / fix_rel
    parent_dir = WORK_ROOT / parent_rel
    fix_xml = WORK_ROOT / fix_xml_rel
    parent_xml = WORK_ROOT / parent_xml_rel

    try:
        # Check parent exists in local shallow repo
        r_chk = subprocess.run(
            ["git", "-C", str(repo_dir), "cat-file", "-e", f"{cand.parent_sha}^{{commit}}"],
            capture_output=True,
        )
        if r_chk.returncode != 0:
            return "reject_missing_parent_in_shallow", None

        # Check substantive code diff
        gold_patch = run_git(repo_dir, ["diff", cand.parent_sha, cand.sha, "--", *cand.src_files])
        if not has_substantive_code_change(gold_patch):
            return "reject_non_substantive_diff", None
        test_patch = run_git(repo_dir, ["diff", cand.parent_sha, cand.sha, "--", *cand.test_files])
        if not test_patch.strip():
            return "reject_empty_test_patch", None

        # 1. Extract fix commit
        if not archive_commit(repo_dir, cand.sha, fix_dir):
            return "reject_archive_fix_failed", None

        # Verify all changed test files exist in fix_dir
        existing_test_files = [tf for tf in cand.test_files if (fix_dir / tf).exists()]
        if not existing_test_files:
            return "reject_test_file_deleted", None

        # Skip MONAI distributed / parameterized tests early (not installed / hang without multi-GPU)
        if cand.spec.local_name == "MONAI":
            for tf in existing_test_files:
                if "dist" in os.path.basename(tf):
                    return "reject_monai_dist_test", None
                txt = (fix_dir / tf).read_text(encoding="utf-8", errors="ignore")
                if "parameterized" in txt:
                    return "reject_monai_parameterized_dep", None

        rc_fix, out_fix, dt_fix, to_fix = run_pytest_in_container(
            container_name,
            fix_rel,
            cand.spec.pythonpath,
            existing_test_files,
            cand.spec.extra_pytest_args,
            fix_xml_rel,
            timeout_s=30,
        )
        if to_fix:
            return "reject_fix_timeout", None
        if rc_fix != 0:
            return "reject_fix_failed", None

        fix_xml_status, _, fix_nf, fix_ne = parse_junit_xml(fix_xml)
        fix_verbose = parse_pytest_verbose(out_fix)
        if fix_nf > 0 or fix_ne > 0:
            return "reject_fix_xml_errors", None
        fix_passed_v = {k for k, v in fix_verbose.items() if v == "passed"}
        if not fix_passed_v:
            return "reject_fix_zero_passed", None

        # 2. Extract parent commit and overlay ONLY changed test files from fix
        if not archive_commit(repo_dir, cand.parent_sha, parent_dir):
            return "reject_archive_parent_failed", None

        for tf in cand.test_files:
            src_tf = fix_dir / tf
            dst_tf = parent_dir / tf
            if src_tf.exists():
                dst_tf.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_tf, dst_tf)
            elif dst_tf.exists():
                dst_tf.unlink()

        rc_par, out_par, _, to_par = run_pytest_in_container(
            container_name,
            parent_rel,
            cand.spec.pythonpath,
            existing_test_files,
            cand.spec.extra_pytest_args,
            parent_xml_rel,
            timeout_s=30,
        )
        if to_par:
            return "reject_parent_timeout", None
        if rc_par == 0:
            return "reject_parent_passed_no_f2p", None

        par_xml_status, par_xml_msgs, par_nf, par_ne = parse_junit_xml(parent_xml)
        par_verbose = parse_pytest_verbose(out_par)

        if par_ne > 0 or par_nf == 0:
            return "reject_parent_collection_or_setup_error", None

        # Reject new-API-symbol / signature-change errors (prefer genuine behavioral/numerical bug fixes)
        for tid, msg in par_xml_msgs.items():
            if par_xml_status.get(tid) == "failed" and NEW_API_FAILURE_RE.search(msg):
                return "reject_new_api_symbol_or_kwarg", None

        f2p_tests = sorted(t for t in fix_passed_v if par_verbose.get(t) == "failed")
        p2p_tests = sorted(t for t in fix_passed_v if par_verbose.get(t) == "passed")
        if not f2p_tests:
            return "reject_no_matched_f2p_nodeid", None

        # Build canonical pytest command
        extra_str = (" " + " ".join(cand.spec.extra_pytest_args)) if cand.spec.extra_pytest_args else ""
        pytest_cmd = (
            f"PYTHONPATH={cand.spec.pythonpath} pytest {' '.join(existing_test_files)}{extra_str} -q --tb=short"
        )

        prompt = build_clean_prompt(cand, existing_test_files)
        record = {
            "id": f"sciswe-{cand.spec.local_name.lower()}-{short_sha}",
            "repo": cand.spec.repo,
            "commit_sha": cand.sha,
            "parent_sha": cand.parent_sha,
            "commit_date": cand.date,
            "commit_subject": cand.subject,
            "commit_body": cand.body,
            "changed_src_files": cand.src_files,
            "changed_test_files": existing_test_files,
            "gold_patch": gold_patch,
            "test_patch": test_patch,
            "pytest_cmd": pytest_cmd,
            "f2p_tests": f2p_tests,
            "p2p_count": len(p2p_tests),
            "verify_runtime_s": round(dt_fix, 2),
            "split": "",  # assigned after all repos finish
            "prompt": prompt,
        }
        return "verified", record
    finally:
        for p in (fix_dir, parent_dir):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        for p in (fix_xml, parent_xml):
            if p.exists():
                with contextlib.suppress(OSError):
                    p.unlink()


# --- Clean prompt generation (zero leakage of SHA, PR#, or gold fix) ---

PREFIX_RE = re.compile(
    r"^(?:(?:BF|BUG|FIX|BUGFIX|ENH|WIP|PATCH|HOTFIX)(?:\([^)]*\))?\s*[:/-]\s*|\[\s*(?:BUG|FIX|BUGFIX)\s*\]\s*)+",
    re.IGNORECASE,
)
PR_ISSUE_REF_RE = re.compile(
    r"(?:\(\s*(?:GH-?|#|PR\s*#?)\d+\s*\)|"
    r"\b(?:fixes|fixed|fix|closes|closed|close|resolves|resolved|resolve|refs?|see)\s*[:#-]?\s*(?:#|GH-)\d+\b|"
    r"\b(?:pr|issue)\s*#?\d+\b|"
    r"\bGH-\d+\b|(?<!\w)#\d+\b|"
    r"\(\s*L\d+(?:\s*[-–]\s*L?\d+)?\s*\)|"
    r"https?://\S+)",
    re.IGNORECASE,
)
SHA_RE = re.compile(r"\b[0-9a-f]{7,40}\b", re.IGNORECASE)
TRAILER_LINE_RE = re.compile(
    r"^\s*(?:signed-off-by|co-authored-by|reviewed-by|acked-by|tested-by|reported-by|closes|fixes|resolves|see also|pr|issue)\s*:",
    re.IGNORECASE,
)
SPOILER_CLAUSE_RE = re.compile(
    r"\s+(?:by\s+(?:using|calling|checking|adding|removing|replacing|converting|casting|setting|passing|ensuring|avoiding|handling)\b.+|"
    r"instead\s+of\b.+)$",
    re.IGNORECASE,
)


def sanitize_text(text: str, sha: str, parent_sha: str) -> str:
    s = PR_ISSUE_REF_RE.sub("", text)
    for h in (sha, sha[:7], sha[:8], sha[:10], parent_sha, parent_sha[:7], parent_sha[:8], parent_sha[:10]):
        s = re.sub(re.escape(h), "", s, flags=re.IGNORECASE)
    s = SHA_RE.sub("", s)
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip(" \t-:;,.")


def build_clean_prompt(cand: CommitCandidate, test_files: list[str]) -> str:
    subj = PREFIX_RE.sub("", cand.subject).strip()
    subj = sanitize_text(subj, cand.sha, cand.parent_sha)
    # Trim spoiler "by using ..." clause if what remains is still descriptive
    trimmed = SPOILER_CLAUSE_RE.sub("", subj).strip(" \t-:;,.")
    if len(trimmed) >= 24:
        subj = trimmed
    if subj:
        subj = subj[0].upper() + subj[1:]
        if not subj.endswith("."):
            subj += "."

    body_lines: list[str] = []
    for raw_line in cand.body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if TRAILER_LINE_RE.match(line):
            continue
        if line.startswith(("diff --git", "@@", "+++", "---", "```", "> ", "#")):
            continue
        # Skip squash-commit fluff / changelog / lint bullets
        if re.search(
            r"\b(?:whats[- ]?new|release\s+version|pr\s+number|mypy|ruff|flake8|lint|pre-commit|changelog|co-authored)\b",
            line,
            re.IGNORECASE,
        ):
            continue
        # Skip lines that explicitly narrate a code patch ("Changed X to Y", "Replace X with Y")
        if re.match(
            r"^(?:[-*]\s*)?(?:change[sd]?|replace[sd]?|use[sd]?|add(?:ed|s)?|remove[sd]?|move[sd]?|rename[sd]?)\s+`",
            line,
            re.IGNORECASE,
        ):
            continue
        line_no_bullet = re.sub(r"^[-*•]\s*", "", line)
        line_no_bullet = PREFIX_RE.sub("", line_no_bullet).strip()
        cleaned = sanitize_text(line_no_bullet, cand.sha, cand.parent_sha)
        # Skip lines that duplicate the subject
        if cleaned.lower().rstrip(".") == subj.lower().rstrip("."):
            continue
        if len(cleaned) >= 15:
            body_lines.append(cleaned)
        if len(body_lines) >= 2:
            break

    affected_modules = ", ".join(f"`{f}`" for f in cand.src_files)
    context_block = f"\nAdditional context: {' '.join(body_lines)}\n" if body_lines else "\n"

    return (
        f"You are debugging a real scientific computing issue in the `{cand.spec.repo}` repository "
        f"({cand.spec.domain_desc}).\n\n"
        f"## Bug Report\n"
        f"{subj}\n"
        f"{context_block}"
        f"Relevant source area: {affected_modules}.\n\n"
        f"## Task\n"
        f"1. Explore the repository and inspect the relevant source modules and existing tests.\n"
        f"2. Reproduce the incorrect behavior and identify the root cause in the source code.\n"
        f"3. Implement a minimal, numerically/algorithmically sound fix in the source files "
        f"(do not weaken or bypass existing tests).\n"
        f"4. Verify your fix by running the relevant `pytest` test suite offline (no network, no `pip install`).\n"
    )


def audit_no_leakage(records: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    for r in records:
        p = r["prompt"]
        tid = r["id"]
        for needle in (r["commit_sha"], r["commit_sha"][:7], r["parent_sha"][:7]):
            if needle.lower() in p.lower():
                issues.append(f"{tid}: leaks sha {needle}")
        if re.search(r"(?<!\w)#\d+\b|GH-\d+|https?://github\.com", p, re.IGNORECASE):
            issues.append(f"{tid}: leaks PR/issue/URL ref")
        if "diff --git" in p or "@@ -" in p:
            issues.append(f"{tid}: leaks diff hunk")
    return issues


def assign_repo_split(records: list[dict[str, Any]]) -> dict[str, str]:
    """Strict repo-level train/eval split holding out 1-2 repos (~15-25 tasks) for eval."""
    by_repo: dict[str, int] = collections.Counter(r["repo"] for r in records)
    repos = sorted(by_repo.keys())
    # Prefer holding out 1-2 biomedical/scientific repos whose combined count is closest to 20 (in [15, 25])
    best_eval: tuple[str, ...] = ()
    best_dist = 10**9

    # Try 1-repo and 2-repo subsets, keeping at least 3 repos in train
    candidates_subsets: list[tuple[str, ...]] = []
    for i, r1 in enumerate(repos):
        candidates_subsets.append((r1,))
        for r2 in repos[i + 1 :]:
            candidates_subsets.append((r1, r2))

    # Prefer holding out biomedical repos (pydicom/mrcfile/DendroPy) if tied
    bio_pref = {"pydicom/pydicom", "ccpem/mrcfile", "jeetsukumaran/DendroPy", "nipy/nibabel"}

    for sub in candidates_subsets:
        if len(repos) - len(sub) < 3:
            continue
        cnt = sum(by_repo[r] for r in sub)
        if 15 <= cnt <= 25:
            # Prefer closer to 20, and prefer biomedical eval repos
            bio_bonus = -0.5 * sum(1 for r in sub if r in bio_pref)
            score = abs(cnt - 20) + bio_bonus
            if score < best_dist:
                best_dist = score
                best_eval = sub

    if not best_eval:
        # Fallback: pick repo closest to 20% of total
        target = max(10, int(0.22 * len(records)))
        best_eval = (min(repos, key=lambda r: abs(by_repo[r] - target)),)

    split_map = {r: ("eval" if r in best_eval else "train") for r in repos}
    for rec in records:
        rec["split"] = split_map[rec["repo"]]
    return split_map


def start_verifier_container() -> str:
    cname = f"sciswe_bio_verifier_{os.getpid()}"
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
    r = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "",
            "--name",
            cname,
            "-v",
            f"{WORK_ROOT}:/work",
            DOCKER_IMAGE,
            "sleep",
            "infinity",
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Failed to start verifier container: {r.stderr.strip()}")
    return cname


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine & verify SciSWE-Bio commits in Halo blackwell-1.3.1.")
    parser.add_argument("--workers", type=int, default=10, help="Parallel verification workers")
    parser.add_argument("--repos", nargs="*", help="Optional subset of local repo names to mine")
    args = parser.parse_args()

    TMP_VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    specs = [s for s in REPO_SPECS if not args.repos or s.local_name in args.repos]

    overall_stats: dict[str, dict[str, int]] = {}
    verified_records: list[dict[str, Any]] = []

    cname = start_verifier_container()
    print(f"[miner] Started offline verifier container {cname} ({DOCKER_IMAGE}, --network none)", flush=True)
    t_start = time.monotonic()

    try:
        for spec in specs:
            repo_dir = REPOS_DIR / spec.local_name
            if not (repo_dir / ".git").exists():
                print(f"[miner] SKIP {spec.repo}: not cloned at {repo_dir}", flush=True)
                continue

            stats: dict[str, int] = collections.Counter()
            cands = scan_repo_candidates(spec, stats)
            print(
                f"[miner] {spec.repo}: scanned={stats['scanned_commits']} candidates={len(cands)} cap={spec.cap}",
                flush=True,
            )

            repo_verified: list[dict[str, Any]] = []
            # Process in batches so we stop cleanly once we reach spec.cap
            batch_size = max(args.workers * 2, 16)
            idx = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                while idx < len(cands) and len(repo_verified) < spec.cap:
                    batch = cands[idx : idx + batch_size]
                    idx += len(batch)
                    futs = [ex.submit(verify_candidate, c, cname) for c in batch]
                    for fut in concurrent.futures.as_completed(futs):
                        status, rec = fut.result()
                        stats[status] += 1
                        if status == "verified" and rec is not None and len(repo_verified) < spec.cap:
                            repo_verified.append(rec)
                            print(
                                f"  [OK] {rec['id']} | f2p={len(rec['f2p_tests'])} p2p={rec['p2p_count']} "
                                f"t={rec['verify_runtime_s']}s | {rec['commit_subject'][:72]}",
                                flush=True,
                            )

            # Sort deterministically by commit_date desc
            repo_verified.sort(key=lambda r: (r["commit_date"], r["id"]), reverse=True)
            verified_records.extend(repo_verified)
            overall_stats[spec.repo] = dict(stats)
            print(
                f"[miner] {spec.repo}: VERIFIED {len(repo_verified)}/{spec.cap} "
                f"(checked {idx}/{len(cands)} candidates)",
                flush=True,
            )
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        shutil.rmtree(TMP_VERIFY_DIR, ignore_errors=True)

    # Assign strict repo-level split
    split_map = assign_repo_split(verified_records)

    # Audit zero prompt leakage
    leak_issues = audit_no_leakage(verified_records)
    if leak_issues:
        print(f"[miner] WARNING: {len(leak_issues)} leakage issues detected:", file=sys.stderr)
        for li in leak_issues[:20]:
            print(f"  - {li}", file=sys.stderr)

    # Write JSONL
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in verified_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Build summary
    by_repo = collections.Counter(r["repo"] for r in verified_records)
    by_split = collections.Counter(r["split"] for r in verified_records)
    f2p_counts = [len(r["f2p_tests"]) for r in verified_records]
    runtimes = [r["verify_runtime_s"] for r in verified_records]
    rej_totals: dict[str, int] = collections.Counter()
    for rstats in overall_stats.values():
        for k, v in rstats.items():
            rej_totals[k] += v

    summary = {
        "total_verified": len(verified_records),
        "elapsed_s": round(time.monotonic() - t_start, 1),
        "docker_image": DOCKER_IMAGE,
        "verification_command": (
            f"docker run --rm --network none --entrypoint '' -v <repo_dir>:/work {DOCKER_IMAGE} "
            "env PYTHONPATH=<repo_pythonpath> python -m pytest <changed_test_files> -v --tb=short -p no:cacheprovider"
        ),
        "counts_by_repo": dict(sorted(by_repo.items())),
        "counts_by_split": dict(sorted(by_split.items())),
        "repo_split_map": split_map,
        "f2p_stats": {
            "min": min(f2p_counts) if f2p_counts else 0,
            "max": max(f2p_counts) if f2p_counts else 0,
            "mean": round(sum(f2p_counts) / len(f2p_counts), 2) if f2p_counts else 0.0,
            "total_f2p_tests": sum(f2p_counts),
        },
        "runtime_s_stats": {
            "min": min(runtimes) if runtimes else 0.0,
            "max": max(runtimes) if runtimes else 0.0,
            "mean": round(sum(runtimes) / len(runtimes), 2) if runtimes else 0.0,
        },
        "prompt_leakage_issues": len(leak_issues),
        "rejection_breakdown_total": dict(sorted(rej_totals.items())),
        "rejection_breakdown_by_repo": overall_stats,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
