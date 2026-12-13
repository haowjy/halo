#!/usr/bin/env python3
"""SciSWE-Bio v2 Image-Processing & CT/Medical-Imaging Pass.

Mines, curates, bundles, live-verifies (100% offline inside
`public.ecr.aws/whitecircle/halo:blackwell-1.3.1`, `--network none`, zero
`pip install`), and audits real image-processing & CT/medical-imaging bug-fix
tasks for the `train` split of SciSWE-Bio v2.

Usage:
  1. Mine & verify individual candidates:
       python3 sciswe_bio_v2_imaging_pass.py --mine --workers 4
  2. Bundle, live-verify final tasks, append to sciswe_bio_v2_tasks.jsonl,
     update summary_v2.json, and run full prompt/split audit:
       python3 sciswe_bio_v2_imaging_pass.py --bundle --workers 4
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
import statistics
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DOCKER_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
WORK_ROOT = Path(os.environ.get("SCI_SWE_WORK_ROOT", "sciswe_bio_work"))
REPOS_DIR = WORK_ROOT / "repos"
TMP_VERIFY_DIR = WORK_ROOT / "tmp_verify_imaging"
POOL_JSONL = WORK_ROOT / "imaging_verified_pool.jsonl"
V2_JSONL = WORK_ROOT / "sciswe_bio_v2_tasks.jsonl"
V2_SUMMARY = WORK_ROOT / "summary_v2.json"

EVAL_REPOS = {"nipy/nibabel", "Project-MONAI/MONAI"}


@dataclass(frozen=True)
class RepoSpec:
    repo: str
    local_name: str
    rev_ref: str
    pythonpath: str
    extra_pytest_args: tuple[str, ...]
    max_candidates: int
    cap_tasks: int


REPO_SPECS: list[RepoSpec] = [
    RepoSpec(
        repo="kornia/kornia",
        local_name="kornia",
        rev_ref="v0.6.12",
        pythonpath=".",
        extra_pytest_args=("-k", "not onnx and not dynamo and not jit and not gradcheck"),
        max_candidates=260,
        cap_tasks=18,
    ),
    RepoSpec(
        repo="huggingface/pytorch-image-models",
        local_name="timm",
        rev_ref="HEAD",
        pythonpath=".",
        extra_pytest_args=("-k", "not cuda and not gpu and not download and not pretrained"),
        max_candidates=220,
        cap_tasks=18,
    ),
    RepoSpec(
        repo="kymatio/kymatio",
        local_name="kymatio",
        rev_ref="HEAD",
        pythonpath=".",
        extra_pytest_args=("-k", "not cuda and not gpu and not tensorflow and not keras and not jax"),
        max_candidates=120,
        cap_tasks=12,
    ),
    RepoSpec(
        repo="MIC-DKFZ/batchgeneratorsv2",
        local_name="batchgeneratorsv2",
        rev_ref="HEAD",
        pythonpath=".",
        extra_pytest_args=(),
        max_candidates=120,
        cap_tasks=12,
    ),
    RepoSpec(
        repo="loli/medpy",
        local_name="medpy",
        rev_ref="HEAD",
        pythonpath=".",
        extra_pytest_args=(),
        max_candidates=120,
        cap_tasks=12,
    ),
]

BUG_INTENT_RE = re.compile(
    r"\b("
    r"fix(?:es|ed|ing)?|bug(?:fix)?|wrong|incorrect(?:ly)?|broken|regress(?:ion)?|"
    r"prevent(?:s|ed|ing)?|correct(?:s|ed|ing)?|error|crash(?:es|ed|ing)?|"
    r"fail(?:s|ed|ing|ure)?|nan|inf|overflow|underflow|corrupt(?:ed|ion)?|"
    r"invalid|mismatch|off[- ]by[- ]one|edge[- ]case|handle[sd]?|avoid(?:s|ed|ing)?|"
    r"issue|problem|properly|unexpected|spurious|silent(?:ly)?|missing|lost|drop(?:ped|s)?|"
    r"precision|stability|numerical|gradient|backward|shape|dtype|broadcast"
    r")\b",
    re.IGNORECASE,
)

IMAGING_DOMAIN_RE = re.compile(
    r"\b("
    r"filter|blur|gaussian|sobel|laplacian|bilateral|median|canny|edge|gradient|"
    r"morpholog\w*|erosion|dilation|opening|closing|top[-_]?hat|black[-_]?hat|kernel|"
    r"conv(?:olution)?|fft|wavelet|scatter\w*|morlet|harmonic|gabor|dct|stft|"
    r"affine|warp|homography|perspective|rotat\w*|scale|scaling|shear|translat\w*|"
    r"flip|crop|pad(?:ding)?|resiz\w*|resampl\w*|interpolat\w*|grid_sample|align_corners|"
    r"elastic|deform\w*|spatial|geometry|camera|epipolar|triangulat\w*|depth|disparity|"
    r"quaternion|euler|rodrigues|so3|se3|lie|matrix|projection|unproject|ray|voxel|"
    r"color|rgb|hsv|lab|luv|yuv|ycbcr|hls|grayscale|gamma|contrast|brightness|histogram|"
    r"equaliz\w*|clahe|intensity|normalize|threshold|otsu|otsu|"
    r"dice|jaccard|iou|hausdorff|asd|assd|surface|focal|tversky|lovasz|ssim|psnr|"
    r"segment\w*|mask|contour|bbox|box|keypoint|patch|pyramid|octave|nms|"
    r"augment\w*|random|noise|speckle|bias|shading|motion|ghost|artifact|"
    r"tensor|shape|batch|channel|dtype|float|nan|inf|zero|empty|eps|sign|norm|angle"
    r")\b",
    re.IGNORECASE,
)

EXCLUDE_SUBJECT_RE = re.compile(
    r"("
    r"^(?:REL|DOC|DOCS|MNT|MAINT|STY|STYLE|BLD|BUILD|CI|CHORE|TYPING|TEST|TESTS|DEP|DEPREC|RF|REF|REFACTOR)\s*[:(]|"
    r"^(?:revert|maintenance|refactor)\b|"
    r"\b(?:mypy|flake8|ruff|black|isort|pre-commit|linter|linting|pyright|pylint|"
    r"type\s*hint|type\s*annotation|typing|docstring|typo|deprecat\w*|futurewarning|"
    r"pyproject|setup\.cfg|setup\.py|github\s*actions|workflow|dockerfile|"
    r"bump\s*version|release\s+\d|changelog|whatsnew|readme|"
    r"onnx|torchscript|jit\s*script|dynamo|compile|export|"
    r"logging|logger|__repr__|__str__|cli|argparse|packaging|wheel|"
    r"tensorflow|keras|jax|cupy|skcuda|pycuda|cuda\s*only|"
    r"python\s*2|python\s*3\.[6789]|drop\s*support|pkg_resources|distutils)\b"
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
    "docker/",
    "kornia/onnx/",
    "kornia/io/",
    "kornia/x/",
    "kymatio/tensorflow/",
    "kymatio/keras/",
    "kymatio/jax/",
    "medpy/io/",
    "medpy/graphcut/",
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
        # medpy uses tests/metric_/binary.py and similar paths.
        return base not in ("__init__.py", "common.py", "support.py", "utils.py", "conftest.py")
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


def count_patch_loc(patch: str) -> int:
    n = 0
    for line in patch.splitlines():
        if line.startswith(("+++", "---", "@@", "diff ", "index ")):
            continue
        if line.startswith(("+", "-")):
            s = line[1:].strip()
            if s and not s.startswith("#"):
                n += 1
    return n


def has_substantive_code_change(patch: str) -> bool:
    return count_patch_loc(patch) >= 4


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
    domain_score: int


def scan_repo_candidates(spec: RepoSpec) -> list[CommitCandidate]:
    repo_dir = REPOS_DIR / spec.local_name
    fmt = "%x1e%H%x1f%P%x1f%cI%x1f%s%x1f%b%x1d"
    # Scan BOTH squash PRs and first-parent merge commits (diffing M^1..M)
    out = run_git(repo_dir, ["log", "--first-parent", "-m", "--numstat", f"--format={fmt}", spec.rev_ref])
    records = out.split("\x1e")
    seen_shas: set[str] = set()
    candidates: list[CommitCandidate] = []

    for rec in records[1:]:
        if "\x1d" not in rec:
            continue
        hdr, numstat = rec.split("\x1d", 1)
        parts = hdr.split("\x1f")
        if len(parts) < 5:
            continue
        sha, parents_str, date, subject, body = (
            parts[0].strip(),
            parts[1].strip(),
            parts[2].strip(),
            parts[3].strip(),
            parts[4].strip(),
        )
        if not sha or sha in seen_shas:
            continue
        parents = parents_str.split()
        if not parents:
            continue
        parent_sha = parents[0]
        seen_shas.add(sha)

        if EXCLUDE_SUBJECT_RE.search(subject):
            continue
        text = f"{subject}\n{body}"
        if not BUG_INTENT_RE.search(text):
            continue

        src_files: list[str] = []
        test_files: list[str] = []
        src_churn = 0
        skip_commit = False

        for line in numstat.strip().splitlines():
            cols = line.split("\t")
            if len(cols) != 3:
                continue
            add_s, del_s, path = cols
            if "=>" in path:
                # Renamed file: skip to avoid fragile patch diffs
                skip_commit = True
                break
            if add_s == "-" or del_s == "-":
                continue
            churn = int(add_s) + int(del_s)
            if is_test_py(path):
                if any(
                    path.startswith(pref)
                    for pref in (
                        "test/onnx/",
                        "tests/onnx/",
                        "test/io/",
                        "tests/io_/",
                        "tests/graphcut_/",
                        "tests/filter_/",
                        "tests/features_/",
                    )
                ):
                    skip_commit = True
                    break
                if os.path.basename(path) in ("test_models.py", "test_model_factory.py"):
                    skip_commit = True
                    break
                if "tensorflow" in path or "keras" in path or "jax" in path:
                    skip_commit = True
                    break
                test_files.append(path)
            elif is_src_py(path):
                src_files.append(path)
                src_churn += churn

        if skip_commit:
            continue
        if not (1 <= len(src_files) <= 6) or not (1 <= len(test_files) <= 6):
            continue
        if not (4 <= src_churn <= 250):
            continue

        # Domain scoring
        domain_hits = {m.group(0).lower() for m in IMAGING_DOMAIN_RE.finditer(text + " " + " ".join(src_files))}
        if not domain_hits:
            continue
        score = len(domain_hits) * 2 + (10 if src_churn >= 20 else (4 if src_churn >= 10 else 0))
        candidates.append(
            CommitCandidate(
                spec=spec,
                sha=sha,
                parent_sha=parent_sha,
                date=date,
                subject=subject,
                body=body,
                src_files=sorted(src_files),
                test_files=sorted(test_files),
                src_churn=src_churn,
                domain_score=score,
            )
        )

    # Sort by domain_score desc, src_churn desc, recency
    candidates.sort(key=lambda c: (c.domain_score, c.src_churn, c.date), reverse=True)
    return candidates[: spec.max_candidates]


def archive_commit(repo_dir: Path, rev: str, dest: Path) -> bool:
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    p1 = subprocess.Popen(["git", "-C", str(repo_dir), "archive", rev], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p2 = subprocess.Popen(
        ["tar", "-x", "-C", str(dest)], stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert p1.stdout is not None
    p1.stdout.close()
    _, err2 = p2.communicate()
    _, err1 = p1.communicate()
    return p1.returncode == 0 and p2.returncode == 0


def parse_junit_xml(xml_path: Path) -> tuple[dict[str, str], dict[str, str], int, int]:
    status_by_id: dict[str, str] = {}
    msg_by_id: dict[str, str] = {}
    n_fail = 0
    n_err = 0
    if not xml_path.exists():
        return status_by_id, msg_by_id, 0, 1
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return status_by_id, msg_by_id, 0, 1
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
    r"AttributeError:\s*module\s+['\"][^'\"]+['\"]\s+has no attribute"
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
        "-e",
        "CUDA_VISIBLE_DEVICES=",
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


def verify_candidate(cand: CommitCandidate, container_name: str) -> tuple[str, dict[str, Any] | None]:
    repo_dir = REPOS_DIR / cand.spec.local_name
    short_sha = cand.sha[:10]
    tag = f"{cand.spec.local_name}_{short_sha}"
    fix_rel = f"tmp_verify_imaging/{tag}_fix"
    parent_rel = f"tmp_verify_imaging/{tag}_parent"
    fix_xml_rel = f"tmp_verify_imaging/{tag}_fix.xml"
    parent_xml_rel = f"tmp_verify_imaging/{tag}_parent.xml"

    fix_dir = WORK_ROOT / fix_rel
    parent_dir = WORK_ROOT / parent_rel
    fix_xml = WORK_ROOT / fix_xml_rel
    parent_xml = WORK_ROOT / parent_xml_rel

    try:
        r_chk = subprocess.run(
            ["git", "-C", str(repo_dir), "cat-file", "-e", f"{cand.parent_sha}^{{commit}}"],
            capture_output=True,
        )
        if r_chk.returncode != 0:
            return "reject_missing_parent", None

        gold_patch = run_git(repo_dir, ["diff", cand.parent_sha, cand.sha, "--", *cand.src_files])
        gold_loc = count_patch_loc(gold_patch)
        if gold_loc < 4 or gold_loc > 250:
            return "reject_loc_bounds", None
        test_patch = run_git(repo_dir, ["diff", cand.parent_sha, cand.sha, "--", *cand.test_files])
        if not test_patch.strip():
            return "reject_empty_test_patch", None

        if not archive_commit(repo_dir, cand.sha, fix_dir):
            return "reject_archive_fix", None
        existing_test_files = [tf for tf in cand.test_files if (fix_dir / tf).exists()]
        if not existing_test_files:
            return "reject_deleted_tests", None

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

        _, _, fix_nf, fix_ne = parse_junit_xml(fix_xml)
        fix_verbose = parse_pytest_verbose(out_fix)
        if fix_nf > 0 or fix_ne > 0:
            return "reject_fix_xml_errors", None
        fix_passed_v = {k for k, v in fix_verbose.items() if v == "passed"}
        if not fix_passed_v:
            return "reject_fix_zero_passed", None

        if not archive_commit(repo_dir, cand.parent_sha, parent_dir):
            return "reject_archive_parent", None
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
            return "reject_parent_collection_or_error", None

        for tid, msg in par_xml_msgs.items():
            if par_xml_status.get(tid) == "failed" and NEW_API_FAILURE_RE.search(msg):
                return "reject_new_api_import_error", None

        f2p_tests = sorted(t for t in fix_passed_v if par_verbose.get(t) == "failed")
        p2p_tests = sorted(t for t in fix_passed_v if par_verbose.get(t) == "passed")
        if not f2p_tests:
            return "reject_no_matched_f2p", None

        extra_str = (
            (" " + " ".join(f'"{a}"' if " " in a else a for a in cand.spec.extra_pytest_args))
            if cand.spec.extra_pytest_args
            else ""
        )
        pytest_cmd = (
            f"PYTHONPATH={cand.spec.pythonpath} pytest {' '.join(existing_test_files)}{extra_str} -q --tb=short"
        )

        rec = {
            "repo": cand.spec.repo,
            "local_name": cand.spec.local_name,
            "commit_sha": cand.sha,
            "parent_sha": cand.parent_sha,
            "commit_date": cand.date,
            "commit_subject": cand.subject,
            "changed_src_files": cand.src_files,
            "changed_test_files": existing_test_files,
            "gold_patch": gold_patch,
            "test_patch": test_patch,
            "pytest_cmd": pytest_cmd,
            "f2p_tests": f2p_tests,
            "p2p_count": len(p2p_tests),
            "gold_loc": gold_loc,
            "verify_runtime_s": round(dt_fix, 2),
        }
        return "verified", rec
    finally:
        for p in (fix_dir, parent_dir):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        for p in (fix_xml, parent_xml):
            if p.exists():
                with contextlib.suppress(OSError):
                    p.unlink()


def start_container(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    r = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            name,
            "--network",
            "none",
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
        raise RuntimeError(f"Failed to start container: {r.stderr}")


def stop_container(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def run_mine(workers: int, only_repos: set[str] | None = None) -> None:
    TMP_VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, Any]] = {}
    if POOL_JSONL.exists():
        for line in POOL_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["commit_sha"]] = r

    cname = f"sciswe_img_mine_{os.getpid()}"
    start_container(cname)
    try:
        for spec in REPO_SPECS:
            if only_repos and spec.local_name not in only_repos:
                continue
            cands = [c for c in scan_repo_candidates(spec) if c.sha not in existing]
            print(
                f"[{spec.repo}] scanned {len(cands)} new candidates (rev={spec.rev_ref}, skipping {sum(1 for r in existing.values() if r['repo'] == spec.repo)} already verified)",
                flush=True,
            )
            counts: collections.Counter[str] = collections.Counter()

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(verify_candidate, c, cname) for c in cands]
                for fut in concurrent.futures.as_completed(futs):
                    status, rec = fut.result()
                    counts[status] += 1
                    if status == "verified" and rec is not None:
                        existing[rec["commit_sha"]] = rec
                        print(
                            f"  VERIFIED {spec.local_name} {rec['commit_sha'][:10]} "
                            f"loc={rec['gold_loc']} f2p={len(rec['f2p_tests'])} "
                            f"t={rec['verify_runtime_s']}s | {rec['commit_subject'][:72]}",
                            flush=True,
                        )
            print(f"[{spec.repo}] summary: {dict(counts)}", flush=True)
    finally:
        stop_container(cname)
        shutil.rmtree(TMP_VERIFY_DIR, ignore_errors=True)

    verified = sorted(existing.values(), key=lambda r: (r["repo"], r["commit_date"]))
    with POOL_JSONL.open("w", encoding="utf-8") as f:
        for r in verified:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(verified)} total verified imaging candidates -> {POOL_JSONL}", flush=True)


# --- Phase 2: Curated Image-Processing & CT/Medical-Imaging Bundles + Bespoke Symptom-Only Prompts ---

# Bespoke, natural, symptom-only descriptions keyed by 10-char commit prefix.
# Strictly zero meta-adjectives ("scientific bugs", "numerical/algorithmic glitches",
# "real scientific computing"), zero .py file paths, zero SHAs, zero PR/issue refs,
# zero past-tense fix spoilers, and zero process coaching.
IMAGING_SYMPTOMS: dict[str, str] = {
    # --- huggingface/pytorch-image-models (timm) ---
    "fff7ec5aa5": (
        "`DropBlock2d` breaks or drops the wrong spatial block footprint when given an even `block_size` "
        "(e.g., `block_size=4` or `6`), and its channel-coupling / keep-ratio scaling doesn't match the "
        "expected drop probability across feature maps."
    ),
    "ffcc1a7cdf": (
        "`max_pool2d_same` and `MaxPool2dSame` compute the wrong `SAME` padding whenever `dilation > 1`, "
        "so dilated 2D max-pooling layers shrink the output spatial dimensions instead of preserving them."
    ),
    "b4f27a150c": (
        "Building a NaFlex training transform with `no_aug=True` ignores the target sequence length during "
        "image resizing, and the NaFlex prefetcher still applies random erasing even when `no_aug=True`."
    ),
    "cd40e58dc7": (
        "`AttentionPool2d` fails or produces misaligned positional embeddings when given rectangular 2D "
        "feature grids (`H != W`) whose aspect ratio differs from a square grid."
    ),
    "69c10a825f": (
        "`avg_pool2d_same` and `AvgPool2dSame` still include external zero-padding pixels in the window "
        "denominator when `count_include_pad=False`, attenuating border pixel averages."
    ),
    "5ed603e28b": (
        "Loading a pretrained `NesT` checkpoint into a model configured for a different `img_size` fails "
        "with a shape mismatch instead of resizing the hierarchical 2D spatial position embeddings."
    ),
    "7424a1f5bd": (
        "Loading a pretrained `PiT` checkpoint at a new `img_size` fails with a parameter shape mismatch "
        "because the 2D spatial position embeddings aren't resampled to the target patch grid."
    ),
    # --- kornia/kornia ---
    "683bc57ead": (
        "Adaptive histogram equalization (`equalize_clahe` / AHE) produces inconsistent clipped tile "
        "histograms and lookup tables on non-contiguous image tensors or high clip limits."
    ),
    "9d594687db": (
        "Image enhancement ops (`adjust_saturation`, `adjust_hue`, `adjust_gamma`, `equalize`, `equalize3d`) "
        "and spatial transforms reject inputs with arbitrary leading batch/volume dimensions instead of "
        "broadcasting cleanly over `(*, H, W)` or `(*, D, H, W)`."
    ),
    "64df24ba31": (
        "`binary_focal_loss_with_logits` has no way to weight positive foreground pixels separately "
        "(`pos_weight`), which makes imbalanced binary segmentation masks hard to balance."
    ),
    "04609cce66": (
        "Epipolar geometry error metrics (`sampson_epipolar_distance` and `symmetrical_epipolar_distance`) "
        "fail on multi-frame / volumetric point and fundamental-matrix tensors with extra leading dimensions."
    ),
    "9d5b5b265b": (
        "Chaining size-changing geometric augmentations (like `Resize`, `RandomCrop`, or `CenterCrop`) "
        "inside `ImageSequential` / `VideoSequential` passes stale spatial dimensions to downstream "
        "augmentations instead of updating the tracked batch shape."
    ),
    "cd6e667a1a": (
        "`total_variation` only accepts 3D or 4D tensors and always sums over pixels, failing on higher-rank "
        "volumetric image batches `(*, H, W)` and lacking a `reduction='mean'` option."
    ),
    "e2a98b9129": (
        "`PinholeCamera` lacks working `project` and `unproject` methods to map 3D world points onto the "
        "2D image plane and back-project 2D pixel coordinates with depth into 3D space."
    ),
    "be99af81a6": (
        "`get_affine_matrix2d` (and affine augmentations using it) computes the wrong transformation matrix "
        "when x and y scale factors differ (anisotropic scaling combined with rotation/translation)."
    ),
    "2d4ea2335f": (
        "`warp_perspective` and `warp_affine` don't support filling out-of-bounds pixels with a custom "
        "background color via `padding_mode='fill'` and `fill_value`."
    ),
    "f182c58d18": (
        "Spatial `resize` fails on image tensors that don't have exactly 4 dimensions `(B, C, H, W)` "
        "instead of treating the last two axes as spatial `(H, W)` for any `(*, H, W)` tensor."
    ),
    "38a46970f4": (
        "`filter2d` always pads to keep the input size and doesn't support `padding='valid'` alongside "
        "`padding='same'` across the border padding modes."
    ),
    "3bff4ee773": (
        "`RandomPerspective` only samples corner perturbations inwards (`'basic'`) and doesn't support "
        "an `'area_preserving'` `sampling_method` that translates corners in any direction."
    ),
    "335231b477": (
        "`fundamental_from_projections` crashes or stacks determinants along the wrong axis when given "
        "batched projection matrices `(B, 3, 4)`."
    ),
    "18d9c3a56a": (
        "Morphological `dilation` and `erosion` produce transposed/corrupted outputs for non-square "
        "structuring elements because the structuring-element mask indexing and erosion padding swap "
        "height and width."
    ),
    "0f3de8f424": (
        "`motion_from_essential_choose_solution` crashes with an assertion or shape error when passed "
        "unbatched 2D inputs together with a 1D correspondence `mask`."
    ),
    "15ee5087e2": (
        "Calling `rgb_to_grayscale` on a `uint8` image with floating-point `rgb_weights` silently "
        "misbehaves or fails late instead of raising a clear `TypeError` for the dtype mismatch."
    ),
    "efcceb0943": (
        "Antialiased `resize` (`antialias=True`) can compute an even Gaussian smoothing kernel size for "
        "certain downscale factors, causing kernel construction to fail."
    ),
    "d763fc1264": (
        "`binary_focal_loss_with_logits` forces an extra channel unsqueeze/squeeze on `dim=1` and breaks "
        "on arbitrary matching `(input, target)` shapes that aren't strictly `(N, 1, *)`."
    ),
    "e11001a2f9": (
        "`equalize_clahe` breaks gradient backpropagation through its lookup-table computation because "
        "integer floor division and unconditional `.floor()` drop gradients."
    ),
    "d1b0089509": (
        "`undistort_image` fails on images with extra leading batch dimensions (or mismatched batch "
        "shapes across `image`, `K`, and `dist`) instead of supporting `(*, C, H, W)` inputs."
    ),
    "bfe74acc2f": (
        "`cross_product_matrix` rejects 3-vector inputs with arbitrary leading batch dimensions `(*, 3)` "
        "and only works on strictly 2D `(B, 3)` tensors."
    ),
    "c134d2fc11": (
        "`RandomMotionBlur` crashes when configured with a wider `kernel_size` tuple range (e.g. `(3, 7)` "
        "with multiple candidate sizes across a batch) because it tries to collapse `ksize_factor` to a "
        "single scalar with `.unique().item()`."
    ),
    "a598482ffe": (
        "`compute_correspond_epilines` (and homogeneous point conversion) rejects volumetric/multi-batch "
        "point and fundamental-matrix tensors `(*, N, 2)` and `(*, 3, 3)`."
    ),
    "437ed9c1fd": (
        "Downscaling an image with `resize(..., antialias=True)` visibly over-blurs the result because "
        "the antialiasing Gaussian `sigma` is set too large relative to the downscale factor."
    ),
    "db792f2fc3": (
        "Running `filter2d` with `padding='same'` and an even-sized (or mixed even/odd) 2D kernel shrinks "
        "the output spatial shape by 1 pixel instead of preserving the input height and width."
    ),
    "f3d89c2854": (
        "`Boxes.from_tensor(boxes, mode='vertices')` produces boxes that are off by 1 pixel on the right "
        "and bottom edges because vertex coordinates aren't converted to the internal inclusive width/height "
        "convention."
    ),
    "8922f72fc1": (
        "`RandomMosaic` pads images along swapped height/width axes when enforcing `output_size` and "
        "mishandles non-transformed samples in the batch."
    ),
    "f696d2fb73": (
        "Indexing a batched `Quaternion` with `q[idx]` returns a raw tensor instead of a `Quaternion` "
        "instance with preserved shape `(1, 4)`."
    ),
}

# Explicit task plan: 18 kornia tasks (12 Big-PRs + 6 multi-bug bundles) + 3 timm tasks (1 Big-PR + 2 multi-bug bundles) = 21 tasks
TASK_PLAN: list[tuple[str, str, list[str]]] = [
    # --- huggingface/pytorch-image-models (3 tasks, 6 bugs) ---
    ("timm", "big_pr", ["fff7ec5aa5"]),
    ("timm", "multi_bug_bundle", ["ffcc1a7cdf", "cd40e58dc7"]),
    ("timm", "multi_bug_bundle", ["b4f27a150c", "69c10a825f", "5ed603e28b"]),
    # --- kornia/kornia (18 tasks, 27 bugs — capped at 18!) ---
    ("kornia", "big_pr", ["683bc57ead"]),
    ("kornia", "big_pr", ["9d594687db"]),
    ("kornia", "big_pr", ["64df24ba31"]),
    ("kornia", "big_pr", ["04609cce66"]),
    ("kornia", "big_pr", ["9d5b5b265b"]),
    ("kornia", "big_pr", ["cd6e667a1a"]),
    ("kornia", "big_pr", ["e2a98b9129"]),
    ("kornia", "big_pr", ["be99af81a6"]),
    ("kornia", "big_pr", ["2d4ea2335f"]),
    ("kornia", "big_pr", ["f182c58d18"]),
    ("kornia", "big_pr", ["38a46970f4"]),
    ("kornia", "big_pr", ["3bff4ee773"]),
    ("kornia", "multi_bug_bundle", ["335231b477", "18d9c3a56a", "0f3de8f424"]),
    ("kornia", "multi_bug_bundle", ["15ee5087e2", "efcceb0943"]),
    ("kornia", "multi_bug_bundle", ["d763fc1264", "e11001a2f9"]),
    ("kornia", "multi_bug_bundle", ["c134d2fc11", "a598482ffe", "437ed9c1fd"]),
    ("kornia", "multi_bug_bundle", ["db792f2fc3", "f3d89c2854"]),
    ("kornia", "multi_bug_bundle", ["8922f72fc1", "f696d2fb73"]),
]

# Natural, varied researcher/engineer prompt templates (ZERO meta-adjectives, ZERO coaching).
SINGLE_TEMPLATES = [
    "We hit an issue in `{repo}` during our imaging pipeline:\n\n{s1}\n\nCould you track down the root cause and fix it?",
    "I'm running into unexpected behavior in `{repo}`:\n\n{s1}\n\nCan you figure out what's going wrong and patch it?",
    "Something looks off in `{repo}` on one of our image-processing workflows:\n\n{s1}\n\nPlease diagnose and fix the underlying bug.",
    "While validating our preprocessing on `{repo}`, we noticed a problem:\n\n{s1}\n\nCould you dig into this and get it fixed?",
    "We've been seeing a failure in `{repo}`:\n\n{s1}\n\nCan you find why this happens and fix it cleanly?",
]

MULTI_TEMPLATES = [
    "We ran into {n_word} separate bugs in `{repo}` while running our imaging pipeline:\n\n{bullets}\n\nCould you investigate and fix {all_phrase} of these?",
    "Our scripts just uncovered {n_word} distinct issues in `{repo}`:\n\n{bullets}\n\nPlease track down the root causes and resolve each of them.",
    "I'm seeing {n_word} unrelated problems in `{repo}` that are blocking our experiments:\n\n{bullets}\n\nCan you diagnose and fix {all_phrase}?",
    "While testing our workflows against `{repo}`, {n_word} different bugs showed up:\n\n{bullets}\n\nPlease look into them and fix {all_phrase} issues.",
    "We hit {n_word} separate issues in `{repo}`:\n\n{bullets}\n\nCould you chase these down and patch them?",
]

N_WORDS = {2: "two", 3: "three"}
ALL_PHRASES = {2: "both", 3: "all three"}


def compose_prompt(repo: str, bugs: list[dict[str, Any]], idx: int) -> str:
    symptoms = [IMAGING_SYMPTOMS[b["commit_sha"][:10]] for b in bugs]
    if len(symptoms) == 1:
        return SINGLE_TEMPLATES[idx % len(SINGLE_TEMPLATES)].format(repo=repo, s1=symptoms[0])
    bullets = "\n".join(f"- {s}" for s in symptoms)
    return MULTI_TEMPLATES[idx % len(MULTI_TEMPLATES)].format(
        repo=repo,
        n_word=N_WORDS[len(symptoms)],
        all_phrase=ALL_PHRASES[len(symptoms)],
        bullets=bullets,
    )


def git_apply_patch(work_dir: Path, patch_text: str) -> tuple[bool, str]:
    r = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=patch_text,
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        errors="replace",
    )
    return r.returncode == 0, (r.stdout + "\n" + r.stderr).strip()


def verify_bundle_task(
    spec: RepoSpec,
    task_kind: str,
    bug_recs: list[dict[str, Any]],
    container_name: str,
    task_idx: int,
) -> tuple[str, dict[str, Any] | None]:
    """Live-verify a single Big-PR or Multi-Bug Bundle on one shared base_commit inside blackwell-1.3.1."""
    repo_dir = REPOS_DIR / spec.local_name
    # Sort bugs chronologically; oldest bug's parent_sha is the shared base_commit
    bug_recs = sorted(bug_recs, key=lambda r: r["commit_date"])
    base_commit = bug_recs[0]["parent_sha"]
    short_base = base_commit[:8]
    short_first = bug_recs[0]["commit_sha"][:8]
    if task_kind == "big_pr":
        task_id = f"sciswe2-bigpr-{spec.local_name.lower()}-{short_first}"
    else:
        task_id = f"sciswe2-bundle-{spec.local_name.lower()}-{len(bug_recs)}bugs-{short_base}"

    tag = f"{task_id}_{os.getpid()}"
    base_rel = f"tmp_verify_imaging/{tag}_base"
    fix_rel = f"tmp_verify_imaging/{tag}_fix"
    base_dir = WORK_ROOT / base_rel
    fix_dir = WORK_ROOT / fix_rel
    xml_paths: list[Path] = []
    t_total = 0.0

    try:
        # 1. Verify combined gold patches apply cleanly onto base_commit
        if not archive_commit(repo_dir, base_commit, fix_dir):
            return f"reject_archive_base:{task_id}", None
        for b in bug_recs:
            ok, err = git_apply_patch(fix_dir, b["gold_patch"])
            if not ok:
                return f"reject_gold_apply_conflict:{task_id}:{b['commit_sha'][:10]}:{err[:120]}", None

        # 2. For each bug:
        #    (a) On base_commit + bug's test_patch: MUST FAIL (F2P > 0, 0 errors)
        #    (b) On base_commit + ALL combined gold_patches + bug's test_patch: MUST PASS (P2F = 0)
        verified_bugs: list[dict[str, Any]] = []
        for bi, b in enumerate(bug_recs):
            # (a) Base + test_patch
            if not archive_commit(repo_dir, base_commit, base_dir):
                return f"reject_archive_base_bug:{task_id}:{bi}", None
            ok_tp, err_tp = git_apply_patch(base_dir, b["test_patch"])
            if not ok_tp:
                return f"reject_base_test_patch_conflict:{task_id}:{b['commit_sha'][:10]}:{err_tp[:120]}", None

            par_xml_rel = f"tmp_verify_imaging/{tag}_b{bi}_par.xml"
            par_xml = WORK_ROOT / par_xml_rel
            xml_paths.append(par_xml)
            rc_par, out_par, dt_par, to_par = run_pytest_in_container(
                container_name,
                base_rel,
                spec.pythonpath,
                b["changed_test_files"],
                spec.extra_pytest_args,
                par_xml_rel,
                timeout_s=30,
            )
            t_total += dt_par
            if to_par or rc_par == 0:
                return f"reject_base_no_fail:{task_id}:{b['commit_sha'][:10]}:rc={rc_par},to={to_par}", None
            par_xml_status, par_xml_msgs, par_nf, par_ne = parse_junit_xml(par_xml)
            par_verbose = parse_pytest_verbose(out_par)
            if par_ne > 0 or par_nf == 0:
                return f"reject_base_error:{task_id}:{b['commit_sha'][:10]}:nf={par_nf},ne={par_ne}", None
            for tid, msg in par_xml_msgs.items():
                if par_xml_status.get(tid) == "failed" and NEW_API_FAILURE_RE.search(msg):
                    return f"reject_base_new_api:{task_id}:{b['commit_sha'][:10]}", None

            # (b) Combined gold_patches + test_patch (work on a fresh copy of fix_dir so test_patches don't collide)
            bug_fix_rel = f"tmp_verify_imaging/{tag}_b{bi}_fix"
            bug_fix_dir = WORK_ROOT / bug_fix_rel
            if bug_fix_dir.exists():
                shutil.rmtree(bug_fix_dir, ignore_errors=True)
            shutil.copytree(fix_dir, bug_fix_dir)
            try:
                ok_tp2, err_tp2 = git_apply_patch(bug_fix_dir, b["test_patch"])
                if not ok_tp2:
                    return f"reject_fix_test_patch_conflict:{task_id}:{b['commit_sha'][:10]}:{err_tp2[:120]}", None

                fix_xml_rel = f"tmp_verify_imaging/{tag}_b{bi}_fix.xml"
                fix_xml = WORK_ROOT / fix_xml_rel
                xml_paths.append(fix_xml)
                rc_fix, out_fix, dt_fix, to_fix = run_pytest_in_container(
                    container_name,
                    bug_fix_rel,
                    spec.pythonpath,
                    b["changed_test_files"],
                    spec.extra_pytest_args,
                    fix_xml_rel,
                    timeout_s=30,
                )
                t_total += dt_fix
                if to_fix or rc_fix != 0:
                    return f"reject_combined_fix_failed:{task_id}:{b['commit_sha'][:10]}:rc={rc_fix},to={to_fix}", None
                _, _, fix_nf, fix_ne = parse_junit_xml(fix_xml)
                fix_verbose = parse_pytest_verbose(out_fix)
                if fix_nf > 0 or fix_ne > 0:
                    return f"reject_combined_fix_xml_err:{task_id}:{b['commit_sha'][:10]}", None
                fix_passed_v = {k for k, v in fix_verbose.items() if v == "passed"}
                f2p_tests = sorted(t for t in fix_passed_v if par_verbose.get(t) == "failed")
                p2p_tests = sorted(t for t in fix_passed_v if par_verbose.get(t) == "passed")
                if not f2p_tests:
                    return f"reject_zero_matched_f2p:{task_id}:{b['commit_sha'][:10]}", None
            finally:
                shutil.rmtree(bug_fix_dir, ignore_errors=True)

            verified_bugs.append(
                {
                    "commit_sha": b["commit_sha"],
                    "commit_subject": b["commit_subject"],
                    "changed_src_files": b["changed_src_files"],
                    "changed_test_files": b["changed_test_files"],
                    "gold_patch": b["gold_patch"],
                    "test_patch": b["test_patch"],
                    "pytest_cmd": b["pytest_cmd"],
                    "f2p_tests": f2p_tests,
                    "p2p_count": len(p2p_tests),
                    "gold_loc": b["gold_loc"],
                }
            )

        task_rec = {
            "id": task_id,
            "task_kind": task_kind,
            "repo": spec.repo,
            "split": "train",
            "base_commit": base_commit,
            "total_gold_loc": sum(x["gold_loc"] for x in verified_bugs),
            "bugs": verified_bugs,
            "num_bugs": len(verified_bugs),
            "total_f2p_tests": sum(len(x["f2p_tests"]) for x in verified_bugs),
            "verify_runtime_s": round(t_total, 2),
            "prompt": compose_prompt(spec.repo, verified_bugs, task_idx),
        }
        return "verified", task_rec
    finally:
        for p in (base_dir, fix_dir):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        for p in xml_paths:
            if p.exists():
                with contextlib.suppress(OSError):
                    p.unlink()


# --- Strict Automated Prompt & Split Audit ---

BOILERPLATE_RE = re.compile(
    r"(You are debugging a real scientific computing issue|## Bug Report|## Task|"
    r"Relevant source area:|Explore the repository|Implement a minimal|"
    r"Verify your fix by running|Please explore|verify with pytest|"
    r"scientific bugs|numerical/algorithmic glitches|real scientific computing)",
    re.IGNORECASE,
)
PR_ISSUE_URL_RE = re.compile(r"(?<!\w)#\d+\b|\bGH-\d+\b|https?://", re.IGNORECASE)
HEX_SHA_RE = re.compile(r"\b[0-9a-f]{7,40}\b", re.IGNORECASE)
PY_PATH_RE = re.compile(r"\b[\w/.-]+\.py\b")
PAST_TENSE_FIX_RE = re.compile(
    r"\b(now uses|was fixed by|fixed by using|changed to use|replaces \w+ with)\b",
    re.IGNORECASE,
)


def audit_dataset(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    issues: list[str] = []
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()
    train_repos: set[str] = set()
    eval_repos: set[str] = set()

    for t in tasks:
        tid = t["id"]
        if tid in seen_ids:
            issues.append(f"{tid}: duplicate task id")
        seen_ids.add(tid)
        p = t["prompt"]
        if t["split"] == "eval":
            eval_repos.add(t["repo"])
        else:
            train_repos.add(t["repo"])

        if BOILERPLATE_RE.search(p):
            issues.append(f"{tid}: boilerplate/meta-adjective/coaching hit")
        if PR_ISSUE_URL_RE.search(p):
            issues.append(f"{tid}: PR/issue/URL leak")
        if PY_PATH_RE.search(p):
            issues.append(f"{tid}: .py file path leak")
        if PAST_TENSE_FIX_RE.search(p):
            issues.append(f"{tid}: past-tense fix spoiler")

        if t["base_commit"][:7].lower() in p.lower():
            issues.append(f"{tid}: leaks base_commit")
        for b in t["bugs"]:
            sha = b["commit_sha"]
            if sha in seen_shas:
                issues.append(f"{tid}: duplicate commit {sha[:10]}")
            seen_shas.add(sha)
            if sha[:7].lower() in p.lower():
                issues.append(f"{tid}: leaks commit_sha {sha[:7]}")
            for sf in b["changed_src_files"]:
                if sf in p:
                    issues.append(f"{tid}: leaks src file {sf}")
            if not b["f2p_tests"]:
                issues.append(f"{tid}: bug {sha[:10]} has 0 f2p_tests")

        for m in HEX_SHA_RE.finditer(p):
            tok = m.group(0)
            if re.search(r"[0-9]", tok) and re.search(r"[a-fA-F]", tok):
                issues.append(f"{tid}: possible hex SHA token {tok}")

        if t["num_bugs"] != len(t["bugs"]):
            issues.append(f"{tid}: num_bugs mismatch")
        if t["total_gold_loc"] != sum(b["gold_loc"] for b in t["bugs"]):
            issues.append(f"{tid}: total_gold_loc mismatch")
        if t["total_f2p_tests"] != sum(len(b["f2p_tests"]) for b in t["bugs"]):
            issues.append(f"{tid}: total_f2p_tests mismatch")

    repo_overlap = sorted(train_repos & eval_repos)
    if repo_overlap:
        issues.append(f"repo overlap between train and eval: {repo_overlap}")
    if eval_repos != EVAL_REPOS:
        issues.append(f"eval repos {eval_repos} != expected {EVAL_REPOS}")

    return {
        "total_issues": len(issues),
        "issues": issues,
        "boilerplate_hits": sum(1 for x in issues if "boilerplate" in x),
        "path_leak_hits": sum(1 for x in issues if "path leak" in x or "src file" in x),
        "sha_leak_hits": sum(1 for x in issues if "SHA" in x or "commit_sha" in x or "base_commit" in x),
        "pr_url_leak_hits": sum(1 for x in issues if "PR/issue" in x),
        "fix_spoiler_hits": sum(1 for x in issues if "spoiler" in x),
        "train_eval_repo_overlap": len(repo_overlap),
        "unique_bugs": len(seen_shas),
    }


def run_bundle(workers: int) -> None:
    if not POOL_JSONL.exists():
        raise FileNotFoundError(f"Missing {POOL_JSONL}; run --mine first.")
    pool_by_prefix: dict[str, dict[str, Any]] = {}
    for line in POOL_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            pool_by_prefix[r["commit_sha"][:10]] = r

    # Load existing v2 tasks early so we skip re-verifying already-appended tasks
    existing_tasks: list[dict[str, Any]] = []
    if V2_JSONL.exists():
        for line in V2_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_tasks.append(json.loads(line))
    existing_ids = {t["id"] for t in existing_tasks}
    existing_shas = {b["commit_sha"] for t in existing_tasks for b in t["bugs"]}

    spec_by_local = {s.local_name: s for s in REPO_SPECS}
    TMP_VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    cname = f"sciswe_img_bundle_{os.getpid()}"
    start_container(cname)
    new_tasks: list[dict[str, Any]] = []
    failed_items: list[str] = []

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = []
            for idx, (local_name, task_kind, prefixes) in enumerate(TASK_PLAN):
                spec = spec_by_local[local_name]
                bug_recs = [pool_by_prefix[p] for p in prefixes]
                if any(b["commit_sha"] in existing_shas for b in bug_recs):
                    continue
                futs.append(ex.submit(verify_bundle_task, spec, task_kind, bug_recs, cname, idx))
            for fut in concurrent.futures.as_completed(futs):
                status, rec = fut.result()
                if status == "verified" and rec is not None:
                    new_tasks.append(rec)
                    print(
                        f"  LIVE-VERIFIED {rec['id']} ({rec['task_kind']}, {rec['num_bugs']} bugs, "
                        f"loc={rec['total_gold_loc']}, f2p={rec['total_f2p_tests']}, t={rec['verify_runtime_s']}s)",
                        flush=True,
                    )
                else:
                    failed_items.append(status)
                    print(f"  FAILED: {status}", flush=True)
    finally:
        stop_container(cname)
        shutil.rmtree(TMP_VERIFY_DIR, ignore_errors=True)

    print(
        f"\nVerified {len(new_tasks)}/{len(TASK_PLAN)} planned imaging tasks; {len(failed_items)} failed.", flush=True
    )
    if failed_items:
        print("Failed items:")
        for f in failed_items:
            print("  -", f)

    # Deduplicate and append newly verified tasks (do NOT touch eval split or existing tasks)
    new_tasks.sort(key=lambda t: (t["repo"], t["task_kind"], t["id"]))
    added_tasks: list[dict[str, Any]] = []
    for t in new_tasks:
        if t["id"] in existing_ids:
            continue
        if any(b["commit_sha"] in existing_shas for b in t["bugs"]):
            continue
        existing_ids.add(t["id"])
        for b in t["bugs"]:
            existing_shas.add(b["commit_sha"])
        added_tasks.append(t)

    combined_tasks = existing_tasks + added_tasks
    audit = audit_dataset(combined_tasks)
    if audit["total_issues"] > 0:
        print("AUDIT FAILED:")
        for iss in audit["issues"]:
            print("  -", iss)
        raise SystemExit(1)

    with V2_JSONL.open("w", encoding="utf-8") as f:
        for rec in combined_tasks:
            f.write(json.dumps(rec) + "\n")

    # Update summary_v2.json preserving existing science_only_filter_stats if present
    prev_summary = json.loads(V2_SUMMARY.read_text(encoding="utf-8")) if V2_SUMMARY.exists() else {}
    locs = [t["total_gold_loc"] for t in combined_tasks]
    bundle_locs = [t["total_gold_loc"] for t in combined_tasks if t["task_kind"] == "multi_bug_bundle"]
    bigpr_locs = [t["total_gold_loc"] for t in combined_tasks if t["task_kind"] == "big_pr"]
    runtimes = [t["verify_runtime_s"] for t in combined_tasks]
    f2ps = [t["total_f2p_tests"] for t in combined_tasks]

    by_repo = collections.Counter(t["repo"] for t in combined_tasks)
    by_repo_kind = {
        repo: {
            "total": sum(1 for t in combined_tasks if t["repo"] == repo),
            "multi_bug_bundle": sum(
                1 for t in combined_tasks if t["repo"] == repo and t["task_kind"] == "multi_bug_bundle"
            ),
            "big_pr": sum(1 for t in combined_tasks if t["repo"] == repo and t["task_kind"] == "big_pr"),
            "total_bugs": sum(t["num_bugs"] for t in combined_tasks if t["repo"] == repo),
            "split": next(t["split"] for t in combined_tasks if t["repo"] == repo),
        }
        for repo in sorted(by_repo)
    }

    summary = {
        "total_tasks": len(combined_tasks),
        "total_unique_bugs": audit["unique_bugs"],
        "docker_image": DOCKER_IMAGE,
        "network_mode": "none",
        "live_verified_pct": 100.0,
        "counts_by_split": dict(collections.Counter(t["split"] for t in combined_tasks)),
        "counts_by_task_kind": dict(collections.Counter(t["task_kind"] for t in combined_tasks)),
        "counts_by_num_bugs": {
            str(k): v for k, v in sorted(collections.Counter(t["num_bugs"] for t in combined_tasks).items())
        },
        "counts_by_repo": by_repo_kind,
        "loc_stats_all": {
            "min": min(locs),
            "median": round(statistics.median(locs), 1),
            "mean": round(statistics.mean(locs), 1),
            "max": max(locs),
            "total": sum(locs),
        },
        "loc_stats_multi_bug_bundle": {
            "min": min(bundle_locs),
            "median": round(statistics.median(bundle_locs), 1),
            "mean": round(statistics.mean(bundle_locs), 1),
            "max": max(bundle_locs),
        },
        "loc_stats_big_pr": {
            "min": min(bigpr_locs),
            "median": round(statistics.median(bigpr_locs), 1),
            "mean": round(statistics.mean(bigpr_locs), 1),
            "max": max(bigpr_locs),
        },
        "f2p_stats": {
            "min": min(f2ps),
            "median": round(statistics.median(f2ps), 1),
            "mean": round(statistics.mean(f2ps), 1),
            "max": max(f2ps),
            "total": sum(f2ps),
        },
        "verify_runtime_s_stats": {
            "min": min(runtimes),
            "median": round(statistics.median(runtimes), 1),
            "mean": round(statistics.mean(runtimes), 1),
            "max": max(runtimes),
        },
        "science_only_filter_stats": prev_summary.get("science_only_filter_stats", {}),
        "imaging_pass_stats": {
            "total_imaging_tasks": sum(
                1 for t in combined_tasks if t["repo"] in {"kornia/kornia", "huggingface/pytorch-image-models"}
            ),
            "total_imaging_bugs": sum(
                t["num_bugs"]
                for t in combined_tasks
                if t["repo"] in {"kornia/kornia", "huggingface/pytorch-image-models"}
            ),
            "by_repo": dict(
                collections.Counter(
                    t["repo"]
                    for t in combined_tasks
                    if t["repo"] in {"kornia/kornia", "huggingface/pytorch-image-models"}
                )
            ),
            "failed_planned_tasks": failed_items,
        },
        "prompt_and_split_audit": audit,
    }
    V2_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nAppended {len(added_tasks)} new imaging train tasks -> {V2_JSONL} (total={len(combined_tasks)})",
        flush=True,
    )
    print(f"Updated summary -> {V2_SUMMARY}", flush=True)
    print("Audit:", json.dumps(audit, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine", action="store_true")
    ap.add_argument("--bundle", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repos", type=str, default="", help="Comma-separated local_name filter")
    args = ap.parse_args()
    if args.mine:
        only = {x.strip() for x in args.repos.split(",") if x.strip()} or None
        run_mine(args.workers, only)
    elif args.bundle:
        run_bundle(args.workers)
    else:
        print("Pass --mine (Phase 1) or --bundle (Phase 2).")


if __name__ == "__main__":
    main()
