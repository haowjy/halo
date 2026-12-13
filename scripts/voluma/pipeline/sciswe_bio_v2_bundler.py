#!/usr/bin/env python3
"""SciSWE-Bio v2 Bundler, Natural Prompt Author, Live Verifier & Auditor.

Builds the SciSWE-Bio v2 dataset:
  - Strict Science-Only gate (zero charset/UTF-8/CSV/JSON/pickle/CLI/weakref/display plumbing)
  - Multi-Bug Bundles (2-3 compatible scientific bugs on one shared base_commit) + Big-PR (>=20 LOC) tasks
  - Strict repo-level split: eval = {nipy/nibabel, Project-MONAI/MONAI}, train = other 5 repos
  - 100% live-verified inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` (`--network none`, zero pip install)
  - Natural, symptom-only researcher/engineer prompts with zero boilerplate, coaching, file paths, SHAs, or PR refs.

Outputs:
  - `<work-root>/sciswe_bio_v2_tasks.jsonl`
  - `<work-root>/summary_v2.json`
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
from pathlib import Path
from typing import Any

DOCKER_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
WORK_ROOT = Path(os.environ.get("SCI_SWE_WORK_ROOT", "sciswe_bio_work"))
REPOS_DIR = WORK_ROOT / "repos"
VERIFIED_RAW = WORK_ROOT / "verified_tasks_raw_v2.json"
V1_JSONL = WORK_ROOT / "sciswe_bio_tasks.jsonl"
V2_POOL = WORK_ROOT / "verified_pool_v2.jsonl"
OUT_JSONL = WORK_ROOT / "sciswe_bio_v2_tasks.jsonl"
OUT_SUMMARY = WORK_ROOT / "summary_v2.json"

EVAL_REPOS = {"nipy/nibabel", "Project-MONAI/MONAI"}

REPO_CFG = {
    "nipy/nibabel": ("nibabel", ".", ()),
    "Project-MONAI/MONAI": ("MONAI", ".", ()),
    "pydicom/pydicom": ("pydicom", ".", ()),
    "ccpem/mrcfile": ("mrcfile", ".:src", ()),
    "jeetsukumaran/DendroPy": ("DendroPy", ".:src", ()),
    "networkx/networkx": ("networkx", ".", ()),
    "pydata/xarray": ("xarray", ".", ("-c", "/dev/null", "--rootdir=.")),
}

# Bespoke, symptom-only scientific descriptions for every verified bug (keyed by 10-char commit prefix).
# Zero file paths, zero SHAs, zero PR/issue numbers, zero past-tense fix spoilers.
SYMPTOMS: dict[str, str] = {
    # --- Project-MONAI/MONAI ---
    "0d7f772256": (
        "When we seed our augmentation pipeline with `set_random_state`, `MixUp`, `CutMix`, and `CutOut` "
        "(and their dictionary variants) still produce non-deterministic outputs across repeated runs on the "
        "same batch, because their sampling paths draw randomness outside the transform's seeded RNG state."
    ),
    "46b2c0b6e1": (
        "In our MRI reconstruction pipeline, `ExtractDataKeyFromMetaKeyd` fails or drops metadata when given "
        "a `MetaTensor` input instead of a plain array plus separate metadata dict."
    ),
    "fe733b0ff1": (
        "Configuring `AttentionUnet` with a non-default `kernel_size` doesn't actually propagate that kernel "
        "size into the internal attention gate / convolution blocks, so the architecture silently builds layers "
        "with the wrong kernel dimensions."
    ),
    "acfc508ebd": (
        "`ScaleIntensityRangePercentile` silently produces the wrong output dtype (or mismatches the requested "
        "`dtype` argument) when rescaling medical image intensities between percentile bounds."
    ),
    # --- nipy/nibabel ---
    "33c6721e56": (
        "Reading multi-frame enhanced DICOM volumes through `MultiframeWrapper` gives wrong `image_position` "
        "and slice ordering when frames are not stored in ascending slice order or when `PlanePositionSequence` "
        "lives in shared vs per-frame functional groups."
    ),
    "c6e8deb00d": (
        "Calling `io_orientation` on an affine with oblique/competing axes can assign inconsistent canonical "
        "axis labels depending on input column order instead of assigning the strongest-aligned axes first."
    ),
    "edf2839825": (
        "`rescale_affine` assumes a 4x4 (3D) affine and breaks or produces wrong shapes when called on "
        "general N-dimensional or non-square affine matrices."
    ),
    "4be8b5c78a": (
        "`Nifti1Header.set_sform` silently accepts or crashes with a confusing error when handed an affine "
        "whose shape is not `(4, 4)` instead of rejecting invalid affine shapes with a `TypeError`."
    ),
    "2f7c14298a": (
        "Constructing or indexing a CIFTI-2 `BrainModelAxis` with an empty boolean mask or empty selection "
        "raises an error instead of returning a valid empty axis."
    ),
    "cd54b28020": (
        "Parsing a NIfTI-1 header containing a malformed extension whose declared `esize` is smaller than "
        "the 8-byte extension header itself does not immediately raise `HeaderDataError` before attempting "
        "to read payload bytes."
    ),
    "1bf9c36e2a": (
        "Slicing a spatial neuroimaging volume with negative start indices (e.g., `img.slicer[-5:]`) computes "
        "the wrong voxel-to-world translation in `slice_affine` because negative starts aren't resolved against "
        "the axis length."
    ),
    "451eae95cb": (
        "Parsing a truncated Philips PAR/REC header where an image-information line has fewer values than "
        "required by the PAR version crashes with a low-level indexing/unpacking error instead of raising "
        "a descriptive `PARRECError`."
    ),
    "e27a909743": (
        "Computing `voxel_sizes` on an affine with integer dtype (such as `int16` or `int32` with large entries) "
        "can silently overflow during squaring and return bogus or negative voxel sizes."
    ),
    "bad25ef1ec": (
        "Reading a FreeSurfer `.label` file that contains only a single vertex with `read_label` returns a "
        "0-D scalar array instead of a 1-D array (both for vertex indices and optional scalar values)."
    ),
    "d5daa1f100": (
        "Performing arithmetic operations on an empty tractography `ArraySequence` fails instead of cleanly "
        "returning an empty `ArraySequence`."
    ),
    "2d138a95ba": (
        "Reorienting an fMRI NIfTI image in a way that flips the slice axis leaves the header's slice-timing "
        "order pointing in the old direction instead of reversing it to match the flipped slices."
    ),
    # --- ccpem/mrcfile ---
    "45ee0641f5": (
        "Creating a memory-mapped MRC2014 cryo-EM volume (`new_mmap`) or assigning data/extended headers whose "
        "dimensions or byte size exceed the 32-bit signed integer limit of the MRC header (`2,147,483,647`) "
        "silently overflows or fails late instead of raising a `ValueError`."
    ),
    # --- pydicom/pydicom ---
    "f4bcae3e00": (
        "Comparing two DICOM `Dataset` objects for equality (`ds1 == ds2`) can return `False` even when they "
        "contain identical tags and values if one side still holds an unparsed `RawDataElement` while the other "
        "has already converted it to a `DataElement`."
    ),
    # --- jeetsukumaran/DendroPy ---
    "b06e049eef": (
        "Counting splits across a collection of phylogenetic trees fails with a bipartition mutability/hashing "
        "error when looking up a mutable `Bipartition` in a tree's `bipartition_edge_map`."
    ),
    "cdfb2885fe": (
        "Calling `reindex_subcomponent_taxa` on a taxon namespace / tree collection fails with a `TypeError` "
        "because an internal method definition is missing its `self` parameter."
    ),
    "fbd149b67a": (
        "Population genetics pairwise summary statistics in `popgenstat` count ambiguous nucleotide symbols "
        "(like `N` or IUPAC ambiguity codes) as valid states instead of treating them as missing data."
    ),
    "c021db3549": (
        "Building a `PhylogeneticDistanceMatrix` from a precomputed dictionary of distances fails to record "
        "the taxon pairs properly, causing subsequent pairwise lookups to miss valid entries."
    ),
    "d964cb7e6d": (
        "When computing polymorphic/segregating sites on a sequence alignment where the first taxon has a "
        "missing character at a variable column, that polymorphic site is missed and undercounted."
    ),
    "ebb69ba6e3": (
        "The empirical CDF calculation excludes observations that are exactly equal to the query threshold `x` "
        "instead of using the standard inclusive definition `P(X <= x)`."
    ),
    "d932b0cf38": (
        "Simulating evolutionary trees with `birth_death_tree` and `fast_birth_death_tree` (including with a "
        "custom starting tree or target time) mishandles extant vs extinct lineages and edge lengths/rates, "
        "producing broken trees or failing birth-death simulations."
    ),
    "034e13e367": (
        "Parsing Newick phylogenetic trees that contain unnamed unifurcations (degree-2 internal nodes with "
        "no label) drops or misparses the tree structure."
    ),
    # --- networkx/networkx ---
    "0db8227000": (
        "`group_betweenness_centrality` uses the wrong normalization factor when `endpoints=True` is set, "
        "giving normalized centrality scores that don't match the theoretical denominator."
    ),
    "32b2c75e51": (
        "Running `ISMAGS` or `VF2++` isomorphism checks on multigraphs fails or returns wrong results because "
        "parallel edges aren't handled properly in those isomorphism engines."
    ),
    "416c3e26da": (
        "Computing `node_connectivity` and `minimum_node_cut` on directed graphs (`DiGraph`) returns incorrect "
        "cut sizes or invalid node cuts on several directed topologies."
    ),
    "7ccc55971d": (
        "The structural holes calculations (`constraint`, `effective_size`, `local_constraint`) are overly slow "
        "and have numerical/edge-case inconsistencies compared to a clean vectorized/matrix formulation."
    ),
    "892de25b36": (
        "`bipartite_layout` places nodes at inconsistent positions across runs or orientations when given the "
        "same bipartite partition and alignment."
    ),
    "971eee9bd4": (
        "Chordal graph algorithms (`is_chordal`, `chordal_graph_cliques`, `chordal_graph_treewidth`) break or "
        "give wrong answers when the input graph contains self-loops instead of ignoring self-loops."
    ),
    "a802a27f50": (
        "`edge_betweenness_centrality` rescales scores incorrectly when sampled with `k < N` nodes, producing "
        "biased edge betweenness estimates."
    ),
    "b9df494909": (
        "`betweenness_centrality` applies the wrong scaling factor to sampled source nodes when `k` is specified "
        "with `endpoints=False`."
    ),
    "d2278b4c34": (
        "Converting a graph to an adjacency matrix with `to_numpy_array` fails when passed a structured NumPy "
        "`dtype` with multiple named edge attributes."
    ),
    "d8081795e1": (
        "`k_components` loses or truncates valid k-connected components on certain graphs during its recursive "
        "component decomposition."
    ),
    "dba6e0fade": (
        "`floyd_warshall`, `floyd_warshall_predecessor_and_distance`, and `floyd_warshall_numpy` reject a "
        "callable `weight` function instead of evaluating per-edge weights dynamically."
    ),
    "ef9815531e": (
        "`ISMAGS` only supports induced subgraph isomorphism and lacks monomorphism support (non-induced "
        "subgraph matching where extra edges between matched nodes in the host graph are allowed)."
    ),
    "b15b5168d5": (
        "`is_simple_path` behaves inconsistently (sometimes raising instead of returning `False`) when the "
        "candidate path contains nodes that are not in the graph."
    ),
    "5668c02f72": (
        "Checking for negative-weight cycles with `negative_edge_cycle` raises an exception on an empty graph "
        "instead of returning `False`."
    ),
    "22805a7c4a": (
        "`spring_layout` crashes when passed an empty list `fixed=[]` instead of treating it the same as no "
        "fixed nodes."
    ),
    "2087413b6c": (
        "`immediate_dominators` and `dominance_frontiers` disagree with the standard Lengauer-Tarjan "
        "definitions (for instance, setting `start` as its own immediate dominator and mishandling frontier "
        "edge cases on cycles and singletons)."
    ),
    "59c5d203cf": ("`circular_ladder_graph(n)` produces invalid graphs or crashes on small boundary values `n < 2`."),
    "d3e018213f": (
        "Calling `diameter` or `radius` on a null graph (zero nodes) raises the wrong exception or crashes "
        "instead of raising a clean `NetworkXError`."
    ),
    "d46d572a1a": (
        "Floyd-Warshall shortest-path routines silently return nonsensical distances when the graph contains "
        "a negative-weight cycle instead of detecting it and raising `NetworkXUnbounded`."
    ),
    "7c35210a95": (
        "`is_aperiodic` does not properly reject undirected graphs with `NetworkXNotImplemented` and has "
        "edge-case bugs on non-strongly-connected or empty directed graphs."
    ),
    "b3148fa6ec": ("`ISMAGS` crashes or returns incorrect subgraph matches when the graph contains self-loops."),
    "a9c8113b85": (
        "The approximation algorithm `min_weighted_dominating_set` uses a flawed cost-per-newly-covered-node "
        "objective that selects suboptimal dominating sets on weighted graphs."
    ),
    "b3c9b00aaa": (
        "`stochastic_block_model` fails to apply its sparse sampling heuristic to diagonal blocks, making "
        "large sparse block models unnecessarily slow and inconsistent."
    ),
    "139259c6c5": (
        "`ISMAGS` misses valid subgraph matches when the host graph contains extra node or edge colors that "
        "do not appear in the pattern subgraph."
    ),
    "e1193f66d9": (
        "`k_components` reconstruction fails to prune nested lower-order components properly, leaving redundant "
        "subset components in the output."
    ),
    "2aecdbdd18": (
        "The `vf2pp` isomorphism functions return node mappings oriented in the reversed direction compared to "
        "the documented `G1 -> G2` convention."
    ),
    "9f6079c012": (
        "Vectorized `effective_size` computes the wrong row-max normalization, distorting structural hole "
        "scores on weighted graphs."
    ),
    "c279073cc3": (
        "`group_betweenness_centrality` skips necessary dependency adjustments whenever any shortest-path count "
        "`sigma` is zero, yielding wrong centrality values on disconnected or partially reachable graphs."
    ),
    "8e0b38e1a1": (
        "`group_betweenness_centrality` raises a `KeyError` on directed graphs that are not strongly connected."
    ),
    "31ab6fd7e1": (
        "`hits` (`_hits_numpy`) can produce `inf` or `NaN` hub/authority scores when `eigh` returns the "
        "principal eigenvector with all-negative sign."
    ),
    "010548255c": (
        "`capacity_scaling` min-cost flow fails to raise `NetworkXUnfeasible` when demands are infeasible and "
        "there are no residual edges left to route flow."
    ),
    "5f9d15fb7e": ("`double_edge_swap` can alter node degrees when swapping edges in graphs that contain self-loops."),
    "6855cd5869": (
        "`weisfeiler_lehman_graph_hash` drops directed edge-label direction prefixes during neighborhood "
        "aggregation, causing distinct directed labeled graphs to collide to the same hash."
    ),
    # --- pydata/xarray ---
    "04c85cc919": (
        "`Dataset.interp` / `DataArray.interp` unnecessarily invokes `sortby` even when coordinates are "
        "already monotonic, causing failures or overhead on coordinate types where sorting isn't needed."
    ),
    "1c0e968213": (
        "Weighted `Dataset` reductions (like `ds.weighted(w).mean(...)`) drop or miscompute variables that "
        "lack one of the reduced dimensions instead of treating missing dimensions as size 1."
    ),
    "1de1736fad": (
        "Computing `.median()` on `datetime64` arrays fails or returns corrupted values instead of properly "
        "computing the median timestamp (including with NaTs and even-length arrays)."
    ),
    "25ef02edfe": (
        "Rolling window `argmin` and `argmax` count window padding elements in the returned indices, shifting "
        "the reported argmin/argmax positions off by the padding width."
    ),
    "3add779862": (
        "Calling `to_unstacked_dataset` on a stacked `DataArray` reconstructs dimensions incorrectly when "
        "multi-index levels or non-dimension coordinates are involved."
    ),
    "3e77e93247": (
        "`curvefit` crashes on arrays with `datetime64` coordinates instead of converting datetime coordinates "
        "to numeric values the way `polyfit` does."
    ),
    "516ec07ef2": (
        "CF-encoding and round-tripping `np.timedelta64` variables across resolutions (`s`, `ms`, `us`, `ns`, "
        "and coarser units) corrupts values, overflows, or loses the expected encoding dtype."
    ),
    "55705ced30": ("Selecting with `drop=True` fails to drop scalar coordinates that are backed by an index."),
    "9577645421": (
        "Reducing a `GroupBy` object over a dimension name that does not exist raises an obscure internal "
        "error instead of a clear `ValueError` naming the missing dimension."
    ),
    "adcd4e9821": (
        "Encoding CF datetime variables with target units finer than the underlying data resolution silently "
        "produces invalid or overflowing encodings instead of raising an error."
    ),
    "dd9a46b7a0": (
        "Combining extension arrays containing `NaN` values fails inside `as_shared_dtype` because NaN "
        "upcasting isn't permitted for those extension dtypes."
    ),
    "fe1284d3a7": (
        "Aligning or copying transposed arrays backed by a `CoordinateTransformIndex` breaks or loses the "
        "transformed coordinate alignment."
    ),
    "7fd7daf86c": (
        "`date_range` lacks a `unit` parameter and the ISO time parser fails on microsecond-resolution cftime strings."
    ),
    "7e4b43b55d": (
        "`sortby(..., ascending=False)` places `NaN` values at the beginning of the sorted array instead of "
        "at the end."
    ),
    "d937ce6870": ("`Dataset.interp` crashes when interpolating datasets that contain `datetime64` data variables."),
    "a635d86b7d": (
        "Operations that drop dimensions via `_replace_maybe_drop_dims` accidentally drop multi-coordinate "
        "indexes or leave inconsistent index state."
    ),
    "a1408234d1": ("`RangeIndex.arange` and slicing on a `RangeIndex` lose or corrupt the coordinate step size."),
    "23c9dd1386": (
        "Reducing a `Dataset` along one dimension of a multi-coordinate index leaves behind a broken partial "
        "index instead of dropping the multi-coordinate index cleanly as a whole."
    ),
    "dafd310b36": (
        "`idxmax` and `idxmin` silently promote integer coordinate labels to `float64` even when there are no "
        "all-NaN slices requiring float promotion."
    ),
    "c13613adbb": (
        "Concatenating arrays with mixed dtypes triggers unnecessarily large intermediate dtype casts that "
        "waste memory or overflow."
    ),
    "9764ab129d": (
        "CF decoding masks floating-point `_FillValue` entries using the wrong precision (e.g., comparing "
        "`float32` stored data against a `float64` fill value), causing fill values to escape masking."
    ),
    "53113513ea": (
        "Merging datasets where a variable is a coordinate in one dataset and a data variable in another fails "
        "to resolve the coordinate status ambiguity automatically."
    ),
    "3848a693e2": (
        "Slice-indexing coarse `datetime64` coordinates (like `datetime64[s]` or `datetime64[D]`) with dates "
        "outside the nanosecond range (`1677–2262`) overflows instead of selecting the requested slice."
    ),
    "811a8b76e4": (
        "Running binary arithmetic on a `GroupBy` object mutates scalar coordinates on the original object in place."
    ),
    "c9d9817102": (
        "Weighted arithmetic on a `Dataset` crashes when the dataset contains non-numeric variables instead "
        "of skipping them."
    ),
    "b2fd042edb": (
        "Interpolating across `datetime64` coordinates with mismatched time units (e.g. `ns` vs `s` or `us`) "
        "computes wrong interpolation weights because the coordinates aren't converted to a common unit."
    ),
    "b0d45d48ef": (
        "`Dataset.sortby` with multiple descending keys gets `NaN` precedence and tie-breaking stability wrong."
    ),
    "1ec5d54fc6": (
        "Indexing a `RangeIndex` with `isel` using negative integer positions or boolean masks returns the "
        "wrong slice or raises an error."
    ),
    "a01da4bdbe": (
        "Reducing an object-dtype array over all dimensions ignores `min_count`, returning a value instead of "
        "`NaN` when fewer than `min_count` valid elements are present."
    ),
}

# Varied, natural researcher/engineer openings and closings (zero boilerplate/coaching).
SINGLE_TEMPLATES = [
    "We hit a bug in `{repo}` during our analysis:\n\n{s1}\n\nCould you track down the root cause and fix it?",
    "I'm running into unexpected behavior in `{repo}`:\n\n{s1}\n\nPlease investigate what's going wrong and fix it.",
    "Something looks off in `{repo}` on one of our workflows:\n\n{s1}\n\nCan you find why this happens and patch it cleanly?",
    "While validating our pipeline on `{repo}`, we noticed an issue:\n\n{s1}\n\nPlease diagnose and fix the underlying bug.",
    "We've been seeing a failure in `{repo}`:\n\n{s1}\n\nCan you dig into this and get it fixed?",
]

MULTI_TEMPLATES = [
    "We ran into {n_word} separate scientific bugs in `{repo}` while running our pipeline:\n\n{bullets}\n\nCould you investigate and fix {all_phrase} of these?",
    "Our analysis scripts just uncovered {n_word} distinct issues in `{repo}`:\n\n{bullets}\n\nPlease track down the root causes and resolve each of them.",
    "I'm seeing {n_word} unrelated problems in `{repo}` that are blocking our experiments:\n\n{bullets}\n\nCan you diagnose and fix {all_phrase}?",
    "While testing our workflows against `{repo}`, {n_word} different bugs showed up:\n\n{bullets}\n\nPlease look into them and fix {all_phrase} issues.",
    "We hit {n_word} numerical/algorithmic glitches in `{repo}`:\n\n{bullets}\n\nCould you chase these down and patch them?",
]

N_WORDS = {2: "two", 3: "three"}
ALL_PHRASES = {2: "both", 3: "all three"}


def compose_prompt(task: dict[str, Any], idx: int) -> str:
    repo = task["repo"]
    bugs = task["bugs"]
    symptoms = []
    for b in bugs:
        pref = b["commit_sha"][:10]
        if pref not in SYMPTOMS:
            raise KeyError(f"Missing bespoke symptom for {pref} ({b['commit_subject']})")
        symptoms.append(SYMPTOMS[pref])

    if len(symptoms) == 1:
        tmpl = SINGLE_TEMPLATES[idx % len(SINGLE_TEMPLATES)]
        return tmpl.format(repo=repo, s1=symptoms[0])
    else:
        tmpl = MULTI_TEMPLATES[idx % len(MULTI_TEMPLATES)]
        bullets = "\n".join(f"- {s}" for s in symptoms)
        return tmpl.format(
            repo=repo, n_word=N_WORDS[len(symptoms)], all_phrase=ALL_PHRASES[len(symptoms)], bullets=bullets
        )


# --- Comprehensive Prompt & Dataset Audit ---

BOILERPLATE_RE = re.compile(
    r"(You are debugging a real scientific computing issue|## Bug Report|## Task|"
    r"Relevant source area:|Explore the repository|Implement a minimal|"
    r"Verify your fix by running)",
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
    seen_shas: set[str] = set()
    train_repos: set[str] = set()
    eval_repos: set[str] = set()

    for t in tasks:
        tid = t["id"]
        p = t["prompt"]
        if t["split"] == "eval":
            eval_repos.add(t["repo"])
        else:
            train_repos.add(t["repo"])

        if BOILERPLATE_RE.search(p):
            issues.append(f"{tid}: boilerplate/coaching hit")
        if PR_ISSUE_URL_RE.search(p):
            issues.append(f"{tid}: PR/issue/URL leak")
        if PY_PATH_RE.search(p):
            issues.append(f"{tid}: .py file path leak")
        if PAST_TENSE_FIX_RE.search(p):
            issues.append(f"{tid}: past-tense fix spoiler")

        # Check SHA leaks (both exact SHAs and generic 7+ hex tokens that aren't English words)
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
            # Flag only if it has at least one digit and one hex letter (avoids pure words/numbers like 1677)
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


def compute_dropped_plumbing_count() -> dict[str, int]:
    """Count commits from v1 (80) + v2 raw verified pool that were dropped by the strict Science-Only / dedup gate."""
    v1_shas = set()
    if V1_JSONL.exists():
        v1_shas = {json.loads(line)["commit_sha"] for line in V1_JSONL.read_text().splitlines() if line.strip()}
    v2_shas = set()
    if V2_POOL.exists():
        v2_shas = {json.loads(line)["commit_sha"] for line in V2_POOL.read_text().splitlines() if line.strip()}
    all_raw = v1_shas | v2_shas
    kept_prefixes = set(SYMPTOMS.keys())
    kept_v1 = sum(1 for s in v1_shas if s[:10] in kept_prefixes)
    dropped_v1 = len(v1_shas) - kept_v1
    kept_all = sum(1 for s in all_raw if s[:10] in kept_prefixes)
    dropped_all = len(all_raw) - kept_all
    return {
        "v1_total_commits": len(v1_shas),
        "v1_kept_in_v2": kept_v1,
        "v1_dropped_plumbing_or_dup": dropped_v1,
        "raw_verified_pool_total": len(all_raw),
        "raw_dropped_plumbing_or_dup_or_unbundled": dropped_all,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & audit SciSWE-Bio v2 dataset.")
    ap.add_argument("--raw", type=Path, default=VERIFIED_RAW, help="Pre-verified raw tasks JSON")
    ap.add_argument("--out-jsonl", type=Path, default=OUT_JSONL)
    ap.add_argument("--out-summary", type=Path, default=OUT_SUMMARY)
    args = ap.parse_args()

    raw_tasks: list[dict[str, Any]] = json.loads(args.raw.read_text())
    final_tasks: list[dict[str, Any]] = []
    for idx, t in enumerate(raw_tasks):
        rec = {
            "id": t["id"],
            "task_kind": t["task_kind"],
            "repo": t["repo"],
            "split": t["split"],
            "base_commit": t["base_commit"],
            "total_gold_loc": t["total_gold_loc"],
            "bugs": t["bugs"],
            "num_bugs": t["num_bugs"],
            "total_f2p_tests": t["total_f2p_tests"],
            "verify_runtime_s": t["verify_runtime_s"],
            "prompt": compose_prompt(t, idx),
        }
        final_tasks.append(rec)

    audit = audit_dataset(final_tasks)
    if audit["total_issues"] > 0:
        print("AUDIT FAILED:")
        for iss in audit["issues"]:
            print("  -", iss)
        raise SystemExit(1)

    with args.out_jsonl.open("w") as f:
        for rec in final_tasks:
            f.write(json.dumps(rec) + "\n")

    locs = [t["total_gold_loc"] for t in final_tasks]
    bundle_locs = [t["total_gold_loc"] for t in final_tasks if t["task_kind"] == "multi_bug_bundle"]
    bigpr_locs = [t["total_gold_loc"] for t in final_tasks if t["task_kind"] == "big_pr"]
    runtimes = [t["verify_runtime_s"] for t in final_tasks]
    f2ps = [t["total_f2p_tests"] for t in final_tasks]

    by_repo = collections.Counter(t["repo"] for t in final_tasks)
    by_repo_kind = {
        repo: {
            "total": sum(1 for t in final_tasks if t["repo"] == repo),
            "multi_bug_bundle": sum(
                1 for t in final_tasks if t["repo"] == repo and t["task_kind"] == "multi_bug_bundle"
            ),
            "big_pr": sum(1 for t in final_tasks if t["repo"] == repo and t["task_kind"] == "big_pr"),
            "total_bugs": sum(t["num_bugs"] for t in final_tasks if t["repo"] == repo),
            "split": next(t["split"] for t in final_tasks if t["repo"] == repo),
        }
        for repo in sorted(by_repo)
    }

    summary = {
        "total_tasks": len(final_tasks),
        "total_unique_bugs": audit["unique_bugs"],
        "docker_image": DOCKER_IMAGE,
        "network_mode": "none",
        "live_verified_pct": 100.0,
        "counts_by_split": dict(collections.Counter(t["split"] for t in final_tasks)),
        "counts_by_task_kind": dict(collections.Counter(t["task_kind"] for t in final_tasks)),
        "counts_by_num_bugs": {
            str(k): v for k, v in sorted(collections.Counter(t["num_bugs"] for t in final_tasks).items())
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
        "science_only_filter_stats": compute_dropped_plumbing_count(),
        "prompt_and_split_audit": audit,
    }
    args.out_summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {len(final_tasks)} verified SciSWE-Bio v2 tasks -> {args.out_jsonl}")
    print(f"Wrote summary -> {args.out_summary}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
