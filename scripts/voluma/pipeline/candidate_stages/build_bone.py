"""Trial-build candidate15 for the bone lane as a sibling of candidate14.

Reuses candidate14's reviewed prompts, updates all bone protocol docs,
re-breaks bone fix and report starters (no output-export tail, no bug-free
archive_v6/report previews), and drops whole_bone_ranzoni/fix.
"""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from scripts.environments.morphometry.candidate_release import _reference
from scripts.environments.morphometry.layout import WorkspaceLayout, render_program
from scripts.environments.morphometry.protocol import PROTOCOLS
from scripts.environments.morphometry.tasks import load_tasks
from scripts.environments.workspace_layout import render_protocol

BONE_PROTOS = {
    "archive_v6",
    "calibration_v6",
    "histogram_v6",
    "cohort_oim",
    "cohort_ovx",
    "whole_bone_hasi",
    "whole_bone_ranzoni",
    "whole_bone_stephens",
}

REPORT_BUG_CYCLE = (
    ("archive_cubic_voxel",),
    ("archive_unmasked_bv",),
    ("archive_cubic_voxel", "archive_fraction_bvtv"),
)

FIX_BUG_POOLS = {
    ("archive_v6", "heldout_region"): (
        "archive_cubic_voxel",
        "archive_centroid_unscaled",
        "archive_tv_whole_scan",
    ),
    ("calibration_v6", "surface_export"): (
        "wrong_calibration_axis",
        "use_one_face_scale",
        "cubic_voxel_volume",
    ),
    ("calibration_v6", "sampling_audit"): (
        "cubic_voxel_volume",
        "tv_whole_scan",
        "bone_outside_region",
    ),
    ("histogram_v6", "otsu_previews"): (
        "assume_unit_voxel_volume",
        "bone_outside_region",
        "tbsp_voxels",
    ),
}


def pick_new_bugs(row, group_index):
    proto, fam, sf = row["protocol"], row["family"], row["split_family"]
    if proto == "cohort_oim" and fam == "fix":
        return ["cohort_fraction_not_percent" if b == "cohort_refit_threshold" else b for b in row["bug_ids"]]
    if proto == "archive_v6" and fam == "report":
        return list(REPORT_BUG_CYCLE[group_index % len(REPORT_BUG_CYCLE)])
    pool = FIX_BUG_POOLS[(proto, sf)]
    k = min(len(pool), max(1, len(row["bug_ids"])))
    if k == 1:
        return [pool[group_index % len(pool)]]
    i = group_index % len(pool)
    j = (i + 1 + (group_index // len(pool)) % (len(pool) - 1)) % len(pool)
    return sorted([pool[i], pool[j]])


def main():
    source, target = map(Path, sys.argv[1:])
    if target.exists():
        shutil.rmtree(target)
    stage = target.with_name(target.name + ".staging")
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(source, stage)
    counts = Counter()
    group_idx = Counter()

    for split in ("train", "eval"):
        src_path = source / f"{split}.jsonl"
        out_lines = []
        for line in src_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            proto = row["protocol"]
            fam = row["family"]
            if proto not in BONE_PROTOS:
                out_lines.append(line)
                counts["other_lane_untouched"] += 1
                continue
            if proto == "whole_bone_ranzoni" and fam == "fix":
                counts["dropped:whole_bone_ranzoni/fix"] += 1
                continue

            layout = WorkspaceLayout(**row["layout"]) if row.get("layout") else None
            protocol_path = layout.protocol_path if layout else "PROTOCOL.txt"
            proto_text = PROTOCOLS[proto].text
            if layout:
                proto_text = render_protocol(proto_text, layout.inputs, layout.protocol_style)
            row["workspace_files"][protocol_path] = proto_text

            if fam in {"fix", "report"} and layout and layout.starter_path:
                key = (proto, fam, row["split_family"])
                idx = group_idx[key]
                group_idx[key] += 1
                new_bugs = pick_new_bugs(row, idx)
                row["bug_ids"] = new_bugs
                domain = "cohort" if "members" in row["visible_case"] else row["visible_case"].get("domain", "bone")
                is_report = fam == "report"
                paths = {**layout.inputs, "PROTOCOL.txt": layout.protocol_path}
                if is_report:
                    paths["measurement.json"] = layout.starter_output("json")
                program = _reference(
                    domain,
                    proto,
                    tuple(row["metrics"]),
                    bugs=tuple(new_bugs),
                    preview=is_report,
                    starter=not is_report,
                )
                row["workspace_files"][layout.starter_path] = render_program(program, paths).replace(
                    "PROTOCOL.txt", layout.protocol_path
                )
                counts[f"rebuilt_starter:{proto}/{fam}"] += 1
            else:
                counts[f"updated_doc:{proto}/{fam}"] += 1

            out_lines.append(json.dumps(row, ensure_ascii=False))

        dst_path = stage / f"{split}.jsonl"
        dst_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        # Verify every row in the bone lane loads cleanly under load_tasks.
        loaded = list(load_tasks(dst_path))
        bone_loaded = [t for t in loaded if t.protocol in BONE_PROTOS]
        counts[f"loaded_bone:{split}"] = len(bone_loaded)

    stage.rename(target)
    print(json.dumps(dict(sorted(counts.items())), indent=2))


if __name__ == "__main__":
    main()
