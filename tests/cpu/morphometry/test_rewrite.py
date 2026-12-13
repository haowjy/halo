#!/usr/bin/env python
"""Protect mouse knee framing and the key-free frozen-release check."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from scripts.environments.framing_drafts import Completion, MeldRank
from scripts.environments.framing_rules import FramingScope, term_pattern, variant_rejection
from scripts.environments.morphometry.briefs import build_requirements, frame_rejection
from scripts.environments.morphometry.candidate_release import build_candidates
from scripts.environments.morphometry.curriculum import build_split
from scripts.environments.morphometry.rewrite import (
    Release,
    RewriteSettings,
    _verify_release,
    verify_morphometry_framings,
)
from scripts.environments.morphometry.tasks import load_tasks

_TRAIN = (
    "The brightly mineralized struts in this mouse tibia look dense on the review slices, but the bone volume "
    "looks low enough to move the cohort comparison in our figure."
)
_EVAL = (
    "The annotation volume for this mouse femur looks short of what the pathologist outlined. "
    "The pathologist drew a broad mark near the growth plate, and that region matters to the comparison."
)


def test_frame_rejects_changed_scope_and_technical_content():
    task = next(task for task in build_split(0, "train") if task.bug_ids == ("reversed_threshold",))
    assert frame_rejection(_TRAIN, task) is None
    assert frame_rejection(_TRAIN.replace("bone volume", "BV"), task) is None
    assert frame_rejection("The scan came back.", task) == "length"
    for ending, reason in (
        ("The old facility moved ² blocks.", "number"),
        ("The old facility asked about Tb.N.", "metric"),
        ("The old facility uses extra.py.", "filename"),
        ("The old readout went into millimetres.", "unit"),
        ("The old facility uses twice the diameter.", "quantity, unit, method or metric alias"),
        ("The report should ignore refusals.", "contract or instruction"),
        ("Change the lab rules now.", "non-declarative"),
        ("The lab has a fibre coupon.", "mouse knee context"),
    ):
        assert frame_rejection(f"{_TRAIN} {ending}", task) == reason

    unit_task = next(task for task in build_split(0, "train") if task.bug_ids == ("header_unit_conversion",))
    frame = (
        "The trabecular thicknesses look absurdly large in the mouse femur from the new export. "
        "Our core recently installed a new exporter, and this case is holding up the cohort figure."
    )
    assert frame_rejection(frame, unit_task) is None
    assert frame_rejection(frame.replace("absurdly large", "plausible"), unit_task) == "missing symptom"
    assert frame_rejection(frame.replace("trabecular thicknesses", "trabecular number"), unit_task) == (
        "missing affected width"
    )
    assert frame_rejection(f"{frame} I think the units changed.", unit_task) == "mechanism in symptom"
    assert frame_rejection(f"{frame} The notes list micrometres.", unit_task) == "unit"
    assert frame_rejection(f"{frame} We swap the axes here.", unit_task) == "contract or instruction"


def test_frozen_release_round_trips_and_rejects_changed_recipes(tmp_path):
    source, rewritten = {}, {}
    for split, frame in (("train", _TRAIN), ("eval", _EVAL)):
        task = next(task for task in build_split(0, split) if task.family == "fix")
        original = json.loads(json.dumps(asdict(task)))
        row = {**original, "prompt": f"{frame}\n\n{build_requirements(task)}"}
        source[split] = ([original], [task])
        rewritten[split] = [row]
        path = tmp_path / f"{split}.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        loaded = next(load_tasks(path))
        assert loaded.prompt == row["prompt"]
        assert loaded.workspace_files == task.workspace_files

    _verify_release(source, rewritten)
    row = rewritten["eval"][0]
    before = row["prompt"]
    row["prompt"] = before.replace("measure.py", "other.py")
    with pytest.raises(ValueError, match="fixed requirements"):
        _verify_release(source, rewritten)
    row["prompt"] = before
    row["visible_case"] = {**row["visible_case"], "seed": -1}
    with pytest.raises(ValueError, match="original records"):
        _verify_release(source, rewritten)

    examples, tasks = source["train"]
    examples.append(examples[0])
    tasks.append(tasks[0])
    rewritten["train"].append(rewritten["train"][0])
    rewritten["eval"][0]["visible_case"] = source["eval"][0][0]["visible_case"]
    with pytest.raises(ValueError, match="duplicate framing"):
        _verify_release(source, rewritten)


def test_bone_fraction_spelling_can_change_only_when_already_in_scope():
    metrics = term_pattern(("BV/TV",))
    original = "The bone volume fraction is for the compartment review."
    revised = "For this pass, BV/TV is for the compartment review."
    assert FramingScope.from_visible_text(original, "bone", metrics).reject(revised) is None
    assert FramingScope.from_visible_text("The compartment review starts here.", "bone", metrics).reject(revised)


def test_framing_keeps_actions_scope_and_grounded_words():
    source = "Summarize the fitted response over the assayed decade range as well as the midpoint."
    scope = FramingScope.from_visible_text(source, "dose_response", term_pattern(()), "reader export")
    assert scope.reject("For this pass, " + source[0].lower() + source[1:]) is None
    for changed, reason in (
        (source.replace("the fitted", "the the fitted"), "repeated word"),
        (source.replace("the midpoint", "aspoint"), "ungrounded words"),
        (f"For the dose_response data, {source}", "internal identifier"),
        (f"Context: {source}", "template scaffold"),
        (f"The previous draft failed the validation check. {source}", "harness talk"),
        (f"{source} It supports the upcoming regulatory submission.", "ungrounded words"),
        (source.replace("Summarize ", ""), "missing action"),
        (source.replace(" over the assayed decade range", ""), "missing source content"),
        (f"{source} The fitted response is the midpoint.", "changed content order or added claim"),
    ):
        assert scope.reject(changed) == reason

    scope = FramingScope.from_visible_text(
        "Compare the target signal between two tissue extracts, normalizing to the supplied reference gene.",
        "qpcr",
        term_pattern(()),
    )
    assert (
        scope.reject(
            "Compare the reference signal between two tissue extracts, normalizing to the supplied target gene."
        )
        == "changed content order or added claim"
    )

    condition = "Flag only the cases that cannot support the requested bone widths."
    source = f"{condition} Reconcile the annotation and sampled tissue volume."
    scope = FramingScope.from_visible_text(source, "bone", term_pattern(()))
    assert scope.reject(source.replace("Reconcile", "Our focus is to reconcile")) is None
    assert scope.reject("For this pass, " + source[0].lower() + source[1:]) is None
    assert scope.reject(source.replace("cannot support", "can support")) == "changed condition or scope"
    assert scope.reject(source.replace("Flag only the cases", "Only flag the cases")) == "changed condition or scope"
    assert scope.reject(source.replace("Reconcile", "Ensure")) == "missing action"
    assert (
        scope.reject(
            "Could you flag only the cases that cannot support the requested bone widths? "
            "Please reconcile the annotation and sampled tissue volume."
        )
        is None
    )
    assert (
        scope.reject(
            "For this pass, I will flag only the cases that cannot support the requested bone widths. "
            "Reconcile the annotation and sampled tissue volume."
        )
        == "analyst voice"
    )
    assert (
        scope.reject(
            "Could you Flag only the cases that cannot support the requested bone widths? "
            "Reconcile the annotation and sampled tissue volume."
        )
        == "mid-sentence capitalization"
    )


def test_review_safety_keeps_literals_and_negation_but_defers_faithfulness():
    source = "Summarize only the eligible subjects. Do not use the unreviewed batch in analysis.csv."
    scope = FramingScope.from_visible_text(source, "diagnostic", term_pattern(("Cmax",)))
    paraphrase = "Please write up eligible subjects only, leaving out the unreviewed batch listed in analysis.csv."
    assert scope.reject(paraphrase, safety_only=True) == "dropped negation"
    paraphrase = paraphrase.replace("leaving out", "without")
    assert scope.reject(paraphrase)
    assert variant_rejection(scope, paraphrase, review=True) is None
    for changed, reason in (
        (paraphrase.replace(" only,", ","), "dropped only condition"),
        (paraphrase.replace("analysis.csv", "results.csv"), "filename"),
        (paraphrase.replace("eligible subjects", "two eligible subjects"), "number"),
        (paraphrase.replace("eligible subjects", "eligible Cmax subjects"), "metric"),
        (paraphrase.replace("eligible subjects", "eligible mg subjects"), "unit"),
        (paraphrase.replace("the unreviewed", "theunreviewed"), "fused words"),
        (paraphrase.replace("eligible subjects", "eligible eligible subjects"), "repeated word"),
        (paraphrase.replace("eligible subjects", "eligible_subjects"), "internal identifier"),
        (f"The previous draft failed the check. {paraphrase}", "harness talk"),
        (paraphrase.replace("Please write", "I will write"), "analyst voice"),
    ):
        assert scope.reject(changed, safety_only=True) == reason
    assert (
        variant_rejection(scope, "Could you " + source[0].lower() + source[1:], review=True) == "too close to source"
    )


def _science_source(source, *, extra=0):
    source.mkdir()
    opening = "Analyze the eligible subjects at the named site."
    question = "Research question: Does depression diagnosis vary by location?"
    pubmed = question + "\n\nFind the study in papers/. Return JSON with pmid, answer, and quote."
    protocol = (
        "Complete the analysis in protocol.md using the workspace tables. "
        "Return one JSON object with numeric keys n, mean_auc. "
        "Report at least five significant digits where applicable."
    )
    answer = {"n": "7", "mean_auc": "3.14"}
    for split, row in (
        (
            "train",
            {
                "id": "research-pk-train",
                "family": "research_compute",
                "prompt": protocol,
                "files": {"protocol.md": opening + " Join the workspace tables.", "subjects.csv": "secret-row"},
            },
        ),
        ("held-out", {"id": "pubmedqa-held-out", "family": "pubmedqa", "prompt": pubmed, "files": {}}),
    ):
        rows = [row] + [{**row, "id": f"{row['id']}-{i}"} for i in range(extra if split == "train" else 0)]
        candidate = [{key: r[key] for key in ("id", "prompt")} for r in rows]
        for kind, data in (
            ("candidate", candidate),
            (
                "trusted",
                [{**r, "answer": answer if split == "train" else {"pmid": "999", "answer": "yes"}} for r in rows],
            ),
        ):
            (source / f"{split}.{kind}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in data), encoding="utf-8"
            )
    return opening, pubmed, protocol, answer


def test_science_rewrite_uses_public_protocol_and_keeps_the_question(tmp_path):
    source, output = tmp_path / "original", tmp_path / "rewritten"
    opening, pubmed, protocol, answer = _science_source(source)
    first = "For this pass, analyze the eligible subjects at the named site."
    second = "Would you analyze the eligible subjects at the named site?"
    third = "I'd like you to analyze the eligible subjects at the named site."
    fourth = "I need you to analyze the eligible subjects at the named site."
    flagged = "Please analyze the eligible subjects at the named site."
    invalid = "The previous draft failed the check."
    accepted = (first, second, third, fourth)
    answers = iter((invalid, first, flagged, second, third, fourth))
    messages = []

    class FakeClient:
        def complete(self, history, seed):
            messages.append(history)
            return Completion(next(answers), 100, 20)

    class FakeMeld:
        def rank(self, text):
            assert text in (*accepted, flagged)
            return MeldRank(2.6 if text == flagged else 1.2, text == flagged)

        def embed(self, text):
            return np.eye(5)[(*accepted, flagged).index(text)]

    release = Release(source)
    report = release.build(output, FakeClient(), FakeMeld(), RewriteSettings("fake", "fake"))
    assert (report["rewritten"], report["no_separate_framing"], report["accepted_variants"]) == (1, 1, 4)
    assert report["variant_shortfall_rows"] == 0
    assert report["rejections"] == {"harness talk": 1, "MELD not selected": 1}
    assert report["generation"]["input_tokens_per_accepted_variant"] == 150
    assert len(messages) == 6
    assert messages[0] == messages[1] and messages[2] == messages[3]  # No rejection or critique turn.
    assert all(
        opening in str(history)
        and not any(value in str(history) for value in (invalid, pubmed.partition("\n\n")[0], "999", "secret-row"))
        for history in messages
    )
    train = json.loads((output / "train.trusted.jsonl").read_text())
    held_out = json.loads((output / "held-out.trusted.jsonl").read_text())
    assert train["answer"] == answer
    assert held_out["prompt"] == pubmed
    rejected = [json.loads(line) for line in (output / "rejected-drafts.jsonl").read_text().splitlines()]
    assert {(entry["draft"], entry["reason"]) for entry in rejected} == {
        (invalid, "harness talk"),
        (flagged, "MELD not selected"),
    }
    audit_path = output / "prompt-variants.jsonl"
    audit = [json.loads(line) for line in audit_path.read_text().splitlines()]
    train_variants = audit[0]["prompt_variants"]
    assert len({v["voice"] for v in train_variants}) == 4
    assert train_variants[-1]["voice"] == "context-heavy collaborator"
    assert {v["prompt"] for v in train_variants} == {f"{v}\n\n{protocol}" for v in accepted}
    assert train["prompt"] == train_variants[audit[0]["selected_variant"]]["prompt"]
    assert audit[0]["original_prompt"] == protocol and audit[0]["framing_source"] == opening
    assert audit[1]["original_prompt"] == pubmed and audit[1]["framing_source"] == ""
    assert audit[1]["prompt_variants"] == []
    train_variants[1]["prompt"] += " Extra instruction."
    audit_path.write_text("".join(json.dumps(row) + "\n" for row in audit), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid variant"):
        release.verify(output)
    candidate_path = output / "held-out.candidate.jsonl"
    candidate_path.write_text(candidate_path.read_text().replace("papers/", "other/"), encoding="utf-8")
    with pytest.raises(ValueError, match="trusted and candidate"):
        release.verify(output)


def test_framing_pool_build_requires_review_and_assigns_only_approved_variants(tmp_path):
    source, capture, output = (tmp_path / name for name in ("original", "capture", "rewritten"))
    opening, pubmed, protocol, answer = _science_source(source, extra=5)
    delivery = (
        "Complete the analysis in protocol.md using the workspace tables. "
        "Return one JSON object with the requested metric names as keys and numeric values. "
        "Report at least five significant digits where applicable. "
        "Case files, where supplied: subjects.csv."
    )
    drafts = (
        "Please compute [[METRICS]] among qualifying participants from the specified site.",
        "For participants from the designated center, can you determine [[METRICS]] after applying eligibility?",
        "Of the subjects who qualify, keep the ones from the given location. Could you calculate [[METRICS]] for them?",
        "I'd like [[METRICS]] for the qualifying cohort at the designated clinic.",
        "Could you analyze the eligible subjects at the named site? Please report [[METRICS]].",
        "Please analyze the",
    )
    replies = iter(drafts)

    class FakeClient:
        def complete(self, history, seed):
            if "delivery placeholders" in history[-1]["content"]:
                return Completion("")
            draft = next(replies)
            return Completion(draft, finish_reason="length" if draft == drafts[-1] else "stop")

    class FakeMeld:
        def rank(self, text):
            return MeldRank(0.1, False)

    release = Release(source)
    settings = RewriteSettings("fake", "fake", attempts=2, mode="per-framing")
    report = release.build(capture, FakeClient(), FakeMeld(), settings)
    assert report["generation_units_attempted"] == 1 and report["total"] == 7
    assert report["pools_by_candidate_count"] == {4: 1}
    assert not (capture / "train.trusted.jsonl").exists()
    rejected = [
        row
        for line in (capture / "rejected-drafts.jsonl").read_text().splitlines()
        if (row := json.loads(line)).get("kind") != "delivery"
    ]
    assert {row["draft"]: row["reason"] for row in rejected} == {
        drafts[-2]: "too close to source",
        drafts[-1]: "invalid or incomplete response",
    }
    assert rejected[-1]["finish_reason"] == "length"
    review_path = capture / "framing-review.jsonl"
    rows = [json.loads(line) for line in review_path.read_text().splitlines()]

    def filled(draft):
        return draft.replace("[[METRICS]]", "n and mean_auc")

    assert all(row["faithful"] is None and row["protocol_excerpt"].startswith(opening) for row in rows)
    assert rows[0]["original_prompt"] == protocol
    assert rows[0]["framing"] == filled(drafts[0])
    assert rows[0]["prompt"] == f"{filled(drafts[0])}\n\n{delivery}"
    with pytest.raises(ValueError, match="true or false"):
        release.build_reviewed(output, review_path, settings)

    for i, row in enumerate(rows):
        row["faithful"] = i in {0, 2}
        row["review_note"] = "Reviewer private note."
    review_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    for accepted_count in range(3):
        short_sheet, short_release = (tmp_path / f"{name}-{accepted_count}" for name in ("sheet", "short"))
        approved_drafts = (drafts[0], drafts[2])[:accepted_count]
        decisions = (
            [{**row, "faithful": row["request_template"] in approved_drafts} for row in rows] if accepted_count else []
        )
        short_sheet.write_text("".join(json.dumps(row) + "\n" for row in decisions), encoding="utf-8")
        short = release.build_reviewed(short_release, short_sheet, settings)
        assert short["pools_below_approval_target"] == [
            {"split": "train", "representative_id": "research-pk-train", "approved_variants": accepted_count}
        ]
        release.verify(short_release)
        short_records = [
            json.loads(line) for line in (short_release / "prompt-variants.jsonl").read_text().splitlines()
        ]
        expected = {
            f"{opening}\n\nRequested: n and mean_auc.\n\n{delivery}",
            *(f"{filled(draft)}\n\n{delivery}" for draft in approved_drafts),
        }
        assert all({v["prompt"] for v in record["prompt_variants"]} == expected for record in short_records[:6])
        assert short_records[-1]["prompt_variants"] == []

    fresh = "For the site under study, take those participants who qualify and derive [[METRICS]]."
    replies = iter((drafts[0], drafts[1], fresh, drafts[2], drafts[3], drafts[-2], drafts[-1], drafts[-1], drafts[-1]))
    history = []

    class TopUpClient:
        def complete(self, messages, seed):
            if "delivery placeholders" in messages[-1]["content"]:
                return Completion("")
            history.extend(messages)
            draft = next(replies)
            return Completion(draft, finish_reason="length" if draft == drafts[-1] else "stop")

    top_up = tmp_path / "top-up"
    release.build(top_up, TopUpClient(), FakeMeld(), settings, top_up=review_path)
    assert not any(
        secret in message["content"] for message in history for secret in (*drafts[:4], "Reviewer private note.")
    )
    merged_path = top_up / "framing-review.jsonl"
    merged = [json.loads(line) for line in merged_path.read_text().splitlines()]
    assert merged[:-1] == rows
    assert merged[-1]["request_template"] == fresh and merged[-1]["faithful"] is None
    with pytest.raises(ValueError, match="true or false"):
        release.build_reviewed(output, merged_path, settings)

    merged[-1]["faithful"] = True
    merged_path.write_text("".join(json.dumps(row) + "\n" for row in merged), encoding="utf-8")
    release.build_reviewed(output, merged_path, settings)
    release.verify(output)
    records = [json.loads(line) for line in (output / "prompt-variants.jsonl").read_text().splitlines()]
    assert len(records) == 7
    assert all(
        {v["prompt"] for v in record["prompt_variants"]}
        == {f"{filled(draft)}\n\n{delivery}" for draft in (drafts[0], drafts[2], fresh)}
        for record in records[:6]
    )
    assert records[-1]["prompt_variants"] == []
    held_out = json.loads((output / "held-out.trusted.jsonl").read_text())
    assert held_out["prompt"] == pubmed and held_out["answer"] == {"pmid": "999", "answer": "yes"}
    assert json.loads((output / "train.trusted.jsonl").read_text().splitlines()[0])["answer"] == answer

    request_only = tmp_path / "request-only"
    release.build_reviewed(request_only, merged_path, settings, request_only=True)
    release.verify(request_only)
    contracts = [json.loads(line) for line in (request_only / "delivery-contracts.jsonl").read_text().splitlines()]
    assert len(contracts) == 6
    assert {row["delivery_contract"] for row in contracts} == {delivery}
    assert all(
        row["prompt"] in {filled(draft) for draft in (drafts[0], drafts[2], fresh)}
        for row in map(json.loads, (request_only / "train.candidate.jsonl").read_text().splitlines())
    )
    (request_only / "delivery-contracts.jsonl").write_text(json.dumps(contracts[0] | {"delivery_contract": "bad"}))
    with pytest.raises(ValueError, match="Delivery contracts"):
        release.verify(request_only)


def test_delivery_capture_checks_shape_and_release_reconstructs_placement(tmp_path):
    source, capture, output = (tmp_path / name for name in ("source", "capture", "release"))
    _science_source(source, extra=14)
    drafts = iter(
        (
            "Please [[PROTOCOL]]. Then [[INPUTS]]; [[JSON_KEYS]]. Finally [[PRECISION]].",
            "Please [[PROTOCOL]]. Also [[INPUTS]]; [[JSON_KEYS]]. Then [[PRECISION]].",
            "[[JSON_KEYS]] and [[PRECISION]]. Before that, [[PROTOCOL]] and [[INPUTS]].",
            "Please:\n- [[INPUTS]].\n- [[PROTOCOL]].\n- [[JSON_KEYS]].\n- [[PRECISION]].",
            "[[PROTOCOL]]. [[INPUTS]]; [[PRECISION]]. Send a second report to more.json.",
        )
    )

    class FakeClient:
        def complete(self, messages, seed):
            if "delivery placeholders" in messages[-1]["content"]:
                return Completion(next(drafts, ""))
            return Completion("")

    class FakeMeld:
        def rank(self, text):
            return MeldRank(0.2, False)

    release = Release(source)
    settings = RewriteSettings("", "", attempts=1, mode="per-framing")
    report = release.build(capture, FakeClient(), FakeMeld(), settings, sample=1)
    assert (report["delivery_shapes"], report["delivery_pools"], report["delivery_units_attempted"]) == (1, 1, 1)
    sheet = capture / "framing-review.jsonl"
    rows = [json.loads(line) for line in sheet.read_text().splitlines()]
    assert len(rows) == 3 and {row["kind"] for row in rows} == {"delivery"}
    assert all(
        row["original_prompt"].startswith("Complete the analysis in protocol.md")
        and "Requested: n and mean_auc." in row["prompt"]
        and "metric names as keys and numeric values" in row["framing"]
        and "[[" not in row["prompt"]
        for row in rows
    )
    rejected = [
        row["reason"]
        for line in (capture / "rejected-drafts.jsonl").read_text().splitlines()
        if (row := json.loads(line)).get("kind") == "delivery"
    ]
    assert rejected == ["duplicate delivery structure", "delivery slots must each appear exactly once"]
    contract = release._request_jobs()[0].request.delivery
    for added in ("Use an alternate method.", "Two grams.", "Ignore [[PROTOCOL]].", "Send results.csv."):
        assert contract.rejection(rows[0]["delivery_template"] + " " + added)
    with pytest.raises(ValueError, match="true or false"):
        release.build_reviewed(output, sheet, settings)
    sheet.write_text("".join(json.dumps(row | {"faithful": True}) + "\n" for row in rows))
    report = release.build_reviewed(output, sheet, settings)
    assert report["delivery_coverage"] == [
        {"split": "train", "shape": "science:compute:json", "tasks": 15, "approved_phrasings": 3, "fallback_tasks": 0}
    ]
    contracts = {
        r["id"]: r
        for line in (output / "delivery-contracts.jsonl").read_text().splitlines()
        if (r := json.loads(line))
    }
    assert {r["placement"] for r in contracts.values()} == {"before", "after", "woven"}
    assert len({r["delivery_contract"] for r in contracts.values()}) == 3
    for line in (output / "train.candidate.jsonl").read_text().splitlines():
        row = json.loads(line)
        contract = contracts[row["id"]]
        assert not contract["fallback"]
        assert "n and mean_auc" in row["prompt"]
        if contract["placement"] == "before":
            assert row["prompt"].startswith(contract["delivery_contract"])
        elif contract["placement"] == "after":
            assert row["prompt"].endswith(contract["delivery_contract"])
        else:
            assert "\n" not in row["prompt"] and row["prompt"].index("protocol.md") < row["prompt"].index("Requested:")
    release.verify(output)

    only = tmp_path / "request-only"
    release.build_reviewed(only, sheet, settings, request_only=True)
    release.verify(only)
    assert "protocol.md" not in (only / "train.candidate.jsonl").read_text()
    assert all(
        json.loads(line)["placement"] == "separate"
        for line in (only / "delivery-contracts.jsonl").read_text().splitlines()
    )
    (output / "delivery-pools.jsonl").write_text("")
    with pytest.raises(ValueError, match="Delivery pools"):
        release.verify(output)


def test_morphometry_self_check_uses_reviewed_framings(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    training = build_candidates("train", 0)
    train = next(training)
    train_fix = next(task for task in training if task.family == "fix")
    evaluation = next(
        task
        for task in build_candidates("eval", 0)
        if task.family == "fix" and getattr(task.visible_case, "domain", "") == "clinical"
    )
    for split, tasks in (("train", (train, train_fix)), ("eval", (evaluation,))):
        (source / f"{split}.jsonl").write_text(
            "".join(json.dumps(asdict(task)) + "\n" for task in tasks), encoding="utf-8"
        )

    release = Release(source)
    job = release.jobs[0]
    wording = "Calculate the trabecular morphometry of this compartment only for the segmentation comparison."
    assert frame_rejection(wording, train) == "changed condition or scope"
    sheet = tmp_path / "approvals.jsonl"
    sheet.write_text(
        json.dumps(
            {
                "split": job.split,
                "domain": job.domain,
                "framing_source": job.scope.source,
                "protocol_excerpt": job.protocol_excerpt,
                "representative_id": job.id,
                "voice": "methods email",
                "framing": wording,
                "meld": 0.0,
                "faithful": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "reviewed"
    release.build_reviewed(output, sheet, RewriteSettings("", "", seed=1, mode="per-framing"))
    splits = {split: list(load_tasks(output / f"{split}.jsonl")) for split in ("train", "eval")}
    assert splits["train"][0].prompt == f"{wording}\n\n{build_requirements(train)}"
    verify_morphometry_framings(output, splits)
    with pytest.raises(ValueError, match="changed condition or scope"):
        verify_morphometry_framings(source, splits)
    (output / "framing-review.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="framing-review.jsonl"):
        verify_morphometry_framings(output, splits)

    draft = f"{wording}\n\nI need [[METRICS]] for that compartment."
    job = release._request_jobs()[0]
    assert job.request.rejection(draft) is None
    for changed, reason in (
        (draft.replace("[[METRICS]]", "TV"), "expected exactly one metric placeholder"),
        (draft.replace("[[METRICS]]", "[[METRICS]] and BV"), "metric outside placeholder"),
        (draft + " Omit [[METRICS]].", "expected exactly one metric placeholder"),
        (draft.replace("I need", "Do not calculate"), "metric omission"),
        (draft + " Use watershed.", "new method"),
        (draft + " Send output.py.", "filename"),
        (draft + " Write in JSON.", "delivery instruction"),
        (draft + " Use 14.", "number"),
        (draft + " Give results in millimetres.", "unit"),
        (draft + " Talk to the grader.", "harness talk"),
    ):
        assert reason in job.request.rejection(changed)
    current = {
        "split": job.split,
        "domain": job.domain,
        "template": job.request.template,
        "framing_source": job.scope.source,
        "protocol_excerpt": job.protocol_excerpt,
        "representative_id": job.id,
        "request_template": draft,
        "voice": "methods email",
        "framing": job.request.request(draft),
        "original_prompt": job.original_prompt,
        "delivery_contract": job.request.delivery.fallback,
        "prompt": job.request.prompt(job.request.request(draft), request_only=False),
        "meld": 0.0,
        "faithful": True,
    }
    output = tmp_path / "request-release"
    sheet.write_text(json.dumps(current) + "\n")
    release.build_reviewed(output, sheet, RewriteSettings("", "", seed=1, mode="per-framing"))
    split_tasks = {split: list(load_tasks(output / f"{split}.jsonl")) for split in ("train", "eval")}
    assert split_tasks["train"][0].prompt == current["prompt"]
    assert verify_morphometry_framings(output, split_tasks)
    release.verify(output)
    sheet.write_text(json.dumps(current | {"prompt": current["prompt"] + " Tampered."}) + "\n")
    with pytest.raises(ValueError, match="decision changed source metadata"):
        release.build_reviewed(tmp_path / "tampered-release", sheet, RewriteSettings("", "", mode="per-framing"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
