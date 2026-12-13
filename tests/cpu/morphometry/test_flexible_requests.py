"""Check that flexible requests keep the required facts without repeating boilerplate."""

import json
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

from scripts.environments.flexible_release import _load_additive_requests, _run
from scripts.environments.flexible_requests import (
    Request,
    approved_requests,
    capture_plan,
    capture_requests,
    load_defect_terms,
    revalidate_requests,
    select_requests,
)
from scripts.environments.framing_drafts import Completion
from scripts.environments.morphometry import cohort
from scripts.environments.morphometry.case_input import WholeBoneCase
from scripts.environments.morphometry.overlap import framing_ngrams, has_framing_overlap
from scripts.environments.morphometry.protocol import PROTOCOLS, VOLUMES, WHOLE_BONE_PROTOCOLS
from scripts.environments.request_assignment import ScaffoldingBaseline, assign_requests

_REQUEST = Request(
    "test-01",
    "train",
    "write_fixture",
    "write",
    "Compare volumes in the supplied compartment.",
    "Compare volumes in the supplied compartment.",
    ("TV", "BV"),
    ("mm^3", "mm^3"),
    "csv",
)


@pytest.mark.parametrize("article", ["", "a ", "an ", "the "])
def test_filling_the_report_slot_does_not_duplicate_an_article(article):
    assert _REQUEST.fill(f"Save {article}[[REPORT]].") == "Save a CSV (TV (mm^3) and BV (mm^3))."


def test_scaffolding_cap_ignores_scientific_phrasing_but_blocks_repeated_instructions():
    requests = [replace(_REQUEST, id=f"test-{i:02}") for i in range(10)]
    draft = _REQUEST.fill(
        "Compare volumes in the supplied compartment. Please save [[REPORT]] when you have finished."
    )
    grams = _REQUEST.scaffolding(draft)
    assert "volumes in the supplied" not in grams
    assert "when you have finished" in grams
    assert all("mm" not in gram and "bv" not in gram for gram in grams)
    with pytest.raises(ValueError, match="Request scaffolding"):
        select_requests(requests, {_REQUEST.key: [draft]}, 0)


def test_science_scaffolding_excludes_precision_and_politeness():
    request = replace(_REQUEST, family="research_compute", opening="Use the group named in analysis.csv.")
    grams = request.scaffolding(
        "Could I ask you to provide a single JSON object and provide numeric JSON for the group "
        "in the analysis table, using metric names as keys with at least five significant digits "
        "or five decimal figures where applicable, for this review please?"
    )
    assert not {
        "a single json object",
        "in the analysis table",
        "metric names as keys",
        "at least five significant",
        "significant digits where applicable",
        "five decimal figures where",
    }.intersection(grams)
    assert {"could i ask you", "provide a single json", "and provide numeric json", "for this review please"} <= grams
    assert "analysis code and a" in request.scaffolding("Provide analysis code and a single JSON object.")
    assert {"please provide a markdown", "provide a markdown table"} <= _REQUEST.scaffolding(
        "Please provide a markdown table with TV and BV."
    )
    assert "please provide a csv" in _REQUEST.scaffolding("Please provide a CSV with units for TV and BV.")
    assert "in a csv with" not in _REQUEST.scaffolding("In a CSV with units for TV and BV.")
    assert "give me a json" in request.scaffolding("Give me a JSON object with five significant digits.")
    assert "want a single json" in request.scaffolding("I want a single JSON object with five significant digits.")
    assert "need a single json" in request.scaffolding("We need a single JSON object with five significant digits.")


def test_measurement_scaffolding_excludes_contract_words_but_keeps_scaffolding():
    grams = _REQUEST.scaffolding(
        "Provide analysis code and a JSON object or a markdown table or a text list "
        "with columns and rows and units and values as more inputs arrive for this review."
    )
    assert not {
        "and a json object",
        "and a markdown table",
        "and a text list",
        "with columns and rows",
        "and units and values",
    }.intersection(grams)
    assert {
        "analysis code and a",
        "as more inputs arrive",
        "inputs arrive for this",
        "arrive for this review",
    } <= grams
    requests = [
        replace(_REQUEST, id=f"sci-{i:02}", family="research_compute", units=(), suffix="json") for i in range(10)
    ]
    prompts = [
        f"A single JSON object with numeric values and five significant digits for {i} TV and BV." for i in range(4)
    ]
    assignment = select_requests(requests, {requests[0].key: prompts}, 0)
    assert len(assignment.prompts) == 10


def test_selection_uses_a_noncolliding_approved_draft():
    shared = "Please measure the marked compartment then save [[REPORT]] by the end of the afternoon."
    different = "Could the supplied dimensions give [[REPORT]] before tomorrow's review?"
    held_out = replace(_REQUEST, id="test-02", split="eval")
    assignment = select_requests(
        [_REQUEST, held_out],
        {_REQUEST.key: [shared, different], held_out.key: [shared]},
        0,
    )
    assert assignment.prompts == {_REQUEST.id: different, held_out.id: shared}
    assignment = select_requests(
        [_REQUEST, held_out],
        {_REQUEST.key: [shared], held_out.key: [shared, different]},
        0,
    )
    assert assignment.prompts == {_REQUEST.id: shared, held_out.id: different}


def test_four_use_cap_applies_only_when_the_pool_has_enough_drafts():
    requests = [replace(_REQUEST, id=f"test-{i:02}") for i in range(9)]
    drafts = [
        "Compare TV with BV in the supplied compartment; save a CSV with stated units.",
        "For TV and BV, give the values with units. Put the measurements in CSV.",
        "For this compartment, a CSV containing TV and BV needs both units.",
    ]
    assignment = select_requests(requests, {_REQUEST.key: drafts}, 0)
    assert max(Counter(assignment.prompts.values()).values()) == 4
    assert not assignment.draft_gaps

    assignment = select_requests(requests, {_REQUEST.key: drafts[:2]}, 0)
    assert len(assignment.prompts) == len(requests)
    assert assignment.draft_gaps == {_REQUEST.key: 1}


def test_check_freeform_morphometry_requires_exact_keys_units_and_one_format():
    assert not _REQUEST.rejection(
        "Write reusable code to measure TV and BV in the compartment and save a spreadsheet-style CSV with units."
    )
    assert _REQUEST.missing_facts("Give BV/TV and BV in a CSV with units.") == "missing exact metric names: TV"
    assert (
        _REQUEST.rejection("Summarize TV and BV for the whole batch in CSV or Markdown.") == "extra format: Markdown"
    )
    assert (
        _REQUEST.rejection("Summarize TV and BV for the whole batch in a CSV.")
        == "missing units or units instruction: mm^3"
    )
    assert not replace(_REQUEST, suffix="md").rejection(
        "For TV and BV, give me reusable code and a small table in markdown for other cases and show the units for each result."
    )


def test_check_freeform_science_requires_numeric_keys_and_precision():
    request = replace(_REQUEST, family="research_compute", suffix="json", metrics=("n", "mean_auc"), units=())
    draft = (
        "Return a JSON object using n and mean_auc as its keys and numbers as the values, to five significant figures."
    )
    assert not request.rejection(draft)
    assert (
        request.rejection(
            "Provide a JSON object where the values for n and mean_auc are numbers to five significant figures."
        )
        == "missing JSON object keys"
    )
    assert request.rejection(draft.replace("numbers", "strings")) == "missing numeric JSON values"
    assert request.rejection(draft.replace("five significant figures", "a convenient precision")) == (
        "missing precision rule: five significant digits or figures"
    )


def test_reject_echoed_voice_or_invented_workflow():
    draft = "Write reusable code to measure TV and BV in the compartment and save a CSV with units."
    assert _REQUEST.rejection(f"For the SOP handoff, {draft}") == "voice label: SOP handoff"
    assert (
        _REQUEST.rejection(f"{draft} Let me know which result is required.")
        == "workflow instruction: Let me know which"
    )
    assert not replace(_REQUEST, opening="For the archive handoff, check the volumes.").rejection(
        f"For the archive handoff, {draft}"
    )


def test_scientific_unit_punctuation_and_bulleted_metric_list_are_prose():
    request = replace(_REQUEST, metrics=("mean_control_auc", "growth_rate"), units=("OD*h", "1/h"))
    draft = (
        "Write reusable code to summarize these control curves in a CSV with units:\n"
        "* mean_control_auc (OD*h)\n• growth_rate (1/h)"
    )
    assert not request.rejection(draft)


@pytest.mark.parametrize("scope", ["two definitions of 50% response", "CD4/CD8 co-expression"])
def test_freeform_keeps_scientific_punctuation_in_the_ask(scope):
    assert not _REQUEST.rejection(f"Write reusable code to check {scope} and save a CSV with units for TV and BV.")


def test_invalid_reviewed_candidate_does_not_block_valid_candidate(caplog):
    draft = "Write reusable code to measure TV and BV in the compartment and save a CSV with units."
    row = {
        "split": _REQUEST.split,
        "template": _REQUEST.template,
        "format": _REQUEST.suffix,
        "representative_id": _REQUEST.id,
        "request_template": draft,
        "prompt": draft,
        "faithful": True,
        "reviews": {"neon": True, "opus": True},
        "rejection": None,
        "model": "gemma",
    }
    bad = {**row, "request_template": draft.replace("CSV", "PDF"), "prompt": draft.replace("CSV", "PDF")}
    pools, accepted = approved_requests([_REQUEST], [bad, row])
    assert pools == {_REQUEST.key: [draft]}
    assert accepted == [row]
    assert "extra format: PDF" in caplog.text


def test_only_reusable_jobs_can_ask_to_apply_the_method_to_other_cases():
    draft = "Save TV and BV in a CSV with units. I'll use your script to check other cases."
    assert not _REQUEST.rejection(draft)
    assert replace(_REQUEST, family="report").rejection(draft) == "out-of-scope reuse: other cases"
    assert _REQUEST.rejection(draft + " Should we apply this same logic?").startswith("question back to analyst:")


def test_only_the_refusal_result_can_be_conditional():
    result = "If the data supports it, save TV and BV in a CSV with units."
    assert _REQUEST.rejection(result).startswith("conditional deliverable:")
    refuse = replace(_REQUEST, family="refuse")
    assert not refuse.rejection(f"Write reusable code. {result} Otherwise say why.")
    assert refuse.rejection(f"Write reusable code if possible. {result}").startswith("conditional deliverable:")


def test_science_keeps_analysis_table_controls_and_exact_literals():
    request = replace(
        _REQUEST,
        family="research_compute",
        suffix="json",
        template="diagnostic",
        opening=(
            "The intended-use clinic is in analysis.csv, with the minimum age, index-test cutoff and "
            "external prevalence. Use cutoff_flag and a minimum age of 18."
        ),
        metrics=("n", "mean_auc"),
        units=(),
    )
    draft = (
        "Use cutoff_flag and the intended-use clinic, index-test cutoff and external prevalence in the "
        "analysis table, with minimum age 18. Return n and mean_auc as JSON keys with numeric values "
        "to at least five significant figures."
    )
    assert not request.rejection(draft)
    assert request.rejection(draft.replace("analysis table", "spreadsheet")) == "missing analysis table"
    assert (
        request.rejection(draft.replace("index-test cutoff", "volume"))
        == "missing source condition: index-test cutoff"
    )
    assert request.rejection(draft.replace("age 18", "age 28")) == "missing exact source terms: 18"
    assert (
        request.rejection(draft.replace("cutoff_flag", "the indicator")) == "missing exact source terms: cutoff_flag"
    )


def test_report_shape_does_not_add_a_result_for_each_group():
    report_req = replace(_REQUEST, family="report")
    report_draft = "Report TV and BV in a CSV with units."
    assert (
        report_req.rejection(report_draft.removesuffix(".") + " for each group.")
        == "invented result shape: for each group"
    )
    assert not report_req.rejection("Compare the runs, then " + report_draft[0].lower() + report_draft[1:])
    write_draft = "Write reusable code to summarize the compartment in a CSV with units for TV and BV"
    assert not _REQUEST.rejection(write_draft + " for each scan.")
    assert not _REQUEST.rejection(write_draft + " per case.")


def test_topup_counts_unreviewed_prompts_without_approving_them():
    draft = "Write reusable code to measure TV and BV in the compartment and save a CSV with units."
    row = {
        "split": _REQUEST.split,
        "template": _REQUEST.template,
        "format": _REQUEST.suffix,
        "representative_id": _REQUEST.id,
        "request_template": draft,
        "prompt": draft,
        "faithful": None,
        "rejection": None,
        "model": "gemma",
    }
    assert (
        list(
            capture_requests(
                [_REQUEST], [], client=None, seed=0, workers=1, attempts=1, sample=None, prior=[row], provisional=True
            )
        )
        == []
    )
    assert row["faithful"] is None
    with pytest.raises(ValueError, match="Unknown or unreviewed request pool"):
        approved_requests([_REQUEST], [row])


def test_topup_budget_uses_the_draft_deficit_in_each_pool():
    other = replace(_REQUEST, template="second_fixture")
    requests = [replace(_REQUEST, id=f"first-{i}") for i in range(3)]
    requests.extend(replace(other, id=f"second-{i}") for i in range(9))

    class DraftClient:
        model = "gemma"

        def complete(self, messages, seed, max_tokens):
            return Completion("Write reusable code to measure TV and BV in the compartment and save a CSV with units.")

    pools = list(
        capture_requests(
            requests, [], client=DraftClient(), seed=0, workers=1, attempts=8, sample=None, pass_rate=0.35
        )
    )
    assert {pool[0]["template"]: len(pool) for pool in pools} == {"write_fixture": 3, "second_fixture": 9}


def test_additive_topup_steers_away_from_and_rejects_saturated_split_phrases():
    phrase = "when you have finished"
    bad = f"Write reusable code to measure TV and BV in a CSV with units {phrase}."
    good = "Write reusable code to measure TV and BV in a CSV with units for each compartment."
    messages_seen = []

    class DraftClient:
        model = "gemma"

        def complete(self, messages, seed, max_tokens):
            messages_seen.append(messages)
            return Completion(bad if len(messages_seen) == 1 else good)

    pools = list(
        capture_requests(
            [_REQUEST],
            [],
            client=DraftClient(),
            seed=0,
            workers=1,
            attempts=2,
            sample=None,
            scaffolding_baseline=ScaffoldingBaseline({"train": 8}, {"train": Counter({phrase: 8})}),
        )
    )
    rejected, accepted = pools[0]
    assert rejected["prompt"] is None
    assert rejected["rejection"] == f"split phrase cap already reached: {phrase}"
    assert accepted["prompt"] == good and accepted["rejection"] is None
    assert f'"{phrase}"' in messages_seen[0][1]["content"]


@pytest.mark.parametrize(
    ("family", "draft", "expected"),
    [
        ("write", "Check qc.png and measure pearson_r in a CSV with units.", "filename: qc.png"),
        ("write", "For these benchmarks, measure pearson_r in a CSV with units.", "review language: benchmarks"),
        ("write", "The graders expect pearson_r in a CSV with units.", "review language: graders"),
        ("write", "For this task_id, measure pearson_r in a CSV with units.", "review language: task_id"),
        (
            "write",
            "For the evaluation harness, measure pearson_r in a CSV with units.",
            "review language: evaluation harness",
        ),
        ("write", "Using the training data, measure pearson_r in a CSV with units.", "review language: training data"),
        (
            "report",
            "Measure pearson_r in a CSV with units and make sure the script works on fresh scans.",
            "out-of-scope reuse: fresh scans",
        ),
        ("report", "Write reusable code for pearson_r in a CSV with units.", "out-of-scope reuse: reusable"),
        ("report", "Measure pearson_r in a CSV with units so we can rerun it.", "out-of-scope reuse: rerun"),
    ],
)
def test_audit_validator_repros_are_rejected(family, draft, expected):
    request = replace(_REQUEST, family=family, metrics=("pearson_r",), units=("fraction",))
    assert request.rejection(draft) == expected


@pytest.mark.parametrize("family", ["write", "fix", "refuse"])
def test_rerunnable_families_require_batch_or_reusability_scope(family):
    request = replace(_REQUEST, family=family)
    assert request.rejection("Measure TV and BV in the compartment and save a CSV with units.") == (
        "missing batch or reusability scope"
    )


def test_refuse_requires_invalid_input_handling_or_protocol_reference():
    refuse = replace(_REQUEST, family="refuse")
    assert refuse.rejection("Write reusable code to measure TV and BV and save a CSV with units.") == (
        "missing invalid-input refusal rule"
    )
    assert not refuse.rejection(
        "Write reusable code to measure TV and BV and save a CSV with units, handling invalid inputs per the protocol."
    )


@pytest.mark.parametrize(
    "patch",
    [
        {"model": "gpt-4o"},
        {"rejection": "stale rejection"},
        {"prompt": "Different prompt text."},
    ],
)
def test_approved_requests_raises_on_tampered_or_non_gemma_rows(patch):
    draft = "Write reusable code to measure TV and BV in the compartment and save a CSV with units."
    row = {
        "split": _REQUEST.split,
        "template": _REQUEST.template,
        "format": _REQUEST.suffix,
        "representative_id": _REQUEST.id,
        "request_template": draft,
        "prompt": draft,
        "faithful": True,
        "reviews": {"neon": True, "opus": True},
        "rejection": None,
        "model": "gemma",
        **patch,
    }
    with pytest.raises(ValueError):
        approved_requests([_REQUEST], [row])


def test_assignment_tiebreak_is_deterministic_and_prefers_coverage_over_missing():
    requests = [replace(_REQUEST, id=f"det-{i:02}") for i in range(8)]
    drafts = [
        "Write reusable code to compare TV and BV in a CSV with units.",
        "Provide reusable code for TV and BV in a CSV with units.",
    ]
    first = select_requests(requests, {_REQUEST.key: drafts}, 0)
    second = select_requests(requests, {_REQUEST.key: drafts}, 0)
    assert first.prompts == second.prompts
    assert not first.shortfalls


@pytest.mark.parametrize(
    ("family", "draft", "prefix"),
    [
        (
            "write",
            "Write reusable code. If the data supports it, please provide the CSV with units for TV and BV.",
            "conditional deliverable:",
        ),
        (
            "fix",
            "Provide reusable code and a CSV with units for TV and BV if the data allows.",
            "conditional deliverable:",
        ),
        (
            "report",
            "Measure TV and BV in a CSV with units where possible.",
            "conditional deliverable:",
        ),
        (
            "report",
            "Measure TV and BV in a CSV with units. Should we apply this same verification to the cohort?",
            "out-of-scope reuse:",
        ),
        (
            "research_compute",
            "Return numeric JSON keyed by TV and BV to five significant figures. Should we apply this same logic to other cases in the study?",
            "out-of-scope reuse:",
        ),
        (
            "research_compute",
            "Return numeric JSON keyed by TV and BV to five significant figures for the rest of the cases.",
            "out-of-scope reuse:",
        ),
        (
            "report",
            "Report TV and BV in a table with units for each stack.",
            "invented result shape:",
        ),
        (
            "research_compute",
            "Return numeric JSON keyed by TV and BV to five significant figures for each sample.",
            "invented result shape:",
        ),
        (
            "refuse",
            "Follow the protocol and write reusable code to measure TV and BV in a CSV with units for other scans.",
            "missing invalid-input refusal rule",
        ),
    ],
)
def test_reviewer_noted_patterns_are_rejected(family, draft, prefix):
    request = replace(_REQUEST, family=family, units=() if family == "research_compute" else _REQUEST.units)
    rejection = request.rejection(draft)
    assert rejection is not None and rejection.startswith(prefix)


def test_per_unit_shape_is_allowed_when_present_in_protocol():
    request = replace(_REQUEST, family="report", protocol="Report TV and BV for each stack.")
    assert not request.rejection("Report TV and BV in a CSV with units for each stack.")


def test_approved_requests_binds_prompts_to_capture():
    draft = "Write reusable code to measure TV and BV in the compartment and save a CSV with units."
    captured_row = {
        "split": _REQUEST.split,
        "template": _REQUEST.template,
        "format": _REQUEST.suffix,
        "representative_id": _REQUEST.id,
        "request_template": draft,
        "prompt": draft,
        "faithful": None,
        "rejection": None,
        "model": "gemma",
    }
    approved = {**captured_row, "faithful": True, "reviews": {"neon": True, "opus": True}}
    pools, accepted = approved_requests([_REQUEST], [approved], captured=[captured_row])
    assert pools == {_REQUEST.key: [draft]}
    assert accepted == [approved]

    edited = {**approved, "request_template": draft + " Extra edit.", "prompt": draft + " Extra edit."}
    with pytest.raises(ValueError, match="not found in capture"):
        approved_requests([_REQUEST], [edited], captured=[captured_row])


@pytest.mark.parametrize(
    "patch",
    [
        {},
        {"reviews": {"neon": True}},
        {"reviews": {"neon": True, "opus": "yes"}},
        {"reviews": {"neon": True, "opus": False}, "faithful": True},
    ],
)
def test_approved_requests_requires_matching_per_reviewer_verdicts(patch):
    draft = "Write reusable code to measure TV and BV in the compartment and save a CSV with units."
    row = {
        "split": _REQUEST.split,
        "template": _REQUEST.template,
        "format": _REQUEST.suffix,
        "representative_id": _REQUEST.id,
        "request_template": draft,
        "prompt": draft,
        "faithful": True,
        "rejection": None,
        "model": "gemma",
        **patch,
    }
    with pytest.raises(ValueError, match="reviews"):
        approved_requests([_REQUEST], [row])


def test_approved_requests_rejects_single_reviewer_only_and_conflicting_verdicts():
    draft = "Write reusable code to measure TV and BV in the compartment and save a CSV with units."
    base = {
        "split": _REQUEST.split,
        "template": _REQUEST.template,
        "format": _REQUEST.suffix,
        "representative_id": _REQUEST.id,
        "request_template": draft,
        "prompt": draft,
        "rejection": None,
        "model": "gemma",
    }
    single = {**base, "faithful": False, "reviews": {"neon": True, "opus": False}}
    pools, accepted = approved_requests([_REQUEST], [single])
    assert pools == {}
    assert accepted == []

    both = {**base, "faithful": True, "reviews": {"neon": True, "opus": True}}
    with pytest.raises(ValueError, match="Conflicting verdicts"):
        approved_requests([_REQUEST], [single, both])


@pytest.mark.parametrize("faithful", [False, None])
@pytest.mark.parametrize("include_pending", [False, True])
def test_approved_requests_exempts_validator_rejected_rows_from_reviews(faithful, include_pending):
    draft = "Write reusable code to measure TV and BV in the compartment and save a CSV with units."
    rejected = {
        "split": _REQUEST.split,
        "template": _REQUEST.template,
        "format": _REQUEST.suffix,
        "representative_id": _REQUEST.id,
        "request_template": draft,
        "prompt": None,
        "faithful": faithful,
        "rejection": "duplicate draft",
        "model": "gemma",
    }
    pools, accepted = approved_requests([_REQUEST], [rejected], include_pending=include_pending)
    assert pools == {}
    assert accepted == []


def test_approved_requests_rejects_approved_validator_rejected_row_and_unreviewed_false():
    draft = "Write reusable code to measure TV and BV in the compartment and save a CSV with units."
    base = {
        "split": _REQUEST.split,
        "template": _REQUEST.template,
        "format": _REQUEST.suffix,
        "representative_id": _REQUEST.id,
        "request_template": draft,
        "prompt": None,
        "rejection": "duplicate draft",
        "model": "gemma",
    }
    with pytest.raises(ValueError, match="has rejection"):
        approved_requests([_REQUEST], [{**base, "faithful": True}])

    with pytest.raises(ValueError, match="requires reviews"):
        approved_requests([_REQUEST], [{**base, "prompt": draft, "rejection": None, "faithful": False}])


@pytest.mark.parametrize(
    ("status", "include_pending", "expected_accepted", "expected_in_pool"),
    [
        ("approved", False, 1, True),
        ("rejected", False, 0, False),
        ("pending", True, 0, True),
    ],
)
def test_approved_requests_skips_duplicate_draft_before_seen_verdicts(
    status, include_pending, expected_accepted, expected_in_pool
):
    draft = "Write reusable code to measure TV and BV in the compartment and save a CSV with units."
    base = {
        "split": _REQUEST.split,
        "template": _REQUEST.template,
        "format": _REQUEST.suffix,
        "representative_id": _REQUEST.id,
        "request_template": draft,
        "model": "gemma",
    }
    if status == "approved":
        original = {
            **base,
            "prompt": draft,
            "rejection": None,
            "faithful": True,
            "reviews": {"neon": True, "opus": True},
        }
    elif status == "rejected":
        original = {
            **base,
            "prompt": draft,
            "rejection": None,
            "faithful": False,
            "reviews": {"neon": False, "opus": True},
        }
    else:
        original = {**base, "prompt": draft, "rejection": None, "faithful": None}
    duplicate = {**base, "prompt": None, "rejection": "duplicate draft", "faithful": False}
    pools, accepted = approved_requests([_REQUEST], [original, duplicate], include_pending=include_pending)
    assert len(accepted) == expected_accepted
    if expected_in_pool:
        assert pools == {_REQUEST.key: [draft]}
    else:
        assert pools == {}


def test_approved_requests_raises_on_format_mismatch():
    draft = "Write reusable code to measure TV and BV in the compartment and save a CSV with units."
    row = {
        "split": _REQUEST.split,
        "template": _REQUEST.template,
        "format": "json",
        "representative_id": _REQUEST.id,
        "request_template": draft,
        "prompt": draft,
        "faithful": True,
        "reviews": {"neon": True, "opus": True},
        "rejection": None,
        "model": "gemma",
    }
    with pytest.raises(ValueError, match="does not match representative"):
        approved_requests([_REQUEST], [row])


@pytest.mark.parametrize(
    "draft",
    [
        "If any runs fail this requirement, please exclude those measurements and provide reusable code in a CSV with units for TV and BV.",
        "If we do not have enough replicates, leave the measurements out and provide reusable code in a CSV with units for TV and BV.",
        "For inputs that fail the threshold, give the reason for the exclusion rather than the measurements, with reusable code in a CSV with units for TV and BV.",
        "If the criteria are not met, return the reason for the failure instead of the measurements, with reusable code in a CSV with units for TV and BV.",
        "For each stack, if empty, exclude the measurements and provide reusable code in a CSV with units for TV and BV.",
    ],
)
def test_refusal_handling_accepts_natural_phrasings(draft):
    refuse_req = replace(_REQUEST, family="refuse")
    assert not refuse_req.rejection(draft)


@pytest.mark.parametrize(
    "draft",
    [
        "Provide working code that can be reused for TV and BV in a CSV with units.",
        "Write code to measure TV and BV in a CSV with units that can also be applied to others in the future.",
        "Write a script to apply this method to other scans and measure TV and BV in a CSV with units.",
        "Write code to measure TV and BV in a CSV with units that can be applied across multiple scans.",
        "Write code to measure TV and BV in a CSV with units that can be applied on the rest.",
        "Provide the analysis code and a CSV with units for TV and BV for future data processing.",
        "Provide working code that handles datasets larger than the current example for TV and BV in a CSV with units.",
        "Provide working code to handle larger datasets for TV and BV in a CSV with units.",
        "Write working code to handle our other patient cohorts and save TV and BV in a CSV with units.",
        "Write reusable code to measure TV and BV and save a CSV with units, keeping the script clean where possible.",
        "Write reusable code to measure TV and BV and save a CSV with units, and keep it clean where possible.",
    ],
)
def test_batch_scope_and_hedge_accept_legitimate_drafts(draft):
    assert not _REQUEST.rejection(draft)


def test_hedge_still_rejects_conditional_deliverable():
    assert _REQUEST.rejection("If possible, write reusable code to measure TV and BV in a CSV with units.")
    assert replace(_REQUEST, family="refuse").rejection(
        "If the data support it, please provide reusable code to measure TV and BV in a CSV with units."
    )


def test_batch_scope_rejects_bare_apply_without_reusability_object():
    assert (
        _REQUEST.rejection(
            "Write a script to apply a threshold to the image and measure TV and BV in a CSV with units."
        )
        == "missing batch or reusability scope"
    )
    assert (
        _REQUEST.rejection(
            "Write a script where Gaussian smoothing is applied to the mask to measure TV and BV in a CSV with units."
        )
        == "missing batch or reusability scope"
    )


def test_reuse_allows_this_new_scan_and_ignore_other_scans():
    report_req = replace(_REQUEST, family="report")
    assert not report_req.rejection("Summarize this new scan and report TV and BV in a CSV with units.")
    assert not report_req.rejection("Ignore other scans and report TV and BV in a CSV with units.")


def test_science_json_keys_accepts_mapping_to_numeric_values():
    sci_req = replace(_REQUEST, family="research_compute", units=(), suffix="json")
    assert not sci_req.rejection(
        "Return a single JSON object mapping TV and BV to numeric values to five significant digits."
    )


def test_revalidate_requests_updates_unreviewed_and_leaves_verdicts_untouched():
    refuse_req = replace(_REQUEST, id="refuse-01", template="refuse_fixture", family="refuse")
    recovered_draft = (
        "If any runs fail this requirement, exclude those measurements and provide reusable code "
        "in a CSV with units for TV and BV."
    )
    newly_rejected_draft = (
        "Follow the protocol and write reusable code to measure TV and BV in a CSV with units for other scans."
    )
    rows = [
        {
            "split": refuse_req.split,
            "template": refuse_req.template,
            "format": refuse_req.suffix,
            "representative_id": refuse_req.id,
            "request_template": recovered_draft,
            "prompt": None,
            "faithful": False,
            "rejection": "missing invalid-input refusal rule",
            "model": "gemma",
        },
        {
            "split": refuse_req.split,
            "template": refuse_req.template,
            "format": refuse_req.suffix,
            "representative_id": refuse_req.id,
            "request_template": newly_rejected_draft,
            "prompt": newly_rejected_draft,
            "faithful": None,
            "rejection": None,
            "model": "gemma",
        },
        {
            "split": refuse_req.split,
            "template": refuse_req.template,
            "format": refuse_req.suffix,
            "representative_id": refuse_req.id,
            "request_template": recovered_draft,
            "prompt": None,
            "faithful": False,
            "rejection": "duplicate draft",
            "model": "gemma",
        },
        {
            "split": refuse_req.split,
            "template": refuse_req.template,
            "format": refuse_req.suffix,
            "representative_id": refuse_req.id,
            "request_template": newly_rejected_draft,
            "prompt": newly_rejected_draft,
            "faithful": True,
            "reviews": {"neon": True, "opus": True},
            "rejection": None,
            "model": "gemma",
        },
        {
            "split": refuse_req.split,
            "template": refuse_req.template,
            "format": refuse_req.suffix,
            "representative_id": refuse_req.id,
            "request_template": recovered_draft,
            "prompt": None,
            "faithful": False,
            "reviews": {"neon": False, "opus": False},
            "rejection": "missing invalid-input refusal rule",
            "model": "gemma",
        },
        {
            "split": refuse_req.split,
            "template": refuse_req.template,
            "format": refuse_req.suffix,
            "representative_id": refuse_req.id,
            "request_template": newly_rejected_draft,
            "prompt": newly_rejected_draft,
            "faithful": None,
            "reviews": {"neon": True, "opus": True},
            "rejection": None,
            "model": "gemma",
        },
        {
            "split": refuse_req.split,
            "template": refuse_req.template,
            "format": refuse_req.suffix,
            "representative_id": refuse_req.id,
            "request_template": newly_rejected_draft,
            "prompt": newly_rejected_draft,
            "faithful": True,
            "rejection": None,
            "model": "gemma",
        },
    ]
    revalidated, stats = revalidate_requests([refuse_req], rows)
    assert stats == {
        "total": 7,
        "recovered": 1,
        "newly_rejected": 1,
        "unchanged_rejected": 2,
        "unchanged_valid": 3,
    }
    assert revalidated[0]["rejection"] is None
    assert revalidated[0]["faithful"] is None
    assert revalidated[0]["prompt"] == recovered_draft

    assert revalidated[1]["rejection"] == "missing invalid-input refusal rule"
    assert revalidated[1]["faithful"] is False
    assert revalidated[1]["prompt"] is None

    assert revalidated[2]["rejection"] == "duplicate draft"
    assert revalidated[2]["faithful"] is False
    assert revalidated[2]["prompt"] is None

    assert revalidated[3] == rows[3]
    assert revalidated[4] == rows[4]
    assert revalidated[5] == rows[5]
    assert revalidated[6] == rows[6]


@pytest.mark.parametrize(
    "word",
    [
        "normalisation",
        "analyse",
        "analysed",
        "colour",
        "labelled",
        "labelling",
        "modelled",
        "licence",
        "centre",
        "behaviour",
        "summarise",
        "standardised",
        "optimisation",
        "tumour",
        "grey",
        "millimetre",
        "haemoglobin",
        "programme",
        "catalogue",
    ],
)
def test_british_spelling_is_rejected(word):
    draft = f"Write reusable code to {word} the compartment and measure TV and BV in a CSV with units."
    assert (_REQUEST.rejection(draft) or "").startswith("British spelling:")


def test_us_spelling_is_accepted_and_capture_normalizes_opening():
    us_draft = (
        "Write reusable code to normalize, analyze, summarize, standardize, and optimize the color, "
        "center, behavior, tumor, gray, millimeter, hemoglobin, program, and catalog values for TV and BV "
        "in a CSV with units."
    )
    assert _REQUEST.rejection(us_draft) is None
    uk_opening = "Review the plate-control normalisation in the compartment."
    uk_req = replace(_REQUEST, opening=uk_opening)
    seen_messages = []

    class _Client:
        model = "gemma-3-4b"

        def complete(self, messages, seed, *, max_tokens=320):
            seen_messages.append(messages)
            return Completion(
                text="Write reusable code to measure TV and BV in a CSV with units.",
                finish_reason="stop",
            )

    rows = list(
        capture_requests(
            [uk_req],
            [],
            client=_Client(),
            seed=0,
            workers=1,
            attempts=1,
            sample=None,
        )
    )
    assert len(rows) == 1
    assert "normalization" in seen_messages[0][1]["content"]
    assert "normalisation" not in seen_messages[0][1]["content"]
    assert "vary how you open the message and which verbs introduce the ask" in seen_messages[0][0]["content"]
    assert "Please provide" not in seen_messages[0][0]["content"]

    uk_reviewed = {
        "split": _REQUEST.split,
        "template": _REQUEST.template,
        "format": _REQUEST.suffix,
        "representative_id": _REQUEST.id,
        "request_template": "Write reusable code to check normalisation for TV and BV in a CSV with units.",
        "prompt": "Write reusable code to check normalisation for TV and BV in a CSV with units.",
        "faithful": True,
        "reviews": {"neon": True, "opus": True},
        "rejection": None,
        "model": "gemma",
    }
    pools, accepted = approved_requests([_REQUEST], [uk_reviewed])
    assert pools == {}
    assert accepted == []
    assert "normalisation" in uk_reviewed["prompt"]


def test_select_requests_respects_max_uses_and_max_unassigned():
    requests = [replace(_REQUEST, id=f"test-{i:02}") for i in range(10)]
    drafts = [
        "Write reusable code to measure TV and BV in a CSV with units for future scans.",
        "Provide working software computing TV and BV in a CSV with units for other batches.",
    ]
    # 2 drafts * 4 uses = 8 < 10 -> draft_gap=1 at max_uses=4, 0 at max_uses=6
    assert assign_requests(requests, {_REQUEST.key: drafts}, 0, max_uses=4).draft_gaps == {_REQUEST.key: 1}
    assignment = select_requests(requests, {_REQUEST.key: drafts}, 0, max_uses=6, max_unassigned=0.0)
    assert len(assignment.prompts) == 10
    assert max(Counter(assignment.prompts.values()).values()) <= 6

    # 1 draft with scaffolding capped at 8 on 10 tasks -> 2 unassigned (20%)
    partial = select_requests(requests, {_REQUEST.key: [drafts[0]]}, 0, max_uses=6, max_unassigned=0.20)
    assert len(partial.prompts) == 8
    assert partial.shortfalls == {_REQUEST.key: 2}
    with pytest.raises(ValueError, match="Unassigned tasks by pool"):
        select_requests(requests, {_REQUEST.key: [drafts[0]]}, 0, max_uses=6, max_unassigned=0.10)


def test_science_scaffolding_uses_cross_template_split_cap_and_within_pool_cap():
    sci_a = replace(_REQUEST, family="research_compute", template="diagnostic", units=(), suffix="json")
    sci_b = replace(_REQUEST, family="research_compute", template="kinetics", units=(), suffix="json")
    # 60 tasks in pool A + 100 tasks in pool B = 160 in train -> default split cap = max(floor(160 * 0.25), 8) = 40;
    # default pool A cap = max(ceil(0.5 * 60), 8) = 30.
    requests = [replace(sci_a, id=f"a-{i:02}") for i in range(60)] + [
        replace(sci_b, id=f"b-{i:02}") for i in range(100)
    ]
    pool_a_drafts = [
        "Alpha beta gamma delta returns a single JSON object with numeric values to five significant digits for TV and BV."
    ]
    shared_a = "Shared cross pool phrase gives a single JSON object with numeric values to five significant digits for TV and BV."
    shared_b = "Shared cross pool phrase gives a single JSON object with numeric values to five significant digits for TV and BV."
    assignment = assign_requests(
        requests,
        {sci_a.key: [*pool_a_drafts, shared_a], sci_b.key: [shared_b]},
        0,
        max_uses=50,
    )
    a_counts = Counter(assignment.prompts[r.id] for r in requests[:60] if r.id in assignment.prompts)
    b_counts = Counter(assignment.prompts[r.id] for r in requests[60:] if r.id in assignment.prompts)
    assert a_counts[pool_a_drafts[0]] == 30
    assert a_counts[shared_a] + b_counts[shared_b] == 40
    assert assignment.scaffolding["train"]["cap"] == 40
    assert assignment.scaffolding["train"]["over_cap"] == 0
    assert assignment.scaffolding["train"]["pools"]["train:diagnostic:json"]["cap"] == 30
    assert assignment.scaffolding["train"]["pools"]["train:diagnostic:json"]["over_cap"] == 0

    # Explicit 0.25 pool cap + 0.05 split cap overrides work as before.
    tight = assign_requests(
        requests,
        {sci_a.key: [*pool_a_drafts, shared_a], sci_b.key: [shared_b]},
        0,
        max_uses=30,
        science_split_cap_fraction=0.05,
        science_pool_cap_fraction=0.25,
    )
    assert tight.scaffolding["train"]["cap"] == 8
    assert tight.scaffolding["train"]["pools"]["train:diagnostic:json"]["cap"] == 15

    with pytest.raises(ValueError, match="science_split_cap_fraction"):
        assign_requests(requests, {}, 0, science_split_cap_fraction=0.0)
    with pytest.raises(ValueError, match="science_pool_cap_fraction"):
        assign_requests(requests, {}, 0, science_pool_cap_fraction=0.0)


def test_measurement_scaffolding_split_cap_has_an_override_and_floor():
    requests = [replace(_REQUEST, id=f"measurement-{i:02}") for i in range(160)]
    draft = "Write reusable code to measure TV and BV in a CSV with units using alpha beta gamma delta."
    pools = {_REQUEST.key: [draft]}
    default = select_requests(requests, pools, 0, max_uses=30, max_unassigned=1.0)
    override = select_requests(
        requests, pools, 0, max_uses=30, max_unassigned=1.0, measurement_split_cap_fraction=0.15
    )
    floor = select_requests(requests, pools, 0, max_uses=30, max_unassigned=1.0, measurement_split_cap_fraction=0.01)
    assert (len(default.prompts), len(override.prompts), len(floor.prompts)) == (16, 24, 8)
    assert capture_plan(requests, pools, 0, max_uses=28) == {_REQUEST.key: 6}
    assert capture_plan(requests, pools, 0, max_uses=28, measurement_split_cap_fraction=0.15) == {_REQUEST.key: 5}
    with pytest.raises(ValueError, match="measurement_split_cap_fraction"):
        select_requests(requests, pools, 0, measurement_split_cap_fraction=0.0)


@pytest.mark.parametrize("contrast", cohort.CONTRASTS.values())
def test_cohort_requests_need_the_named_signed_contrast(contrast):
    request = replace(
        _REQUEST,
        family="fix",
        contrast=contrast,
        metrics=tuple(cohort.UNITS),
        units=tuple(cohort.UNITS.values()),
    )
    deliverable = (
        f" Repair the supplied script so it works on fresh cases and save a CSV with "
        f"{', '.join(request.metrics)}, including units."
    )
    assert request.rejection(contrast.request + deliverable) is None
    assert request.rejection(f"Calculate BV/TV for {contrast.test} minus {contrast.reference}." + deliverable) is None
    for sentence in (
        f"Compare {contrast.test} crops relative to our {contrast.reference} controls and show the difference.",
        f"Measure the change by subtracting the mean {contrast.reference} from {contrast.test}.",
    ):
        assert request.rejection(sentence + deliverable) is None
    for sentence in (
        f"Calculate the signed change between {contrast.test} and {contrast.reference}.",
        f"Compare {contrast.reference} relative to {contrast.test}.",
    ):
        assert "in that order" in request.rejection(sentence + deliverable)
    for sentence, reason in (
        ("Report the absolute difference.", "signed, not absolute"),
        (f"The {contrast.test} crops already show a shift in BV/TV.", "asserted cohort result"),
        (
            f"The {contrast.test} crops show a signed change in BV/TV relative to {contrast.reference}.",
            "asserted cohort result",
        ),
        (f"The {contrast.test} group has a measurable effect on BV/TV.", "asserted cohort result"),
        ("This is needed to establish statistical validity.", "invented cohort purpose"),
        ("The supplied script only processes the first group.", "invented cohort script defect"),
    ):
        assert reason in request.rejection(contrast.request + deliverable + " " + sentence)


def test_cohort_capture_preserves_the_registered_opening_and_repair_scope():
    contrast = cohort.CONTRASTS["stephens"]
    request = replace(_REQUEST, family="fix", contrast=contrast)
    messages_seen = []

    class _Client:
        model = "gemma-test"

        def complete(self, messages, seed, *, max_tokens):
            messages_seen.extend(messages)
            return Completion(text="", finish_reason="stop")

    list(
        capture_requests(
            [request],
            [
                {
                    "faithful": True,
                    "split": request.split,
                    "framing_source": request.opening,
                    "framing": "Wrong opening.",
                }
            ],
            client=_Client(),
            seed=0,
            workers=1,
            attempts=1,
            sample=None,
        )
    )
    user = messages_seen[1]["content"]
    assert contrast.request in user and "Wrong opening." not in user
    assert "repair the supplied script" in user
    assert "direction words" in user and "Do not describe a result" in user
    assert "say what the script gets wrong" in user


def test_additive_capture_only_uses_new_whole_bone_templates(tmp_path, monkeypatch):
    task = SimpleNamespace(
        id="whole-01",
        visible_case=WholeBoneCase(0, "hasi-01", "hasi:01"),
        prompt="Place the region next to the distal femoral growth plate.",
        template_prompt="Place the region next to the distal femoral growth plate.",
        protocol=WHOLE_BONE_PROTOCOLS["hasi"],
        split_family="whole_bone_hasi_write",
        family="write",
        metrics=VOLUMES,
        report_file="result.json",
    )
    old = SimpleNamespace(
        **{**vars(task), "id": "v7-old", "visible_case": object(), "prompt": "Preserve the old request."}
    )
    rewritten = SimpleNamespace(**{**vars(task), "id": "rewritten", "prompt": "A reviewed revision."})
    monkeypatch.setattr(
        "scripts.environments.flexible_release.load_tasks",
        lambda path: [old, task, rewritten] if path.stem == "train" else [],
    )
    (tmp_path / "flexible-release.json").write_text(
        json.dumps({"scaffolding": {"train": {"cap": 10}, "eval": {"cap": 8}}})
    )
    requests, _ = _load_additive_requests(tmp_path)
    assert [request.id for request in requests] == [task.id]
    draft = "Write reusable code to place the trabecular region and save TV, BV, and BV/TV in JSON with units."
    assert requests[0].rejection(draft) == "missing Boolean region mask"
    assert requests[0].rejection(draft + " Save a Boolean region mask on the original scan grid.") is None


def test_assignment_never_picks_a_draft_that_repeats_a_kept_prompt_of_the_other_split():
    kept = (
        "Write reusable code to place the trabecular region and save TV, BV, and BV/TV in JSON with units. "
        "Save a Boolean region mask on the original scan grid."
    )
    colliding = (
        "Write reusable code to place the trabecular region and report TV, BV, and BV/TV in JSON with units. "
        "Save a Boolean mask on the original scan grid."
    )
    clean = "Measure TV and BV in each supplied compartment and save a CSV with units."
    # The release check refuses this pair (verify_overlap's prompt limit is 0.55).
    assert has_framing_overlap(framing_ngrams(kept), framing_ngrams(colliding))
    request = replace(_REQUEST, split="eval")
    baseline = ScaffoldingBaseline({"eval": 8}, {}, {"train": (kept,)})
    for seed in range(8):
        chosen = assign_requests([request], {request.key: [colliding, clean]}, seed, scaffolding_baseline=baseline)
        assert chosen.prompts == {request.id: clean}
    short = assign_requests([request], {request.key: [colliding]}, 0, scaffolding_baseline=baseline)
    assert not short.prompts and short.draft_gaps == {request.key: 1}
    same_split = ScaffoldingBaseline({"eval": 8}, {}, {"eval": (kept,)})
    assert assign_requests([request], {request.key: [colliding]}, 0, scaffolding_baseline=same_split).prompts


def test_additive_build_counts_inherited_wording_against_frozen_split_cap(tmp_path, monkeypatch):
    opening = "Place the region next to the distal femoral growth plate."
    whole = SimpleNamespace(
        visible_case=WholeBoneCase(0, "hasi-01", "hasi:01"),
        prompt=opening,
        template_prompt=opening,
        protocol=WHOLE_BONE_PROTOCOLS["hasi"],
        split_family="whole_bone_hasi_write",
        family="write",
        metrics=VOLUMES,
        report_file="result.json",
    )
    added = [SimpleNamespace(**vars(whole), id=f"new-{i}") for i in range(9)]
    common = (
        "Write reusable code to place the trabecular region and save TV, BV, and BV/TV in JSON with units. "
        "Save a Boolean region mask on the original scan grid."
    )
    old = SimpleNamespace(**{**vars(added[0]), "id": "old", "prompt": common})
    source = tmp_path / "source"
    output = tmp_path / "reviewed"
    source.mkdir()
    inherited = json.dumps({"id": old.id, "prompt": old.prompt}) + "\n"
    (source / "train.jsonl").write_text(
        inherited + "".join(json.dumps({"id": task.id, "prompt": opening}) + "\n" for task in added)
    )
    (source / "eval.jsonl").touch()
    monkeypatch.setattr(
        "scripts.environments.flexible_release.load_tasks",
        lambda path: [old, *added] if path.stem == "train" else [],
    )
    monkeypatch.setattr("scripts.environments.flexible_release.verify_overlap", lambda *args, **kwargs: None)
    review = tmp_path / "review.jsonl"
    review.write_text(
        "".join(
            json.dumps(
                {
                    "representative_id": added[0].id,
                    "split": "train",
                    "template": whole.split_family,
                    "format": "json",
                    "model": "gemma",
                    "original_request": opening,
                    "protocol": PROTOCOLS[whole.protocol].text,
                    "request_template": common + tail,
                    "prompt": common + tail,
                    "faithful": True,
                    "reviews": {"neon": True, "opus": True},
                }
            )
            + "\n"
            for tail in ("", " Retain the native indexing.", " Keep the scan spacing unchanged.")
        )
    )
    args = SimpleNamespace(
        action="build",
        additive=True,
        source=source,
        output=output,
        approvals=[review],
        capture=[review],
        max_uses=None,
        max_unassigned=0,
        measurement_split_cap_fraction=None,
        seed=0,
    )
    metadata = source / "flexible-release.json"
    metadata.write_text(json.dumps({"scaffolding": {"train": {"cap": 10}, "eval": {"cap": 8}}}))
    result = _run(args)
    assert result["tasks_reworded"] == 9
    assert result["scaffolding"]["train"]["cap"] == 10
    assert result["scaffolding"]["train"]["top_10"][0][1] == 10
    assert (output / "train.jsonl").read_text().splitlines(keepends=True)[0] == inherited
    assert _run(SimpleNamespace(**{**vars(args), "action": "verify"})) == result

    metadata.write_text(json.dumps({"scaffolding": {"train": {"cap": 9}, "eval": {"cap": 8}}}))
    args.output = tmp_path / "too-tight"
    with pytest.raises(ValueError, match="Unassigned tasks by pool"):
        _run(args)
    assert not args.output.exists()


def test_load_defect_terms_merges_files_and_validates_inputs(tmp_path):
    first = tmp_path / "lane1.json"
    second = tmp_path / "lane2.json"
    first.write_text(json.dumps({"viability_4pl/fix": ["two distinct definitions"]}))
    second.write_text(
        json.dumps(
            {
                "viability_4pl/fix": ["IC50.*IC50"],
                "calibration_v6/refuse": ["lack selected tissue"],
            }
        )
    )
    terms = load_defect_terms([first, second])
    assert [entry["file"] for entry in terms.files] == ["lane1.json", "lane2.json"]
    assert len(terms.patterns["viability_4pl/fix"]) == 2
    assert len(terms.patterns["calibration_v6/refuse"]) == 1

    bad_regex = tmp_path / "bad_regex.json"
    bad_regex.write_text(json.dumps({"viability_4pl/fix": ["[unclosed"]}))
    with pytest.raises(ValueError, match="Invalid defect regex"):
        load_defect_terms([bad_regex])

    not_list = tmp_path / "not_list.json"
    not_list.write_text(json.dumps({"viability_4pl/fix": "two distinct definitions"}))
    with pytest.raises(ValueError, match="must be a list"):
        load_defect_terms([not_list])


def test_defect_terms_filter_build_and_verify(tmp_path, monkeypatch):
    opening = "Place the region next to the distal femoral growth plate."
    whole = SimpleNamespace(
        visible_case=WholeBoneCase(0, "hasi-01", "hasi:01"),
        prompt=opening,
        template_prompt=opening,
        protocol=WHOLE_BONE_PROTOCOLS["hasi"],
        split_family="whole_bone_hasi_write",
        family="write",
        metrics=VOLUMES,
        report_file="result.json",
    )
    added = [SimpleNamespace(**vars(whole), id=f"new-{i}") for i in range(4)]
    bad_draft = (
        "Write reusable code to place the trabecular region and report TV, BV, and BV/TV in JSON with units "
        "without conflating two distinct definitions of response. Save a Boolean region mask on the original scan grid."
    )
    good_draft = (
        "Write reusable code to place the trabecular region and save TV, BV, and BV/TV in JSON with units. "
        "Save a Boolean region mask on the original scan grid."
    )
    source = tmp_path / "source"
    output = tmp_path / "reviewed"
    source.mkdir()
    (source / "train.jsonl").write_text("".join(json.dumps({"id": t.id, "prompt": opening}) + "\n" for t in added))
    (source / "eval.jsonl").touch()
    (source / "flexible-release.json").write_text(
        json.dumps({"scaffolding": {"train": {"cap": 10}, "eval": {"cap": 8}}})
    )
    monkeypatch.setattr(
        "scripts.environments.flexible_release.load_tasks",
        lambda path: added if path.stem == "train" else [],
    )
    monkeypatch.setattr("scripts.environments.flexible_release.verify_overlap", lambda *args, **kwargs: None)

    review = tmp_path / "review.jsonl"
    review.write_text(
        "".join(
            json.dumps(
                {
                    "representative_id": added[0].id,
                    "split": "train",
                    "template": whole.split_family,
                    "format": "json",
                    "model": "gemma",
                    "original_request": opening,
                    "protocol": PROTOCOLS[whole.protocol].text,
                    "request_template": draft,
                    "prompt": draft,
                    "faithful": True,
                    "reviews": {"neon": True, "opus": True},
                }
            )
            + "\n"
            for draft in (bad_draft, good_draft)
        )
    )
    terms_file = tmp_path / "terms.json"
    terms_file.write_text(json.dumps({f"{whole.protocol}/{whole.family}": ["Two Distinct Definitions"]}))

    args = SimpleNamespace(
        action="build",
        additive=True,
        source=source,
        output=output,
        approvals=[review],
        capture=[review],
        defect_terms=[terms_file],
        max_uses=None,
        max_unassigned=0,
        measurement_split_cap_fraction=None,
        seed=0,
    )
    result = _run(args)
    assert result["tasks_reworded"] == 4
    assert result["defect_terms"]["files"][0]["file"] == "terms.json"
    assert result["defect_terms"]["removed_by_group"] == {f"{whole.protocol}/{whole.family}": 1}
    assigned_prompts = {json.loads(line)["prompt"] for line in (output / "train.jsonl").read_text().splitlines()}
    assert assigned_prompts == {good_draft}
    assert _run(SimpleNamespace(**{**vars(args), "action": "verify"})) == result

    # Filtering out the remaining good draft leaves the pool short of 4-use coverage.
    strict_terms = tmp_path / "strict_terms.json"
    strict_terms.write_text(
        json.dumps({f"{whole.protocol}/{whole.family}": ["two distinct definitions", "trabecular region"]})
    )
    with pytest.raises(ValueError, match="Unassigned tasks by pool"):
        _run(SimpleNamespace(**{**vars(args), "output": tmp_path / "short", "defect_terms": [strict_terms]}))


def test_capture_and_top_up_reject_defect_terms(tmp_path):
    target_req = replace(
        _REQUEST, id="req-1", template="different_midpoints", family="fix", protocol_name="viability_4pl"
    )
    other_req = replace(_REQUEST, id="req-2", template="other_task", family="write", protocol_name="other_proto")
    terms_file = tmp_path / "terms.json"
    terms_file.write_text(json.dumps({"viability_4pl/fix": ["two distinct definitions"]}))
    terms = load_defect_terms([terms_file])

    bad_draft = (
        "Fix the script so it avoids two distinct definitions and writes TV (mm^3) and BV (mm^3) in a CSV "
        "for additional cases."
    )
    good_draft = "Fix the script so it writes TV (mm^3) and BV (mm^3) in a CSV for additional cases."

    class FakeClient:
        model = "gemma-4-26b"

        def __init__(self, replies):
            self._replies = iter(replies)

        def complete(self, messages, seed, max_tokens=320):
            return Completion(next(self._replies), "stop")

    # Direct capture rejects the matching draft with group and pattern, keeping non-matching drafts.
    rows = list(
        capture_requests(
            [target_req],
            [],
            client=FakeClient([bad_draft, good_draft]),
            seed=0,
            workers=1,
            attempts=2,
            sample=None,
            defect_terms=terms,
        )
    )[0]
    assert rows[0]["faithful"] is False
    assert rows[0]["prompt"] is None
    assert rows[0]["rejection"] == "defect term (viability_4pl/fix): two distinct definitions"
    assert rows[1]["rejection"] is None

    # Top-up treats prior approved wordings matching defect terms as unavailable and only refills the emptied pool.
    prior = [
        {
            "split": "train",
            "template": "different_midpoints",
            "format": "csv",
            "representative_id": target_req.id,
            "original_request": target_req.opening,
            "protocol": target_req.protocol,
            "request_template": bad_draft,
            "prompt": bad_draft,
            "faithful": True,
            "reviews": {"neon": True, "opus": True},
            "model": "gemma-4-26b",
            "rejection": None,
        },
        {
            "split": "train",
            "template": "other_task",
            "format": "csv",
            "representative_id": other_req.id,
            "original_request": other_req.opening,
            "protocol": other_req.protocol,
            "request_template": good_draft,
            "prompt": good_draft,
            "faithful": True,
            "reviews": {"neon": True, "opus": True},
            "model": "gemma-4-26b",
            "rejection": None,
        },
    ]
    top_up_batches = list(
        capture_requests(
            [target_req, other_req],
            [],
            client=FakeClient([good_draft]),
            seed=0,
            workers=1,
            attempts=1,
            sample=None,
            prior=prior,
            defect_terms=terms,
        )
    )
    assert len(top_up_batches) == 1
    assert top_up_batches[0][0]["template"] == "different_midpoints"
    assert top_up_batches[0][0]["rejection"] is None


def test_dry_run_reports_per_pool_counts_and_shortfall(tmp_path, monkeypatch):
    opening = "Place the region next to the distal femoral growth plate."
    whole = SimpleNamespace(
        visible_case=WholeBoneCase(0, "hasi-01", "hasi:01"),
        prompt=opening,
        template_prompt=opening,
        protocol=WHOLE_BONE_PROTOCOLS["hasi"],
        split_family="whole_bone_hasi_write",
        family="write",
        metrics=VOLUMES,
        report_file="result.json",
    )
    tasks = [SimpleNamespace(**vars(whole), id=f"task-{i}") for i in range(5)]
    bad_draft = (
        "Write reusable code to place the trabecular region and report TV, BV, and BV/TV in JSON with units "
        "without conflating two distinct definitions of response. Save a Boolean region mask on the original scan grid."
    )
    good_draft = (
        "Write reusable code to place the trabecular region and save TV, BV, and BV/TV in JSON with units. "
        "Save a Boolean region mask on the original scan grid."
    )
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.jsonl").write_text("".join(json.dumps({"id": t.id, "prompt": opening}) + "\n" for t in tasks))
    (source / "eval.jsonl").touch()
    (source / "flexible-release.json").write_text(json.dumps({"max_uses": 4}))
    monkeypatch.setattr(
        "scripts.environments.flexible_release.load_tasks",
        lambda path: tasks if path.stem == "train" else [],
    )
    review = tmp_path / "review.jsonl"
    review.write_text(
        "".join(
            json.dumps(
                {
                    "representative_id": tasks[0].id,
                    "split": "train",
                    "template": whole.split_family,
                    "format": "json",
                    "model": "gemma",
                    "original_request": opening,
                    "protocol": PROTOCOLS[whole.protocol].text,
                    "request_template": draft,
                    "prompt": draft,
                    "faithful": True,
                    "reviews": {"neon": True, "opus": True},
                }
            )
            + "\n"
            for draft in (bad_draft, good_draft)
        )
    )
    terms_file = tmp_path / "terms.json"
    terms_file.write_text(json.dumps({f"{whole.protocol}/{whole.family}": ["two distinct definitions"]}))

    report = _run(
        SimpleNamespace(
            action="dry-run",
            source=source,
            approvals=[review],
            defect_terms=[terms_file],
            max_uses=None,
            additive=False,
        )
    )
    assert report["max_uses"] == 4
    assert report["defect_terms"]["removed_by_group"] == {f"{whole.protocol}/{whole.family}": 1}
    assert report["summary"] == {"total_pools": 1, "pools_affected": 1, "pools_short": 1, "total_shortfall": 1}
    assert report["short_pools"] == [
        {
            "split": "train",
            "template": whole.split_family,
            "format": "json",
            "group": f"{whole.protocol}/{whole.family}",
            "tasks": 5,
            "before": 2,
            "after": 1,
            "removed": 1,
            "shortfall": 1,
        }
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
