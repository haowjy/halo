"""Offline GRPO's dataset rows: each stored ``(prompt, completions, rewards)`` group becomes one tokenized training
row per completion, carrying its group-relative advantage. An image run's rows also carry the group's images, its
rendered prompt and a hash of those images."""

import hashlib
import logging
from collections.abc import Iterator
from functools import partial
from typing import Any

from datasets import Features, Sequence, Value
from datasets import Image as ImageFeature
from PIL import Image

from halo.data.chat_render import lacks_emitted_bos, render_chat_template
from halo.data.collators.offline_grpo import COMPLETION_LOSS_MASK_COLUMN, IMAGE_DIGEST_COLUMN, PROMPT_TEXT_COLUMN
from halo.data.completion_spans import SpanBounds, resolve_completion_spans, resolve_span_bounds
from halo.data.conversation import chat_template_kwargs, reject_image_content, resolve_json_value
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import (
    render_prompt_completions,
    tokenize_completions_alone,
    tokenize_prompt_completions,
)
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.turn_markers import (
    reject_unusable_response_marker,
    resolve_eos_token_ids,
    tokenize_response_template,
)
from halo.data.vlm_detection import VLM_RAW_IMAGE_COLUMNS
from halo.data.vlm_render import (
    encode_conversation_images,
    extract_conversation_images,
    render_vlm_text,
    run_vlm_processor,
)
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.introspection.context_window import is_bounded_length
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.objective.advantages import compute_group_advantages
from halo.trainers.grpo.offline.image_rows import (
    IMAGE_INPUTS_COLUMN,
    IMAGE_ROW_FEATURES,
    group_carries_images,
    tokenize_image_group,
)

logger = logging.getLogger(__name__)

_IMAGES_COLUMN = VLM_RAW_IMAGE_COLUMNS[0]
# Pinned: a writer batch whose groups hold no image would infer ``images`` as ``List(null)`` and refuse the image rows
# after it.
OFFLINE_GRPO_VLM_FEATURES = Features(
    {
        "prompt_input_ids": Sequence(Value("int64")),
        "completion_input_ids": Sequence(Value("int64")),
        "group_id": Value("int64"),
        "group_size": Value("int64"),
        "advantage": Value("float64"),
        _IMAGES_COLUMN: Sequence(ImageFeature()),
        IMAGE_DIGEST_COLUMN: Value("string"),
        PROMPT_TEXT_COLUMN: Value("string"),
    }
)


def _scored_groups(
    batch: dict[str, list],
    indices: list[int],
    *,
    advantage_method: str,
    best_completion_emphasis: float | str,
    drop_degenerate_groups: bool,
) -> Iterator[tuple[int, int, list[float]]]:
    """``(position in batch, group index, advantages)`` of each group the map keeps."""
    for position, (completions_list, rewards_list, idx) in enumerate(
        zip(batch["completions"], batch["rewards"], indices, strict=True)
    ):
        if len(completions_list) != len(rewards_list):
            raise ValueError(
                f"Offline GRPO row {idx}: {len(completions_list)} completions but "
                f"{len(rewards_list)} rewards — each completion needs exactly one reward "
                f"(silent zip truncation would train on mispaired advantages and record a "
                f"wrong group_size)."
            )
        # Dropped at tokenization rather than in the loss, which also skips those rows' forwards and holds
        # across every mode, PP's metadata denominators included.
        if drop_degenerate_groups and (len(rewards_list) < 2 or max(rewards_list) == min(rewards_list)):
            continue
        yield position, idx, compute_group_advantages(rewards_list, advantage_method, best_completion_emphasis)


def _append_group(
    columns: dict[str, list],
    idx: int,
    prompt_ids: list[int],
    completion_ids_list: list[list[int]],
    advantages: list[float],
    **shared: Any,
) -> None:
    """One row per completion; ``shared`` are the group's other columns, copied to each row."""
    # Raised here, inside the coordinated map, so every rank aborts: the collator is the one
    # rank that drew the row, and a raise there strands its peers in the next collective.
    if completion_ids_list and not prompt_ids:
        raise ValueError(
            f"Offline GRPO row {idx}: the prompt tokenizes to no tokens, so its completions "
            f"would train against no context. Fix or drop the row."
        )
    for completion_ids, advantage in zip(completion_ids_list, advantages, strict=True):
        columns["prompt_input_ids"].append(prompt_ids)
        columns["completion_input_ids"].append(completion_ids)
        columns["group_id"].append(idx)
        columns["group_size"].append(len(completion_ids_list))
        columns["advantage"].append(advantage)
        for name, value in shared.items():
            columns[name].append(value)


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    prompt = resolve_json_value(row["prompt"])
    completions = [resolve_json_value(completion) for completion in resolve_json_value(row["completions"])]
    reject_image_content(prompt, "offline GRPO field 'prompt'")
    for completion in completions:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        prompt,
        [("completions", completion) for completion in completions],
    )
    return row


def tokenize_offline_grpo_rows(
    batch: dict[str, list],
    indices: list[int],
    *,
    processing_class: Any,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    advantage_method: str,
    best_completion_emphasis: float | str,
    eos_token_ids: frozenset[int] = frozenset(),
    drop_degenerate_groups: bool = False,
    assistant_spans: tuple[list[int], SpanBounds] | None = None,
    image_processor=None,
    template_columns: dict | None = None,
) -> dict[str, list]:
    tokenizer = resolve_tokenizer(processing_class)
    columns = {
        name: [] for name in ("prompt_input_ids", "completion_input_ids", "group_id", "group_size", "advantage")
    }
    if assistant_spans is not None:
        columns[COMPLETION_LOSS_MASK_COLUMN] = []
    if image_processor is not None:
        columns[IMAGE_INPUTS_COLUMN] = []
    for row_i, idx in enumerate(indices):
        prompt, completions_list, rewards_list = (batch[name][row_i] for name in ("prompt", "completions", "rewards"))
        if image_processor is not None:
            prompt = resolve_json_value(prompt)
            completions_list = [resolve_json_value(completion) for completion in resolve_json_value(completions_list)]
        if len(completions_list) != len(rewards_list):
            raise ValueError(
                f"Offline GRPO row {idx}: {len(completions_list)} completions but "
                f"{len(rewards_list)} rewards — each completion needs exactly one reward "
                f"(silent zip truncation would train on mispaired advantages and record a "
                f"wrong group_size)."
            )
        # Dropped at tokenization rather than in the loss, which also skips those rows' forwards and holds
        # across every mode, PP's metadata denominators included.
        if drop_degenerate_groups and (len(rewards_list) < 2 or max(rewards_list) == min(rewards_list)):
            continue
        advantages_list = compute_group_advantages(rewards_list, advantage_method, best_completion_emphasis)

        has_images = image_processor is not None and group_carries_images(prompt, completions_list)
        if has_images:
            template_row = {field: batch[field][row_i] for field in (template_columns or {}).values() if field}
            prompt_ids, completion_rows = tokenize_image_group(
                image_processor,
                prompt,
                completions_list,
                chat_template_kwargs(template_row, interleaved_thinking=False, **(template_columns or {})),
                prompt_cap=max_prompt_length,
                completion_cap=max_completion_length,
                eos_token_ids=eos_token_ids,
                row_index=idx,
            )
        else:
            if image_processor is not None:
                row = render_offline_grpo_row(
                    {name: values[row_i] for name, values in batch.items()}, tokenizer, **(template_columns or {})
                )
                prompt, completions_list = row["prompt"], row["completions"]
            prompt_ids, completion_ids_list = tokenize_prompt_completions(
                prompt,
                completions_list,
                tokenizer,
                max_prompt_length=max_prompt_length,
                # Resolve natural ends first so a cut assistant turn still trains up to the cap.
                max_completion_length=max_completion_length if assistant_spans is None else None,
                truncation_mode="keep_end",
                joint_boundary=False,
                eos_token_ids=eos_token_ids,
            )
            completion_rows = [(ids, None, ()) for ids in completion_ids_list]
        # Raised here, inside the coordinated map, so every rank aborts: the collator is the one
        # rank that drew the row, and a raise there strands its peers in the next collective.
        if completions_list and not prompt_ids:
            raise ValueError(
                f"Offline GRPO row {idx}: the prompt tokenizes to no tokens, so its completions "
                f"would train against no context. Fix or drop the row."
            )
        for (completion_ids, image_inputs, image_ids), advantage in zip(completion_rows, advantages_list, strict=True):
            if assistant_spans is not None:
                marker_ids, bounds = assistant_spans
                starts, ends = resolve_completion_spans(
                    completion_ids, marker_ids, eos_token_ids, include_marker=False, span_bounds=bounds
                )
                if is_bounded_length(max_completion_length):
                    completion_ids = completion_ids[:max_completion_length]
                width = len(completion_ids)
                mask = [False] * width
                for start, end in zip(starts, ends, strict=True):
                    stop = min(end + 1, width)
                    if start < stop:
                        mask[start:stop] = [True] * (stop - start)
                if image_ids:
                    mask = [keep and token not in image_ids for keep, token in zip(mask, completion_ids, strict=True)]
                if not any(mask):
                    raise ValueError(
                        f"Offline GRPO row {idx}: assistant_only_loss found no assistant tokens before the cap. "
                        "Check assistant_message_template, the completion's role markers and max_completion_length."
                    )
                columns[COMPLETION_LOSS_MASK_COLUMN].append(mask)
            if image_processor is not None:
                columns[IMAGE_INPUTS_COLUMN].append(image_inputs)
            columns["prompt_input_ids"].append(prompt_ids)
            columns["completion_input_ids"].append(completion_ids)
            columns["group_id"].append(idx)
            columns["group_size"].append(len(completions_list))
            columns["advantage"].append(advantage)
    return columns


def _image_digest(images: list[Image.Image]) -> str:
    """Over each image's mode, size, pixels and palette, so two groups with the same token ids but other images differ."""
    digest = hashlib.sha256()
    for image in images:
        digest.update(f"{image.mode}:{image.size[0]}x{image.size[1]}:".encode())
        digest.update(image.tobytes())
        # A palette image's bytes are indexes into its palette, so two palettes over the same indexes look alike.
        if (palette := image.getpalette()) is not None:
            digest.update(bytes(palette))
    return digest.hexdigest()


def tokenize_offline_grpo_vlm_rows(
    batch: dict[str, list],
    indices: list[int],
    *,
    processing_class: Any,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    advantage_method: str,
    best_completion_emphasis: float | str,
    eos_token_ids: frozenset[int] = frozenset(),
    drop_degenerate_groups: bool = False,
) -> dict[str, list]:
    """An image run's groups: the prompt expanded by the processor once per group, so the budget counts its image
    tokens. A group whose expanded prompt is over ``max_prompt_length`` is dropped, as cutting it would cut through the
    placeholders. Images may sit only in the prompt, which every completion of the group shares."""
    tokenizer = resolve_tokenizer(processing_class)
    images_column = next((column for column in VLM_RAW_IMAGE_COLUMNS if column in batch), None)
    columns = {name: [] for name in OFFLINE_GRPO_VLM_FEATURES}
    for position, idx, advantages_list in _scored_groups(
        batch,
        indices,
        advantage_method=advantage_method,
        best_completion_emphasis=best_completion_emphasis,
        drop_degenerate_groups=drop_degenerate_groups,
    ):
        history, images = build_vlm_history(
            batch["prompt"][position], batch[images_column][position] if images_column else None
        )
        pixels = [image.pixels for image in images]
        completions = []
        for completion in batch["completions"][position]:
            completion_history, completion_images = extract_conversation_images(completion)
            if completion_images:
                raise ValueError(
                    f"Offline GRPO row {idx}: a completion carries an image. Images belong in the prompt, which every "
                    f"completion of the group shares."
                )
            completions.append(("completions", completion_history))
        prompt_text, completion_texts = render_prompt_completions(
            partial(render_vlm_text, processing_class), history, completions
        )
        prompt_ids = run_vlm_processor(processing_class, [prompt_text], [pixels])["input_ids"][0].tolist()
        if lacks_emitted_bos(prompt_ids, tokenizer):
            prompt_ids = [tokenizer.bos_token_id, *prompt_ids]
        if is_bounded_length(max_prompt_length) and len(prompt_ids) > max_prompt_length:
            continue
        completion_ids_list = tokenize_completions_alone(
            completion_texts, tokenizer, max_completion_length=max_completion_length, eos_token_ids=eos_token_ids
        )
        _append_group(
            columns,
            idx,
            prompt_ids,
            completion_ids_list,
            advantages_list,
            **{
                _IMAGES_COLUMN: encode_conversation_images(images),
                IMAGE_DIGEST_COLUMN: _image_digest(pixels),
                PROMPT_TEXT_COLUMN: prompt_text,
            },
        )
    return columns


def tokenize_offline_splits(
    train_dataset,
    eval_dataset,
    args,
    processing_class,
    model_config,
    generation_config,
    *,
    is_vlm: bool = False,
    image_processor=None,
    template_columns=None,
):
    num_proc = resolve_map_num_proc(args.dataset_num_proc)
    tokenizer = resolve_tokenizer(processing_class)
    eos_token_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    # In fn_kwargs, not closed over: the map fn must stay picklable, and the cache key fingerprints fn_kwargs.
    tokenize_kwargs = {
        "processing_class": processing_class,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "advantage_method": args.advantage_method,
        "best_completion_emphasis": args.best_completion_emphasis,
        "eos_token_ids": eos_token_ids,
        "drop_degenerate_groups": args.drop_degenerate_groups,
    }
    # The image map stores prompt ids its processor expanded, so its pixel bounds key the cache: the processor's own
    # fingerprint covers its tokenizer and template only.
    tokenize_rows, map_kwargs = (
        (
            tokenize_offline_grpo_vlm_rows,
            {
                "features": OFFLINE_GRPO_VLM_FEATURES,
                "cache_key_extras": {"image_processor": processing_class.image_processor.to_json_string()},
                # Read undecoded, each image can be stored as its source file.
                "decode_images": False,
            },
        )
        if is_vlm
        else (tokenize_offline_grpo_rows, {})
    )

    if image_processor is not None:
        tokenize_kwargs.update(image_processor=image_processor, template_columns=template_columns)

    if getattr(args, "assistant_only_loss", False):
        if is_vlm:
            raise ValueError(
                "Offline GRPO assistant_only_loss is not supported with is_vlm=True prompt-image runs."
            )
        marker = args.assistant_message_template
        reject_unusable_response_marker(tokenizer, marker, True, "Offline GRPO assistant_only_loss")
        marker_ids = tokenize_response_template(marker, tokenizer)
        tokenize_kwargs["assistant_spans"] = (
            marker_ids,
            resolve_span_bounds(tokenizer, marker_ids, eos_token_ids, template_owner=image_processor),
        )

    if image_processor is not None:
        map_kwargs = {
            "features": IMAGE_ROW_FEATURES,
            "writer_batch_size": 8,
            "cache_key_extras": {"image_processor": image_processor.image_processor.to_json_string()},
        }

    def tokenize_split(dataset, split: str):
        num_groups_in = len(dataset)
        tokenized = coordinated_map(
            dataset,
            tokenize_rows,
            num_proc=num_proc,
            remove_columns=dataset.column_names,
            desc=f"Tokenizing and expanding {split} dataset",
            batched=True,
            batch_size=1 if image_processor is not None else 32,
            with_indices=True,
            fn_kwargs=tokenize_kwargs,
            **map_kwargs,
        )
        if is_vlm:
            verify_vlm_group_drop(args, tokenized, num_groups_in, split)
        else:
            verify_degenerate_drop(args, tokenized, num_groups_in, split)
        return tokenized

    train_dataset = tokenize_split(train_dataset, "training")
    if eval_dataset is not None:
        eval_dataset = tokenize_split(eval_dataset, "evaluation")
    return train_dataset, eval_dataset


def verify_degenerate_drop(args, dataset, num_groups_in: int, what: str) -> None:
    """Refuse an all-degenerate dataset, which would otherwise surface steps later as an opaque dataloader error and
    reads the same as a mis-scored dataset."""
    if not args.drop_degenerate_groups:
        return
    num_groups_kept = len(set(dataset["group_id"])) if len(dataset) else 0
    if is_global_main_process():
        logger.info(
            f"drop_degenerate_groups: kept {num_groups_kept}/{num_groups_in} {what} groups "
            f"(dropped groups scored all-alike or held < 2 completions)"
        )
    if num_groups_kept == 0:
        raise ValueError(
            f"drop_degenerate_groups removed every {what} group: all groups scored all-alike "
            f"rewards or held fewer than two completions. Such data carries no group-relative "
            f"signal — fix the rewards (or disable drop_degenerate_groups to train on "
            f"zero-advantage rows anyway)."
        )


def verify_vlm_group_drop(args, dataset, num_groups_in: int, what: str) -> None:
    """COLLECTIVE. Log the groups an image run's map dropped, and refuse on every rank a split it emptied on any: a
    presharded corpus counts per rank."""
    reasons = [f"a prompt over max_prompt_length={args.max_prompt_length} once its images expand"]
    if args.drop_degenerate_groups:
        reasons.append("rewards all alike or fewer than two completions")
    num_groups_kept = len(set(dataset["group_id"])) if len(dataset) else 0
    if is_global_main_process():
        logger.info(f"Kept {num_groups_kept}/{num_groups_in} {what} groups (dropped: {'; '.join(reasons)})")
    reject_across_ranks(
        f"Every {what} group was dropped at tokenization on at least one rank ({'; '.join(reasons)}). Raise "
        f"max_prompt_length, lower max_pixels, or fix the rewards."
        if num_groups_in and not num_groups_kept
        else None,
        f"Tokenizing the {what} split",
        ValueError,
    )
