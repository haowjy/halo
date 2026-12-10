"""HTTP adapter sync and log-prob rescoring for the Halo Transformers rollout server."""

from typing import Any, NoReturn

import torch

from halo.models.moe.family_specs import INKLING2_ATTENTION_LINEARS
from halo.weight_sync.clients.base import (
    GENERATION_PROBE_TIMEOUT_S,
    HTTP_PROBE_TIMEOUT_S,
    RESCORE_TIMEOUT_S,
    RUNTIME_ADAPTER_ROUTES_FACT,
    ServedBase,
    ServerFlags,
    WeightSyncClientBase,
    pick_launch_facts,
)
from halo.weight_sync.clients.server_calls import AsyncCall
from halo.weight_sync.staging import PackedChunkStager, StagedChunk
from halo.weight_sync.transport.rendezvous import RendezvousListener


class TransformersWeightSyncClient(WeightSyncClientBase):
    BACKEND_KEY = "transformers"
    BACKEND_NAME = "Transformers"
    ENGINE_RELEASE = "Halo's Transformers rollout server"
    IMAGE_REMEDY = "Run python -m scripts.inference.transformers_rollout_server in the Halo training image."
    CONTEXT_WINDOW_FLAG = "--max-model-len"
    REASONING_PARSER_FLAG = "--reasoning-parser inkling"
    TOOL_PARSER_FLAG = "--tool-call-parser inkling"
    CHAT_TEMPLATE_FLAG = "--model with the trainer's checkpoint and chat template"
    ADAPTER_SYNC_REFUSAL = "the Transformers rollout server only serves Inkling-2-Mini attention LoRA"
    ADAPTER_SERVABLE_MODULES = INKLING2_ATTENTION_LINEARS
    ADAPTER_NEEDS_DIRECTORY = True
    ADAPTER_DIRECTORY_LOAD_ROUTE = "/v1/load_lora_adapter"
    ADAPTER_UNLOAD_ROUTE = "/v1/unload_lora_adapter"
    ADAPTER_LOADED_LIMIT_FLAG = "--max-cpu-loras"
    ADAPTER_FLAGS_REMEDY = "Set --max-lora-rank and --max-cpu-loras to hold the run's adapters"
    # Foreign adapters occupy slots in the loaded registry too.
    ADAPTER_LIMIT_UNLOADS_LISTED = True
    REPORTS_INSTANCE_ID = True
    LAUNCH_FACTS = {
        "enable_lora": ("enable_lora",),
        "max_lora_rank": ("max_lora_rank",),
        "max_loaded_loras": ("max_cpu_loras",),
        "max_loras": ("max_loras",),
        RUNTIME_ADAPTER_ROUTES_FACT: ("runtime_lora_updating",),
    }
    MODEL_RANK_FACTS = ()
    CHUNK_STAGER = PackedChunkStager

    @classmethod
    def adapter_request_model(cls, base_model: str, adapter: str) -> str:
        return adapter

    @classmethod
    def is_adapter_missing(cls, error: str, adapter: str) -> bool:
        return f"Unknown model {adapter!r}." in error

    def served_base(self) -> ServedBase:
        info = self._read_server_info()
        return ServedBase(model_id=info["served_model_name"], path=info["model_path"].rstrip("/"), revision=None)

    def read_server_flags(self) -> ServerFlags:
        info = self._read_server_info()
        return ServerFlags(
            toolkit_image=info.get("backend") == self.BACKEND_KEY,
            tool_call_parser=self._enabled_parser(info, "tool_call_parser"),
            reasoning_parser=self._enabled_parser(info, "reasoning_parser"),
            strict_tool_calling=False,
            captures_routing=False,
            dtype=info.get("dtype"),
            instance_id=info.get("instance_id"),
            extras=pick_launch_facts(info, self.LAUNCH_FACTS),
        )

    def probe_generation(self) -> None:
        if not self.read_server_flags().toolkit_image:
            raise ValueError(
                f"Rollout server {self.base_url} does not report backend='transformers' on /server_info. "
                f"{self.IMAGE_REMEDY}"
            )
        self.request(
            "POST",
            "/v1/completions",
            retry=False,
            timeout=GENERATION_PROBE_TIMEOUT_S,
            json={"model": self.served_model_id(), "prompt": "ping", "max_tokens": 1, "temperature": 0.0},
        )

    def score_completion_logprobs(
        self, prompt_ids: list[int], completion_ids: list[int], timeout: float = RESCORE_TIMEOUT_S
    ) -> list[float]:
        if not prompt_ids:
            raise ValueError("Prompt log-prob rescoring needs at least one prompt token.")
        adapter = self.adapter_source() if self.adapter_source is not None else None
        tokens = prompt_ids + completion_ids
        response = self.request(
            "POST",
            "/v1/completions",
            retry=True,
            timeout=timeout,
            json={
                "model": adapter or self.served_model_id(),
                "prompt": tokens,
                "prompt_logprobs": 0,
                "max_tokens": 1,
                "temperature": 0.0,
            },
        )
        entries = response.json()["choices"][0]["prompt_logprobs"]
        if not isinstance(entries, list) or len(entries) != len(tokens):
            raise ValueError(f"{self.BACKEND_NAME} did not return prompt log-probs for {len(tokens)} tokens.")
        return [
            float(entry[str(token)]["logprob"])
            for token, entry in zip(completion_ids, entries[len(prompt_ids) :], strict=True)
        ]

    def read_engine_layout(self, *, require: bool) -> NoReturn:
        self.verify_transport()

    def request_engine_join(
        self, master_address: str, port: int, world_size: int, rank_offset: int, group_name: str | None
    ) -> NoReturn:
        self.verify_transport()

    def prepare_local_formation(self, master_address: str, listener: RendezvousListener, world_size: int) -> NoReturn:
        self.verify_transport()

    def verify_transport(self) -> NoReturn:
        raise ValueError(
            "rollout_backend='transformers' does not support full-weight NCCL push; "
            "set rollout_adapter_sync: true and rollout_adapter_dir to a shared directory for Inkling-2-Mini LoRA."
        )

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> NoReturn:
        self.verify_transport()

    def open_engine_update(self) -> NoReturn:
        self.verify_transport()

    def prepare_chunk_send(self, chunk: list[tuple[str, torch.Tensor]]) -> NoReturn:
        self.verify_transport()

    def declare_chunk(self, chunk: list[tuple[str, torch.Tensor]], final: bool) -> NoReturn:
        self.verify_transport()

    def send_staged(self, staged: StagedChunk) -> NoReturn:
        self.verify_transport()

    def destroy_remote_group(self) -> None:
        """No remote group is formed."""

    def abort_transport(self) -> None:
        """No local group is formed."""

    def _release_transport(self, *, at_exit: bool, peer_gone: bool = False) -> None:
        """No transport to release."""

    def _reset_transport_state(self) -> None:
        """No transport state to reset."""

    def _fail_chunk(self, error: Exception, declared: AsyncCall) -> NoReturn:
        raise error

    def _read_server_info(self) -> dict[str, Any]:
        return self.request("GET", "/server_info", retry=False, timeout=HTTP_PROBE_TIMEOUT_S).json()

    @staticmethod
    def _enabled_parser(info: dict[str, Any], name: str) -> str:
        parser = info.get(name)
        return "inkling" if parser == "inkling" else ""
