"""Rank short framings with the locally cached, CPU-only MELD detector."""

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from huggingface_hub import snapshot_download

from .framing_drafts import MeldRank

# MELD by odeveloper (MIT); the snapshot includes the code used by its scorer.
_REVISION = "71d48f8e8be43885f86553565537ed015bff480a"


class Meld:
    def __init__(self):
        model_dir = snapshot_download("odeveloper/meld", revision=_REVISION, local_files_only=True)
        spec = spec_from_file_location("_release_meld", Path(model_dir) / "meld.py")
        if spec is None or spec.loader is None:
            raise ValueError("The cached MELD snapshot has no scorer")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        self.scorer = module.Scorer(model_dir, device="cpu")
        self._cached_rank = lru_cache(maxsize=128)(self._rank)
        self._lock = Lock()

    def rank(self, text: str) -> MeldRank:
        with self._lock:
            return self._cached_rank(text)

    @torch.inference_mode()
    def embed(self, text: str) -> np.ndarray:
        """Mean-pool the encoder's non-special tokens and return a unit vector."""
        with self._lock:
            inputs = self.scorer.tok(text, return_tensors="pt", truncation=True, max_length=512)
            hidden = self.scorer.model.backbone(**inputs).last_hidden_state[0, 1:-1].float().mean(dim=0)
        norm = hidden.norm()
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError("MELD encoder returned an invalid framing vector")
        return (hidden / norm).numpy()

    @torch.inference_mode()
    def _rank(self, text: str) -> MeldRank:
        result = self.scorer.score(text, batch_size=1)
        return MeldRank(result["score"], result["flagged"])
