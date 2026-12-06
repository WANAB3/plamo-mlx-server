"""DeepSeek-V3-style Multi-Token Prediction (MTP) drafter in native MLX for PLaMo 3 Translate 0.8B.

Loads QAT-trained int4 group-128 MTP modules (converted from
nilpe0555/PLaMo-3-Translate-0.8B-MTP-drafter-GPU) and shares the frozen target's
embedding table, final RMSNorm, and (optionally vocab-screened) quantized lm_head.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import mlx_lm.models.plamo3 as p3
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache


class MTPModule(nn.Module):
    def __init__(self, cfg: p3.ModelArgs, layer_idx: int = 15) -> None:
        super().__init__()
        self.norm_h = p3.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, offset=1.0)
        self.norm_e = p3.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, offset=1.0)
        self.proj = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.block = p3.Plamo3DecoderLayer(cfg, layer_idx=layer_idx)

    def __call__(
        self,
        h_prev: mx.array,
        e: mx.array,
        cache: Optional[KVCache] = None,
    ) -> mx.array:
        x = self.proj(mx.concatenate([self.norm_h(h_prev), self.norm_e(e)], axis=-1))
        mask = create_attention_mask(x, cache)
        return self.block(x, mask=mask, cache=cache)


class ScreenedLMHead:
    """Reduced-vocabulary draft head sliced directly from the quantized target lm_head."""

    def __init__(self, target_lm_head: nn.Module, vocab_npy: Optional[Path] = None) -> None:
        self._full_head = target_lm_head
        self.ids: Optional[mx.array] = None
        self.w = None
        self.scales = None
        self.biases = None
        self.group_size = getattr(target_lm_head, "group_size", 128)
        self.bits = getattr(target_lm_head, "bits", 4)
        self.mode = getattr(target_lm_head, "mode", "affine")

        if vocab_npy is not None and isinstance(target_lm_head, nn.QuantizedLinear):
            raw_ids = np.load(str(vocab_npy)).tolist()
            ids_sorted = sorted(set(int(i) for i in raw_ids) | {1, 16})
            ids_arr = mx.array(ids_sorted, dtype=mx.uint32)
            self.ids = ids_arr
            self.w = mx.contiguous(target_lm_head.weight[ids_arr])
            self.scales = mx.contiguous(target_lm_head.scales[ids_arr])
            self.biases = (
                mx.contiguous(target_lm_head.biases[ids_arr])
                if getattr(target_lm_head, "biases", None) is not None
                else None
            )
            mx.eval(self.ids, self.w, self.scales)
            if self.biases is not None:
                mx.eval(self.biases)

    @property
    def vocab_size(self) -> int:
        if self.ids is not None:
            return int(self.ids.shape[0])
        return int(self._full_head.weight.shape[0])

    def argmax_token(self, z: mx.array) -> mx.array:
        """Given post-final-norm hidden state z [1, 1, H], return argmax token id [1, 1] uint32."""
        if self.ids is not None:
            logits = mx.quantized_matmul(
                z,
                self.w,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
            idx = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            return self.ids[idx]
        logits = self._full_head(z)
        return mx.argmax(logits[:, -1, :], axis=-1, keepdims=True).astype(mx.uint32)


class MTPDrafter(nn.Module):
    def __init__(self, cfg: p3.ModelArgs, depth: int = 3, layer_idx: int = 15) -> None:
        super().__init__()
        self.depth = depth
        self.mods = [MTPModule(cfg, layer_idx=layer_idx) for _ in range(depth)]

    def make_cache(self) -> list[KVCache]:
        return [KVCache() for _ in range(self.depth)]


def load_mtp_drafter(
    target_model: p3.Model,
    mtp_dir: Path,
    vocab_file: Optional[str] = "vocab-lang-ja-16384.npy",
    depth: int = 3,
) -> tuple[MTPDrafter, ScreenedLMHead]:
    """Load quantized MLX MTPDrafter and build ScreenedLMHead from target_model."""
    drafter = MTPDrafter(target_model.config, depth=depth, layer_idx=15)
    nn.quantize(
        drafter,
        group_size=128,
        bits=4,
        mode="affine",
        class_predicate=lambda _, m: isinstance(m, nn.Linear),
    )

    weights = mx.load(str(mtp_dir / "model.safetensors"))
    if depth < 3:
        prefixes = tuple(f"mods.{k}." for k in range(depth))
        weights = {k: v for k, v in weights.items() if k.startswith(prefixes)}
    drafter.load_weights(list(weights.items()), strict=True)
    mx.eval(drafter.parameters())

    vocab_path = (mtp_dir / vocab_file) if vocab_file else None
    screened = ScreenedLMHead(target_model.lm_head, vocab_npy=vocab_path)
    return drafter, screened
