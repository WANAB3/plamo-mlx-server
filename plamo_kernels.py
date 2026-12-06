# Portions of the Metal kernels in this file are adapted and extended from
# mlx-lm (`mlx_lm/models/plamo3.py`), Copyright © 2026 Apple Inc., MIT License.
# See LICENSE for the full third-party license text.

"""Batched fused Metal kernels for mlx_lm.models.plamo3.

Extends upstream mlx-lm's B=L=1 plamo3 fused kernels (`plamo3_qk_norm_rope` and
`plamo3_residual_norm`) to arbitrary (B, L) and vector offsets (B,), and adds
inter-layer + final-norm fusion in Plamo3Model.__call__ (fusing post_mlp_norm +
residual + next pre_mixer_norm / final norm, cutting 48 Metal launches/step on 2B
and 32/step on 0.8B).
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention


def _make_qk_norm_rope_batched_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="plamo3_qk_norm_rope_batched",
        input_names=["qkv", "qw", "kw", "freqs", "offsets", "seq_len", "eps", "mscale", "base"],
        output_names=["q", "k"],
        source="""
            uint lane = thread_index_in_simdgroup;
            uint head = threadgroup_position_in_grid.x;
            uint bl = threadgroup_position_in_grid.y;
            uint L = uint(seq_len);
            uint b = bl / L;
            uint l = bl % L;
            uint start = bl * QKV_DIM + head * 128;

            float sum = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                float x = float(qkv[start + lane * 4 + i]);
                sum += x * x;
            }
            float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + eps);
            float pos = float(offsets[b] + int(l));

            for (uint i = 0; i < 2; ++i) {
                uint d = lane + i * 32;
                T w1 = head < NQ ? qw[d] : kw[d];
                T w2 = head < NQ ? qw[d + 64] : kw[d + 64];
                T x1 = T(float(qkv[start + d]) * inv) * w1;
                T x2 = T(float(qkv[start + d + 64]) * inv) * w2;
                x1 = T(x1 * T(mscale));
                x2 = T(x2 * T(mscale));
                float freq = YARN ? 1.0f / freqs[d]
                                  : metal::exp2(-float(d) / 64.0f * base);
                float angle = pos * freq;
                float co = metal::fast::cos(angle);
                float si = metal::fast::sin(angle);
                T y1 = T(float(x1) * co - float(x2) * si);
                T y2 = T(float(x1) * si + float(x2) * co);
                if (head < NQ) {
                    uint q_idx = ((b * NQ + head) * L + l) * 128;
                    q[q_idx + d] = y1;
                    q[q_idx + d + 64] = y2;
                } else {
                    uint k_idx = ((b * NK + (head - NQ)) * L + l) * 128;
                    k[k_idx + d] = y1;
                    k[k_idx + d + 64] = y2;
                }
            }
        """,
    )


def _make_residual_norm_batched_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="plamo3_residual_norm_batched",
        input_names=["x", "residual", "post", "pre", "eps"],
        output_names=["h", "normalized"],
        source="""
            uint lane = thread_index_in_simdgroup;
            uint group = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.y;
            uint base = row * D;
            uint start = thread_position_in_threadgroup.x * 4;
            threadgroup float sums[32];
            threadgroup float inv;
            float values[4];
            for (uint i = 0; i < 4; ++i) values[i] = float(x[base + start + i]);
            for (uint pass = 0; pass < 2; ++pass) {
                float sum = 0.0f;
                for (uint i = 0; i < 4; ++i) sum += values[i] * values[i];
                sum = simd_sum(sum);
                if (group == 0) sums[lane] = 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0) sums[group] = sum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (group == 0) {
                    sum = simd_sum(sums[lane]);
                    if (lane == 0) inv = metal::precise::rsqrt(sum / D + eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = 0; i < 4; ++i) {
                    uint d = start + i;
                    T value = T(values[i] * inv);
                    if (pass == 0) {
                        T scaled = value * post[d];
                        T added = residual[base + d] + scaled;
                        h[base + d] = added;
                        values[i] = float(added);
                    } else {
                        normalized[base + d] = value * pre[d];
                    }
                }
            }
        """,
    )


_qk_norm_rope_batched_kernel = _make_qk_norm_rope_batched_kernel()
_residual_norm_batched_kernel = _make_residual_norm_batched_kernel()
_installed = False


def install_plamo3_batched_kernels() -> bool:
    """Monkey-patch mlx_lm.models.plamo3 to use batched fused Metal kernels."""
    global _installed
    if _installed:
        return True
    if _qk_norm_rope_batched_kernel is None or _residual_norm_batched_kernel is None:
        return False

    import mlx_lm.models.plamo3 as p3

    orig_qk_kernel = p3._qk_norm_rope_kernel
    orig_res_kernel = p3._residual_norm_kernel

    def _attention_call(
        self,
        hidden_states: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, L, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states)
        offset = cache.offset if cache is not None else 0

        can_fuse = (
            not self.training
            and self.qk_dim == 128
            and mx.default_device() == mx.gpu
            and qkv.dtype == self.q_norm.weight.dtype == self.k_norm.weight.dtype
        )

        if can_fuse and B == 1 and L == 1 and isinstance(offset, int) and orig_qk_kernel is not None:
            queries, keys = orig_qk_kernel(
                inputs=[
                    qkv,
                    self.q_norm.scale,
                    self.k_norm.scale,
                    self._rope_freqs,
                    mx.array(offset),
                    self._norm_eps,
                    self._rope_mscale,
                    self._rope_base,
                ],
                template=[
                    ("T", qkv.dtype),
                    ("NQ", self.q_num_heads),
                    ("YARN", self._yarn),
                ],
                grid=(32 * (self.q_num_heads + self.k_num_heads), 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[
                    (B, self.q_num_heads, L, self.qk_dim),
                    (B, self.k_num_heads, L, self.qk_dim),
                ],
                output_dtypes=[qkv.dtype, qkv.dtype],
            )
            values = qkv[..., self.q_proj_dim + self.k_proj_dim :]
        elif can_fuse:
            if isinstance(offset, int):
                offsets = mx.full((B,), offset, dtype=mx.int32)
            else:
                offsets = offset.astype(mx.int32)
                if offsets.ndim == 0:
                    offsets = mx.broadcast_to(offsets, (B,))
            qkv_dim = self.q_proj_dim + self.k_proj_dim + self.v_proj_dim
            queries, keys = _qk_norm_rope_batched_kernel(
                inputs=[
                    qkv,
                    self.q_norm.scale,
                    self.k_norm.scale,
                    self._rope_freqs,
                    offsets,
                    mx.array(L, dtype=mx.int32),
                    self._norm_eps,
                    self._rope_mscale,
                    self._rope_base,
                ],
                template=[
                    ("T", qkv.dtype),
                    ("NQ", self.q_num_heads),
                    ("NK", self.k_num_heads),
                    ("QKV_DIM", qkv_dim),
                    ("YARN", self._yarn),
                ],
                grid=(32 * (self.q_num_heads + self.k_num_heads), B * L, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[
                    (B, self.q_num_heads, L, self.qk_dim),
                    (B, self.k_num_heads, L, self.qk_dim),
                ],
                output_dtypes=[qkv.dtype, qkv.dtype],
            )
            values = qkv[..., self.q_proj_dim + self.k_proj_dim :]
        else:
            queries, keys, values = mx.split(
                qkv,
                [self.q_proj_dim, self.q_proj_dim + self.k_proj_dim],
                axis=-1,
            )
            queries = queries.reshape(B, L, self.q_num_heads, self.qk_dim).transpose(0, 2, 1, 3)
            keys = keys.reshape(B, L, self.k_num_heads, self.qk_dim).transpose(0, 2, 1, 3)
            queries = self.rope(self.q_norm(queries), offset=offset)
            keys = self.rope(self.k_norm(keys), offset=offset)

        values = values.reshape(B, L, self.v_num_heads, self.v_dim).transpose(0, 2, 1, 3)
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache=cache,
            scale=self.scale,
            mask=mask,
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, self.q_num_heads * self.v_dim)
        return self.o_proj(output)

    def _decoder_layer_call(
        self,
        hidden_states: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        residual = hidden_states
        hidden_states = self.pre_mixer_norm(hidden_states)
        hidden_states_sa = self.mixer(hidden_states, mask=mask, cache=cache)
        B, L, _ = residual.shape
        can_fuse = (
            not self.training
            and self.hidden_size % 128 == 0
            and self.hidden_size <= 4096
            and mx.default_device() == mx.gpu
            and hidden_states_sa.dtype
            == residual.dtype
            == self.post_mixer_norm.weight.dtype
            == self.pre_mlp_norm.weight.dtype
        )
        if can_fuse and B == 1 and L == 1 and orig_res_kernel is not None:
            residual, hidden_states = orig_res_kernel(
                inputs=[
                    hidden_states_sa,
                    residual,
                    self.post_mixer_norm.scale,
                    self.pre_mlp_norm.scale,
                    self._norm_eps,
                ],
                template=[("T", residual.dtype), ("D", self.hidden_size)],
                grid=(self.hidden_size // 4, 1, 1),
                threadgroup=(self.hidden_size // 4, 1, 1),
                output_shapes=[residual.shape, residual.shape],
                output_dtypes=[residual.dtype, residual.dtype],
            )
        elif can_fuse:
            residual, hidden_states = _residual_norm_batched_kernel(
                inputs=[
                    hidden_states_sa,
                    residual,
                    self.post_mixer_norm.scale,
                    self.pre_mlp_norm.scale,
                    self._norm_eps,
                ],
                template=[("T", residual.dtype), ("D", self.hidden_size)],
                grid=(self.hidden_size // 4, B * L, 1),
                threadgroup=(self.hidden_size // 4, 1, 1),
                output_shapes=[residual.shape, residual.shape],
                output_dtypes=[residual.dtype, residual.dtype],
            )
        else:
            residual = residual + self.post_mixer_norm(hidden_states_sa)
            hidden_states = self.pre_mlp_norm(residual)
        hidden_states_mlp = self.mlp(hidden_states)
        return residual + self.post_mlp_norm(hidden_states_mlp)

    def _model_call(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        input_embeddings: Optional[mx.array] = None,
        return_residual: bool = False,
    ):
        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_tokens(inputs)
            if self.config.scale_embedding:
                h = h * self.config.hidden_size**0.5

        decoder = self.layers
        layers = decoder.layers
        n = len(layers)
        hidden_size = self.config.hidden_size
        can_fuse = (
            not self.training
            and n > 0
            and hidden_size % 128 == 0
            and hidden_size <= 4096
            and mx.default_device() == mx.gpu
            and h.dtype == self.norm.weight.dtype == layers[0].post_mixer_norm.weight.dtype
        )
        if not can_fuse:
            h = decoder(h, cache)
            normed = self.norm(h)
            return (normed, h) if return_residual else normed

        if cache is None:
            cache = [None] * n

        full_mask = create_attention_mask(h, cache[decoder.full_idx])
        sliding_window_mask = None
        if decoder.swa_idx is not None:
            sliding_window_mask = create_attention_mask(
                h,
                cache[decoder.swa_idx],
                window_size=decoder.window_size,
            )

        B, L, _ = h.shape
        use_single = B == 1 and L == 1 and orig_res_kernel is not None
        res_kernel = orig_res_kernel if use_single else _residual_norm_batched_kernel
        grid = (hidden_size // 4, 1, 1) if use_single else (hidden_size // 4, B * L, 1)
        tg = (hidden_size // 4, 1, 1)
        tpl = [("T", h.dtype), ("D", hidden_size)]
        out_shapes = [h.shape, h.shape]
        out_dtypes = [h.dtype, h.dtype]

        residual = h
        normed = layers[0].pre_mixer_norm(residual)
        for idx, (layer, c) in enumerate(zip(layers, cache)):
            mask = full_mask if layer.full_attn else sliding_window_mask
            sa = layer.mixer(normed, mask=mask, cache=c)
            residual, normed = res_kernel(
                inputs=[
                    sa,
                    residual,
                    layer.post_mixer_norm.scale,
                    layer.pre_mlp_norm.scale,
                    layer._norm_eps,
                ],
                template=tpl,
                grid=grid,
                threadgroup=tg,
                output_shapes=out_shapes,
                output_dtypes=out_dtypes,
            )
            mlp_out = layer.mlp(normed)
            next_norm = layers[idx + 1].pre_mixer_norm if idx + 1 < n else self.norm
            residual, normed = res_kernel(
                inputs=[
                    mlp_out,
                    residual,
                    layer.post_mlp_norm.scale,
                    next_norm.scale,
                    layer._norm_eps,
                ],
                template=tpl,
                grid=grid,
                threadgroup=tg,
                output_shapes=out_shapes,
                output_dtypes=out_dtypes,
            )
        return (normed, residual) if return_residual else normed

    p3.Attention.__call__ = _attention_call
    p3.Plamo3DecoderLayer.__call__ = _decoder_layer_call
    p3.Plamo3Model.__call__ = _model_call
    _installed = True
    return True
