#!/usr/bin/env python3
"""Ultra-fast hybrid MLX inference server (v3) for PLaMo 3 Translate on Apple Silicon.

Features:
  - Batched fused Metal kernels + inter-layer/final-norm fusion + zero-overhead residual tap (plamo_kernels.py)
  - v3 default mode (`--mode mtp`): PLaMo-3-Translate-0.8B (q4_g128) + DeepSeek-V3 MTP-D3 drafter
    (qat-int4g128 in native MLX 4-bit g128) + vocab-full-49152 screened draft lm_head + pinned 36-tok prefix cache
  - Legacy rollback mode (`--mode spec2b`): PLaMo-3-Translate-2B (oQ3e) + 0.8B draft speculative decoding
  - Lean custom greedy batched decoder for multi-request bursts (pinned prefix cache merge,
    last-1 lm_head prefill, async_eval GPU/CPU pipelining, zero logsumexp / clear_cache,
    dynamic active-row cache filter); BatchGenerator fallback for temperature > 0
  - OpenAI /v1/completions API (SSE streaming + JSON), /v1/models, /health, /unload
  - 256 MB MLX allocator cache cap + automatic idle unload after 600s with transparent reload
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

# Ensure local server modules are importable before mlx_lm loads.
SERVER_DIR = Path(__file__).resolve().parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import mlx.core as mx
import plamo_kernels

plamo_kernels.install_plamo3_batched_kernels()

from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler
from mtp_drafter import load_mtp_drafter

MODEL_ALIAS = "plamo-3-translate-2b"
MODELS_ROOT = Path(
    os.environ.get(
        "PLAMO_MODELS_DIR",
        str(Path.home() / ".local/share/plamo-translate/models"),
    )
)
TARGET_2B_DIR = MODELS_ROOT / "plamo-3-translate-2b"
TARGET_08B_DIR = MODELS_ROOT / "plamo-3-translate-0.8b-draft"
MTP_DIR = MODELS_ROOT / "plamo-3-translate-0.8b-mtp-d3"
TARGET_DIR = TARGET_2B_DIR
DRAFT_DIR = TARGET_08B_DIR

# Shared fixed prefix used by thinking-ja's plamo-3-translate preset.
DEFAULT_PFML_PREFIX = (
    "<|plamo:tag|>dataset<|plamo:msg|>translation"
    "<|plamo:tag|>context<|plamo:msg|>Internal reasoning notes of an AI coding assistant "
    "working in a software repository. Code identifiers, commands and file paths stay as written."
    "<|plamo:tag|>input<|plamo:msg|>"
)


class StopWordBuffer:
    """Streaming stop-word detector that holds back only the shortest possible partial prefix."""

    def __init__(self, stop_words: list[str]) -> None:
        self.stop_words = [s for s in stop_words if s]
        self.pending = ""
        self.stopped = False

    def feed(self, piece: str) -> tuple[str, bool]:
        if self.stopped or not piece:
            return "", self.stopped
        if not self.stop_words:
            return piece, False
        buf = self.pending + piece
        # Check for earliest full stop-word occurrence.
        earliest = None
        for sw in self.stop_words:
            idx = buf.find(sw)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest = idx
        if earliest is not None:
            self.stopped = True
            self.pending = ""
            return buf[:earliest], True
        # Hold back only a trailing suffix that matches a proper prefix of any stop word.
        hold = 0
        for sw in self.stop_words:
            max_check = min(len(sw) - 1, len(buf))
            for k in range(max_check, 0, -1):
                if buf.endswith(sw[:k]):
                    if k > hold:
                        hold = k
                    break
        if hold > 0:
            emit = buf[:-hold]
            self.pending = buf[-hold:]
            return emit, False
        self.pending = ""
        return buf, False

    def flush(self) -> str:
        if self.stopped:
            self.pending = ""
            return ""
        out = self.pending
        self.pending = ""
        return out


@dataclass
class CompletionJob:
    req_id: str
    prompt: str
    model: str
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    stop_words: list[str]
    stream: bool
    out_queue: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class PlamoEngine:
    def __init__(
        self,
        mode: str = "mtp",
        model_alias: str = MODEL_ALIAS,
        target_path: Optional[Path] = None,
        draft_path: Path = DRAFT_DIR,
        mtp_path: Path = MTP_DIR,
        mtp_vocab: Optional[str] = "vocab-full-49152.npy",
        mtp_depth: int = 3,
        num_draft_tokens: int = 5,
        idle_timeout_s: float = 600.0,
        coalesce_ms: float = 4.0,
        preload: bool = True,
    ) -> None:
        self.mode = mode
        self.model_alias = model_alias
        if target_path is None:
            self.target_path = TARGET_08B_DIR if mode == "mtp" else TARGET_2B_DIR
        else:
            self.target_path = target_path
        self.draft_path = draft_path
        self.mtp_path = mtp_path
        self.mtp_vocab = None if (not mtp_vocab or mtp_vocab.lower() == "none") else mtp_vocab
        self.mtp_depth = mtp_depth
        self.num_draft_tokens = num_draft_tokens
        self.idle_timeout_s = idle_timeout_s
        self.coalesce_s = coalesce_ms / 1000.0
        self._preload = preload

        self.target = None
        self.draft = None
        self.mtp = None
        self.screen_head = None
        self.tokenizer = None
        self.eos_ids: set[int] = {1, 16}
        self.prefix_ids: list[int] = []
        self.target_prefix_cache = None
        self.draft_prefix_cache = None
        self.mtp_prefix_cache = None
        self.h0_prefix_tail = None
        self.prefix_tail_toks: list[int] = []
        self._wired_active = False

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: list[CompletionJob] = []
        self._active = False
        self._unload_requested = False
        self._unload_done = threading.Event()
        self._ready = threading.Event()
        self._shutdown = False
        self._last_activity = time.monotonic()

        self._worker = threading.Thread(target=self._worker_loop, name="plamo-gpu-worker", daemon=True)
        self._watchdog = threading.Thread(target=self._watchdog_loop, name="plamo-idle-watchdog", daemon=True)
        self._worker.start()
        self._watchdog.start()

    @property
    def is_loaded(self) -> bool:
        return self.target is not None

    def _ensure_loaded_unlocked(self) -> None:
        if self.target is not None:
            return
        t0 = time.perf_counter()
        max_rec = mx.device_info()["max_recommended_working_set_size"]
        mx.set_wired_limit(max_rec)
        mx.set_cache_limit(256 * 1024 * 1024)
        self._wired_active = True

        self.target, self.tokenizer = load(
            str(self.target_path),
            trust_remote_code=True,
            tokenizer_config={"trust_remote_code": True},
        )
        self.eos_ids = set(self.tokenizer.eos_token_ids) | {1, 16}
        self.prefix_ids = self.tokenizer.encode(DEFAULT_PFML_PREFIX)

        if self.mode == "mtp" and self.mtp_path.exists():
            self.draft = None
            self.draft_prefix_cache = None
            self.mtp, self.screen_head = load_mtp_drafter(
                self.target,
                self.mtp_path,
                vocab_file=self.mtp_vocab,
                depth=self.mtp_depth,
            )
            self.target_prefix_cache, h0_prefix = self._build_prefix_cache_with_residual(
                self.target, self.prefix_ids
            )
            D = self.mtp_depth
            S = len(self.prefix_ids)
            m_pref = self.mtp.make_cache()
            emb = self.target.model.embed_tokens
            h_p = h0_prefix[:, : S - D, :]
            for k in range(D):
                tok_k = mx.array([self.prefix_ids[k + 1 : S - D + k + 1]], dtype=mx.uint32)
                h_p = self.mtp.mods[k](h_p, emb(tok_k), cache=m_pref[k])
            self.h0_prefix_tail = mx.contiguous(h0_prefix[:, S - D : S, :])
            self.prefix_tail_toks = self.prefix_ids[S - D : S]
            mx.eval([c.state for c in m_pref], self.h0_prefix_tail)
            self.mtp_prefix_cache = m_pref
            dt = time.perf_counter() - t0
            print(
                f"[plamo-mlx] Loaded 0.8B + MTP-D{D} (V={self.screen_head.vocab_size}) + {S}-tok prefix cache in {dt:.2f}s",
                flush=True,
            )
        else:
            self.mtp = None
            self.screen_head = None
            self.mtp_prefix_cache = None
            self.h0_prefix_tail = None
            self.prefix_tail_toks = []
            if self.draft_path.exists():
                self.draft, _ = load(
                    str(self.draft_path),
                    trust_remote_code=True,
                    tokenizer_config={"trust_remote_code": True},
                )
            else:
                self.draft = None

            self.target_prefix_cache = self._build_prefix_cache(self.target, self.prefix_ids)
            self.draft_prefix_cache = (
                self._build_prefix_cache(self.draft, self.prefix_ids) if self.draft is not None else None
            )
            dt = time.perf_counter() - t0
            print(
                f"[plamo-mlx] Loaded 2B + 0.8B draft + {len(self.prefix_ids)}-tok prefix cache in {dt:.2f}s",
                flush=True,
            )

    def _build_prefix_cache(self, model, prefix_ids: list[int]):
        c = make_prompt_cache(model)
        _ = model.model(mx.array([prefix_ids], dtype=mx.uint32), cache=c)
        mx.eval([x.state for x in c])
        return c

    def _build_prefix_cache_with_residual(self, model, prefix_ids: list[int]):
        c = make_prompt_cache(model)
        _, h0 = model.model(mx.array([prefix_ids], dtype=mx.uint32), cache=c, return_residual=True)
        mx.eval([x.state for x in c], h0)
        return c, h0

    def _clone_cache(self, model, template):
        out = make_prompt_cache(model)
        for dst, src in zip(out, template):
            dst.keys = mx.array(src.keys)
            dst.values = mx.array(src.values)
            dst.offset = src.offset
            if hasattr(src, "_idx"):
                dst._idx = src._idx
        return out

    def _clone_cache_list(self, template, make_fn):
        out = make_fn()
        for dst, src in zip(out, template):
            dst.keys = mx.array(src.keys)
            dst.values = mx.array(src.values)
            dst.offset = src.offset
            if hasattr(src, "_idx"):
                dst._idx = src._idx
        return out

    def unload(self) -> None:
        self._unload_done.clear()
        with self._cv:
            self._unload_requested = True
            self._cv.notify_all()
        self._unload_done.wait(timeout=30.0)

    def _unload_unlocked(self) -> None:
        if self.target is None and self.draft is None and self.mtp is None:
            return
        self.target = None
        self.draft = None
        self.mtp = None
        self.screen_head = None
        self.target_prefix_cache = None
        self.draft_prefix_cache = None
        self.mtp_prefix_cache = None
        self.h0_prefix_tail = None
        self.prefix_tail_toks = []
        if self._wired_active:
            mx.set_wired_limit(0)
            self._wired_active = False
        gc.collect()
        mx.clear_cache()
        print("[plamo-mlx] Unloaded models & cleared Metal cache (idle)", flush=True)

    def submit(self, job: CompletionJob) -> None:
        with self._cv:
            self._pending.append(job)
            self._last_activity = time.monotonic()
            self._cv.notify_all()

    def _watchdog_loop(self) -> None:
        while not self._shutdown:
            time.sleep(5.0)
            if self.idle_timeout_s <= 0:
                continue
            with self._cv:
                if (
                    self.target is not None
                    and not self._active
                    and not self._pending
                    and (time.monotonic() - self._last_activity) >= self.idle_timeout_s
                ):
                    self._unload_requested = True
                    self._cv.notify_all()

    def _worker_loop(self) -> None:
        if self._preload:
            try:
                self._ensure_loaded_unlocked()
            except Exception as exc:
                print(f"[plamo-mlx] Preload failed: {exc}", flush=True)
        self._ready.set()

        while not self._shutdown:
            with self._cv:
                while not self._pending and not self._unload_requested and not self._shutdown:
                    self._cv.wait()
                if self._shutdown:
                    break
                if self._unload_requested and not self._pending:
                    self._unload_requested = False
                    self._unload_unlocked()
                    self._unload_done.set()
                    continue
                if not self._pending:
                    continue
                # Brief coalesce window so simultaneous Promise.all requests enter one batch.
                if len(self._pending) == 1 and self.coalesce_s > 0:
                    deadline = time.monotonic() + self.coalesce_s
                    while len(self._pending) < 8:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            break
                        self._cv.wait(timeout=rem)
                batch = self._pending[:8]
                del self._pending[: len(batch)]
                self._active = True
                self._last_activity = time.monotonic()

            try:
                self._ensure_loaded_unlocked()
                if len(batch) == 1 and batch[0].temperature == 0.0:
                    if self.mode == "mtp" and self.mtp is not None:
                        self._run_mtp_single(batch[0])
                    elif self.draft is not None:
                        self._run_speculative_single(batch[0])
                    else:
                        self._run_greedy_batched(batch)
                elif all(j.temperature == 0.0 for j in batch):
                    self._run_greedy_batched(batch)
                else:
                    self._run_batched(batch)
            except Exception as exc:
                for job in batch:
                    job.out_queue.put(("error", str(exc)))
            finally:
                with self._cv:
                    self._active = False
                    self._last_activity = time.monotonic()
                    self._cv.notify_all()

    def _split_prefix(self, prompt_ids: list[int]) -> tuple[bool, list[int]]:
        plen = len(self.prefix_ids)
        if plen > 0 and len(prompt_ids) > plen and prompt_ids[:plen] == self.prefix_ids:
            return True, prompt_ids[plen:]
        return False, prompt_ids

    def _run_mtp_single(self, job: CompletionJob) -> None:
        if job.cancelled.is_set():
            job.out_queue.put(("done", "stop"))
            return

        prompt_ids = self.tokenizer.encode(job.prompt)
        job.prompt_tokens = len(prompt_ids)
        if not prompt_ids:
            job.out_queue.put(("done", "stop"))
            return

        D = self.mtp_depth
        if len(prompt_ids) < D + 1:
            self._run_greedy_batched([job])
            return

        matched, rest = self._split_prefix(prompt_ids)
        if matched:
            t_cache = self._clone_cache(self.target, self.target_prefix_cache)
            m_cache = self._clone_cache_list(self.mtp_prefix_cache, self.mtp.make_cache)
        else:
            t_cache = make_prompt_cache(self.target)
            m_cache = self.mtp.make_cache()

        detok = self.tokenizer.detokenizer
        detok.reset()
        stop_buf = StopWordBuffer(job.stop_words)
        eos_ids = self.eos_ids
        max_tokens = max(1, job.max_tokens)
        emb = self.target.model.embed_tokens
        fnorm = self.target.model.norm
        screen = self.screen_head
        mods = self.mtp.mods

        def emit_token(tid: int) -> bool:
            """Emit one accepted non-EOS token. Returns True if stopped."""
            job.completion_tokens += 1
            detok.add_token(tid)
            piece = detok.last_segment
            if piece:
                text, stopped = stop_buf.feed(piece)
                if text:
                    job.out_queue.put(("delta", text))
                if stopped:
                    return True
            return job.completion_tokens >= max_tokens

        def finalize_and_finish(reason: str) -> None:
            if not stop_buf.stopped:
                detok.finalize()
                tail = detok.last_segment
                if tail:
                    text, _ = stop_buf.feed(tail)
                    if text:
                        job.out_queue.put(("delta", text))
                rem = stop_buf.flush()
                if rem:
                    job.out_queue.put(("delta", rem))
            job.out_queue.put(("done", reason))

        def run_mtp_prefill(h0_rest_arr: mx.array, first_y_arr: mx.array):
            if matched:
                h_cur = mx.concatenate([self.h0_prefix_tail, h0_rest_arr], axis=1)
            else:
                h_cur = h0_rest_arr
            props = []
            h_saved = [None] * (D - 1)
            for k in range(D):
                if matched:
                    parts = []
                    tail_slice = self.prefix_tail_toks[k + 1 :]
                    if tail_slice:
                        parts.append(mx.array([tail_slice], dtype=mx.uint32))
                    parts.append(x_rest)
                    parts.append(first_y_arr)
                    parts.extend(props)
                    tok_in = mx.concatenate(parts, axis=1)
                else:
                    tok_in = mx.concatenate(
                        [mx.array([prompt_ids[k + 1 :]], dtype=mx.uint32), first_y_arr] + props,
                        axis=1,
                    )
                h_cur = mods[k](h_cur, emb(tok_in), cache=m_cache[k])
                if k < D - 1:
                    idx_pos = h_cur.shape[1] - 1 - k
                    h_saved[k] = h_cur[:, idx_pos : idx_pos + 1, :]
                p = screen.argmax_token(fnorm(h_cur[:, -1:, :]))
                props.append(p)
                if k > 0:
                    m_cache[k].trim(k)
            return mx.concatenate(props, axis=1), h_saved

        # 1. Target prefill with zero-overhead residual tap (normed, h0).
        x_rest = mx.array([rest], dtype=mx.uint32)
        normed, h0_rest = self.target.model(x_rest, cache=t_cache, return_residual=True)
        first_y = mx.argmax(
            self.target.lm_head(normed[:, -1:, :])[:, -1, :],
            axis=-1,
            keepdims=True,
        ).astype(mx.uint32)

        proposals = None
        h_prev_saved = None
        if job.stream:
            mx.eval(first_y, h0_rest)
            first_tok = int(first_y.item())
        else:
            proposals, h_prev_saved = run_mtp_prefill(h0_rest, first_y)
            mx.eval(first_y, proposals, *[c.state for c in m_cache], *[h for h in h_prev_saved if h is not None])
            first_tok = int(first_y.item())

        if first_tok in eos_ids:
            finalize_and_finish("stop")
            return
        if emit_token(first_tok):
            finalize_and_finish("stop" if stop_buf.stopped else "length")
            return

        # 2. For streaming requests, run MTP prefill now that token 0 is already pushed to the client.
        if job.stream:
            proposals, h_prev_saved = run_mtp_prefill(h0_rest, first_y)
            mx.async_eval(proposals)

        # 3. Zero-mid-cycle-sync MTP verify + draft loop.
        last_tok = first_tok
        finish_reason = "stop"

        while job.completion_tokens < max_tokens and not job.cancelled.is_set():
            verify_inp = mx.concatenate(
                [mx.array([[last_tok]], dtype=mx.uint32), proposals],
                axis=1,
            )
            normed_v, h0_ver = self.target.model(verify_inp, cache=t_cache, return_residual=True)
            t_preds = mx.argmax(self.target.lm_head(normed_v)[0], axis=-1)
            mx.eval(t_preds, proposals, h0_ver)

            prop_ids = proposals[0].tolist()
            pred_ids = t_preds.tolist()

            a = 0
            finished = False
            new_toks = []
            while a < D:
                p_tok = pred_ids[a]
                if p_tok != prop_ids[a]:
                    break
                a += 1
                if p_tok in eos_ids:
                    finish_reason = "stop"
                    finished = True
                    break
                new_toks.append(p_tok)
                if emit_token(p_tok):
                    finish_reason = "stop" if stop_buf.stopped else "length"
                    finished = True
                    break

            if finished:
                break

            bonus_tok = pred_ids[a]
            if bonus_tok in eos_ids:
                finish_reason = "stop"
                break
            new_toks.append(bonus_tok)
            if emit_token(bonus_tok):
                finish_reason = "stop" if stop_buf.stopped else "length"
                break

            t_trim = D - a
            if t_trim > 0:
                trim_prompt_cache(t_cache, t_trim)

            # Build next D proposals on GPU with zero CPU sync.
            new_arr = mx.array([new_toks], dtype=mx.uint32)
            h_cur = h0_ver[:, : a + 1, :]
            next_props = []
            next_saved = [None] * (D - 1)
            for k in range(D):
                if k == 0:
                    h_in = h_cur
                    tok_in = new_arr
                else:
                    h_in = mx.concatenate([h_prev_saved[k - 1], h_cur], axis=1)
                    tok_in = mx.concatenate([new_arr] + next_props, axis=1)
                h_cur = mods[k](h_in, emb(tok_in), cache=m_cache[k])
                if k < D - 1:
                    idx_pos = h_cur.shape[1] - 1 - k
                    next_saved[k] = h_cur[:, idx_pos : idx_pos + 1, :]
                p = screen.argmax_token(fnorm(h_cur[:, -1:, :]))
                next_props.append(p)
                if k > 0:
                    m_cache[k].trim(k)

            proposals = mx.concatenate(next_props, axis=1)
            mx.async_eval(proposals)
            h_prev_saved = next_saved
            last_tok = bonus_tok

        finalize_and_finish(finish_reason)

    def _run_speculative_single(self, job: CompletionJob) -> None:
        if job.cancelled.is_set():
            job.out_queue.put(("done", "stop"))
            return

        prompt_ids = self.tokenizer.encode(job.prompt)
        job.prompt_tokens = len(prompt_ids)
        if not prompt_ids:
            job.out_queue.put(("done", "stop"))
            return

        matched, rest = self._split_prefix(prompt_ids)
        if matched:
            t_cache = self._clone_cache(self.target, self.target_prefix_cache)
            d_cache = self._clone_cache(self.draft, self.draft_prefix_cache)
        else:
            t_cache = make_prompt_cache(self.target)
            d_cache = make_prompt_cache(self.draft)

        detok = self.tokenizer.detokenizer
        detok.reset()
        stop_buf = StopWordBuffer(job.stop_words)
        eos_ids = self.eos_ids
        max_tokens = max(1, job.max_tokens)

        def emit_token(tid: int) -> bool:
            """Emit one accepted non-EOS token. Returns True if stopped."""
            job.completion_tokens += 1
            detok.add_token(tid)
            piece = detok.last_segment
            if piece:
                text, stopped = stop_buf.feed(piece)
                if text:
                    job.out_queue.put(("delta", text))
                if stopped:
                    return True
            return job.completion_tokens >= max_tokens

        # 1. Prefill target through transformer body only + last-1 lm_head (skips L-1 unused rows).
        x_rest = mx.array([rest], dtype=mx.uint32)
        h = self.target.model(x_rest, cache=t_cache)
        first_y = mx.argmax(
            self.target.lm_head(h[:, -1:, :])[:, -1, :],
            axis=-1,
            keepdims=True,
        )

        if job.stream:
            # Streaming: emit token 0 IMMEDIATELY for minimal TTFT, then prefill draft.
            mx.eval(first_y)
            first_tok = int(first_y.item())
        else:
            # Non-streaming: submit draft prefill in the same GPU batch to avoid a sync bubble.
            _ = self.draft.model(x_rest, cache=d_cache)
            mx.eval(first_y, [c.state for c in d_cache])
            first_tok = int(first_y.item())

        if first_tok in eos_ids:
            detok.finalize()
            tail = detok.last_segment
            if tail:
                text, _ = stop_buf.feed(tail)
                if text:
                    job.out_queue.put(("delta", text))
            rem = stop_buf.flush()
            if rem:
                job.out_queue.put(("delta", rem))
            job.out_queue.put(("done", "stop"))
            return

        if emit_token(first_tok):
            finish = "stop" if stop_buf.stopped else "length"
            if not stop_buf.stopped:
                detok.finalize()
                tail = detok.last_segment
                if tail:
                    text, _ = stop_buf.feed(tail)
                    if text:
                        job.out_queue.put(("delta", text))
                rem = stop_buf.flush()
                if rem:
                    job.out_queue.put(("delta", rem))
            job.out_queue.put(("done", finish))
            return

        # 2. For streaming requests, prefill draft now that token 0 is already pushed to the client.
        if job.stream:
            _ = self.draft.model(x_rest, cache=d_cache)
            mx.eval([c.state for c in d_cache])

        # 3. Zero-mid-cycle-sync greedy speculative loop:
        # Invariant at loop start:
        #   - target cache holds prompt + emitted tokens[:-1]; last_tok = emitted[-1] (not yet in target)
        #   - draft cache holds prompt + emitted tokens[: -len(draft_seed)]; draft_seed ends with last_tok
        #     (length 1 normally, or length 2 when previous cycle accepted all K tokens!)
        last_tok = first_tok
        draft_seed = [first_tok]
        finish_reason = "stop"

        while job.completion_tokens < max_tokens and not job.cancelled.is_set():
            k = min(self.num_draft_tokens, max_tokens - job.completion_tokens)
            if k <= 0:
                break

            d_toks = []
            dy = mx.array([draft_seed], dtype=mx.uint32)
            for _ in range(k):
                if dy.shape[1] > 1:
                    dh = self.draft.model(dy, cache=d_cache)
                    dl = self.draft.lm_head(dh[:, -1:, :])
                else:
                    dl = self.draft(dy, cache=d_cache)
                dy = mx.argmax(dl[:, -1, :], axis=-1, keepdims=True)
                mx.async_eval(dy)
                d_toks.append(dy)

            draft_cat = mx.concatenate(d_toks, axis=1)
            verify_inp = mx.concatenate(
                [mx.array([[last_tok]], dtype=mx.uint32), draft_cat],
                axis=1,
            )
            t_logits = self.target(verify_inp, cache=t_cache)
            t_preds = mx.argmax(t_logits[0], axis=-1)
            mx.eval(t_preds, draft_cat)

            draft_ids = draft_cat[0].tolist()
            pred_ids = t_preds.tolist()

            n_accept = 0
            finished = False
            while n_accept < k:
                p_tok = pred_ids[n_accept]
                d_tok = draft_ids[n_accept]
                if p_tok != d_tok:
                    break
                n_accept += 1
                if p_tok in eos_ids:
                    finish_reason = "stop"
                    finished = True
                    break
                if emit_token(p_tok):
                    finish_reason = "stop" if stop_buf.stopped else "length"
                    finished = True
                    break

            if finished:
                break

            bonus_tok = pred_ids[n_accept]
            if bonus_tok in eos_ids:
                finish_reason = "stop"
                break
            if emit_token(bonus_tok):
                finish_reason = "stop" if stop_buf.stopped else "length"
                break

            # Rewind KV caches cleanly:
            t_trim = k - n_accept
            if t_trim > 0:
                trim_prompt_cache(t_cache, t_trim)

            if n_accept == k:
                # Draft has not yet consumed draft_ids[-1]; feed [draft_ids[-1], bonus_tok] in ONE pass next cycle!
                draft_seed = [draft_ids[-1], bonus_tok]
            else:
                d_trim = (k - 1) - n_accept
                if d_trim > 0:
                    trim_prompt_cache(d_cache, d_trim)
                draft_seed = [bonus_tok]

            last_tok = bonus_tok

        if not stop_buf.stopped:
            detok.finalize()
            tail = detok.last_segment
            if tail:
                text, _ = stop_buf.feed(tail)
                if text:
                    job.out_queue.put(("delta", text))
            rem = stop_buf.flush()
            if rem:
                job.out_queue.put(("delta", rem))

        job.out_queue.put(("done", finish_reason))

    def _run_greedy_batched(self, batch: list[CompletionJob]) -> None:
        """Lean custom greedy batched decoder: pinned prefix merge, last-1 lm_head prefill,
        async_eval GPU/CPU pipelining, zero logsumexp / clear_cache, dynamic active-row filter.
        """
        active_jobs: list[CompletionJob] = []
        detoks: list[Any] = []
        stop_bufs: list[StopWordBuffer] = []
        max_toks: list[int] = []
        rests: list[list[int]] = []
        caches_per: list[list[Any]] = []

        for job in batch:
            if job.cancelled.is_set():
                job.out_queue.put(("done", "stop"))
                continue
            pids = self.tokenizer.encode(job.prompt)
            job.prompt_tokens = len(pids)
            if not pids:
                job.out_queue.put(("done", "stop"))
                continue
            matched, rest = self._split_prefix(pids)
            if matched:
                caches_per.append(self._clone_cache(self.target, self.target_prefix_cache))
            else:
                caches_per.append(make_prompt_cache(self.target))
            rests.append(rest)
            detok = self.tokenizer.detokenizer
            detok.reset()
            detoks.append(detok)
            stop_bufs.append(StopWordBuffer(job.stop_words))
            max_toks.append(max(1, job.max_tokens))
            active_jobs.append(job)

        if not active_jobs:
            return
        if len(batch) > 1 and len(active_jobs) == 1:
            if self.mode == "mtp" and self.mtp is not None:
                self._run_mtp_single(active_jobs[0])
                return
            if self.draft is not None:
                self._run_speculative_single(active_jobs[0])
                return

        B = len(active_jobs)
        n_layers = len(caches_per[0])
        bcache = [caches_per[0][i].merge([c[i] for c in caches_per]) for i in range(n_layers)]

        lengths = [len(r) for r in rests]
        max_len = max(lengths)
        right_pad = [max_len - l for l in lengths]
        max_pad = max(right_pad)

        if max_pad > 0:
            padded = mx.array(
                [r + [0] * p for r, p in zip(rests, right_pad)],
                dtype=mx.uint32,
            )
            for c in bcache:
                c.prepare(lengths=lengths, right_padding=right_pad)
        else:
            padded = mx.array(rests, dtype=mx.uint32)

        PREFILL_STEP = 2048
        if max_len <= PREFILL_STEP:
            h = self.target.model(padded, cache=bcache)
            if max_pad > 0:
                last_idx = mx.array([l - 1 for l in lengths], dtype=mx.int32)
                h_last = h[mx.arange(B), last_idx, :][:, None, :]
                for c in bcache:
                    c.finalize()
            else:
                h_last = h[:, -1:, :]
        else:
            h_last_rows: list[Optional[mx.array]] = [None] * B
            pos = 0
            while pos < max_len:
                end = min(max_len, pos + PREFILL_STEP)
                # Avoid a trailing 1-token chunk while right_padding is active on BatchRotatingKVCache.
                if max_pad > 0 and max_len - end == 1:
                    end = max_len - 2
                h_chunk = self.target.model(padded[:, pos:end], cache=bcache)
                for i, l in enumerate(lengths):
                    if pos <= l - 1 < end:
                        h_last_rows[i] = h_chunk[i : i + 1, (l - 1 - pos) : (l - pos), :]
                mx.eval(
                    [c.state for c in bcache],
                    [r for r in h_last_rows if r is not None],
                )
                pos = end
            if max_pad > 0:
                for c in bcache:
                    c.finalize()
            h_last = mx.concatenate(h_last_rows, axis=0)

        logits = self.target.lm_head(h_last)
        y = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        mx.async_eval(y)

        eos_ids = self.eos_ids

        def finish_job(job: CompletionJob, detok, stop_buf: StopWordBuffer, reason: str) -> None:
            if not stop_buf.stopped:
                detok.finalize()
                tail = detok.last_segment
                if tail:
                    text, _ = stop_buf.feed(tail)
                    if text:
                        job.out_queue.put(("delta", text))
                rem = stop_buf.flush()
                if rem:
                    job.out_queue.put(("delta", rem))
            job.out_queue.put(("done", reason))

        while active_jobs:
            # Overlap GPU step t+1 with CPU token decoding & SSE flushing for step t.
            next_logits = self.target(y, cache=bcache)
            next_y = mx.argmax(next_logits[:, -1, :], axis=-1, keepdims=True)
            mx.async_eval(next_y)

            toks = y[:, 0].tolist()

            keep: list[int] = []
            for i, tid in enumerate(toks):
                job = active_jobs[i]
                detok = detoks[i]
                stop_buf = stop_bufs[i]

                if job.cancelled.is_set():
                    finish_job(job, detok, stop_buf, "stop")
                    continue
                if tid in eos_ids:
                    finish_job(job, detok, stop_buf, "stop")
                    continue

                job.completion_tokens += 1
                detok.add_token(tid)
                piece = detok.last_segment
                if piece:
                    text, stopped = stop_buf.feed(piece)
                    if text:
                        job.out_queue.put(("delta", text))
                    if stopped:
                        finish_job(job, detok, stop_buf, "stop")
                        continue

                if job.completion_tokens >= max_toks[i]:
                    finish_job(job, detok, stop_buf, "length")
                    continue

                keep.append(i)

            if not keep:
                break

            if len(keep) < len(active_jobs):
                keep_arr = mx.array(keep, dtype=mx.int32)
                for c in bcache:
                    c.filter(keep_arr)
                next_y = next_y[keep_arr]
                active_jobs = [active_jobs[i] for i in keep]
                detoks = [detoks[i] for i in keep]
                stop_bufs = [stop_bufs[i] for i in keep]
                max_toks = [max_toks[i] for i in keep]

            y = next_y

    def _run_batched(self, initial_batch: list[CompletionJob]) -> None:
        stop_tokens = [[t] for t in self.eos_ids]
        gen = BatchGenerator(
            self.target,
            stop_tokens=stop_tokens,
            sampler=make_sampler(temp=0.0),
            completion_batch_size=8,
            prefill_batch_size=8,
        )

        active: dict[int, tuple[CompletionJob, Any, StopWordBuffer]] = {}

        def insert_jobs(jobs: list[CompletionJob]) -> None:
            prompts = []
            max_toks = []
            caches = []
            all_toks = []
            samplers = []
            valid_jobs = []
            for job in jobs:
                if job.cancelled.is_set():
                    job.out_queue.put(("done", "stop"))
                    continue
                pids = self.tokenizer.encode(job.prompt)
                job.prompt_tokens = len(pids)
                if not pids:
                    job.out_queue.put(("done", "stop"))
                    continue
                matched, rest = self._split_prefix(pids)
                if matched:
                    c = self._clone_cache(self.target, self.target_prefix_cache)
                    prompts.append(rest)
                    caches.append(c)
                    all_toks.append(list(self.prefix_ids))
                else:
                    prompts.append(pids)
                    caches.append(make_prompt_cache(self.target))
                    all_toks.append([])
                max_toks.append(max(1, job.max_tokens))
                samplers.append(
                    make_sampler(
                        temp=job.temperature,
                        top_p=job.top_p,
                        top_k=job.top_k,
                    )
                )
                valid_jobs.append(job)

            if not valid_jobs:
                return
            uids = gen.insert(
                prompts,
                max_tokens=max_toks,
                caches=caches,
                all_tokens=all_toks,
                samplers=samplers,
            )
            for uid, job in zip(uids, valid_jobs):
                detok = self.tokenizer.detokenizer
                detok.reset()
                active[uid] = (job, detok, StopWordBuffer(job.stop_words))

        insert_jobs(initial_batch)

        while active:
            # Pull in any newly arrived requests dynamically up to 8 concurrent slots.
            if len(active) < 8:
                extra = []
                with self._lock:
                    take = min(8 - len(active), len(self._pending))
                    if take > 0:
                        extra = self._pending[:take]
                        del self._pending[:take]
                if extra:
                    insert_jobs(extra)

            pr, gr = gen.next()
            if not pr and not gr:
                break

            to_remove = []
            for r in gr:
                entry = active.get(r.uid)
                if entry is None:
                    continue
                job, detok, stop_buf = entry
                if job.cancelled.is_set():
                    to_remove.append(r.uid)
                    job.out_queue.put(("done", "stop"))
                    active.pop(r.uid, None)
                    continue

                if r.finish_reason == "stop":
                    detok.finalize()
                    tail = detok.last_segment
                    if tail:
                        text, _ = stop_buf.feed(tail)
                        if text:
                            job.out_queue.put(("delta", text))
                    rem = stop_buf.flush()
                    if rem:
                        job.out_queue.put(("delta", rem))
                    job.out_queue.put(("done", "stop"))
                    active.pop(r.uid, None)
                    continue

                job.completion_tokens += 1
                detok.add_token(r.token)
                piece = detok.last_segment
                if piece:
                    text, stopped = stop_buf.feed(piece)
                    if text:
                        job.out_queue.put(("delta", text))
                    if stopped:
                        to_remove.append(r.uid)
                        job.out_queue.put(("done", "stop"))
                        active.pop(r.uid, None)
                        continue

                if r.finish_reason == "length":
                    detok.finalize()
                    tail = detok.last_segment
                    if tail:
                        text, _ = stop_buf.feed(tail)
                        if text:
                            job.out_queue.put(("delta", text))
                    rem = stop_buf.flush()
                    if rem:
                        job.out_queue.put(("delta", rem))
                    job.out_queue.put(("done", "length"))
                    active.pop(r.uid, None)

            if to_remove:
                gen.remove(to_remove)

        # Safety flush if anything exited early
        for uid, (job, detok, stop_buf) in list(active.items()):
            detok.finalize()
            rem = stop_buf.flush()
            if rem:
                job.out_queue.put(("delta", rem))
            job.out_queue.put(("done", "stop"))
        gen.close()


class PlamoHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 512

    def __init__(self, server_address, handler_class, engine: PlamoEngine):
        self.engine = engine
        super().__init__(server_address, handler_class)


class PlamoHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep logs clean and tiny

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(200, {"status": "ok", "loaded": self.server.engine.is_loaded})
        elif path in ("/v1/models", "/models"):
            alias = self.server.engine.model_alias
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": alias,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "plamo-mlx",
                        }
                    ],
                },
            )
        else:
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = self.rfile.read(length) if length > 0 else b"{}"

        alias = self.server.engine.model_alias
        if path == f"/v1/models/{alias}/unload":
            self.server.engine.unload()
            self._send_json(200, {"status": "ok", "model_id": alias})
            return

        if path != "/v1/completions":
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})
            return

        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
            return

        prompt = body.get("prompt")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        if not isinstance(prompt, str):
            self._send_json(400, {"error": {"message": "prompt must be a string"}})
            return

        stop_raw = body.get("stop")
        if stop_raw is None:
            stop_words = []
        elif isinstance(stop_raw, str):
            stop_words = [stop_raw]
        elif isinstance(stop_raw, list):
            stop_words = [str(s) for s in stop_raw if isinstance(s, str)]
        else:
            stop_words = []

        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model_name = str(body.get("model") or alias)
        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_tokens") or 4096)
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0))

        job = CompletionJob(
            req_id=req_id,
            prompt=prompt,
            model=model_name,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_words=stop_words,
            stream=stream,
        )
        self.server.engine.submit(job)

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while True:
                    kind, val = job.out_queue.get()
                    if kind == "delta":
                        frame = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": val, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    elif kind == "done":
                        frame = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": "", "finish_reason": val}],
                        }
                        self.wfile.write(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        break
                    elif kind == "error":
                        err_frame = {"error": {"message": val}}
                        self.wfile.write(f"data: {json.dumps(err_frame, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        break
            except (BrokenPipeError, ConnectionResetError):
                job.cancelled.set()
            return

        # Non-streaming response
        parts: list[str] = []
        finish_reason = "stop"
        while True:
            kind, val = job.out_queue.get()
            if kind == "delta":
                parts.append(val)
            elif kind == "done":
                finish_reason = val
                break
            elif kind == "error":
                self._send_json(500, {"error": {"message": val}})
                return

        self._send_json(
            200,
            {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": "".join(parts), "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": job.prompt_tokens,
                    "completion_tokens": job.completion_tokens,
                    "total_tokens": job.prompt_tokens + job.completion_tokens,
                },
            },
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Hybrid MTP/speculative+batched MLX server for PLaMo 3 Translate")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--mode", choices=["mtp", "spec2b"], default="mtp")
    ap.add_argument("--model-alias", default=MODEL_ALIAS)
    ap.add_argument("--target-model", type=Path, default=None)
    ap.add_argument("--draft-model", type=Path, default=DRAFT_DIR)
    ap.add_argument("--mtp-model", type=Path, default=MTP_DIR)
    ap.add_argument("--mtp-vocab", default="vocab-full-49152.npy")
    ap.add_argument("--mtp-depth", type=int, default=3)
    ap.add_argument("--num-draft-tokens", type=int, default=5)
    ap.add_argument("--idle-timeout", type=float, default=600.0)
    ap.add_argument("--coalesce-ms", type=float, default=4.0)
    ap.add_argument("--lazy", action="store_true", help="Defer model load until first request")
    args = ap.parse_args()

    engine = PlamoEngine(
        mode=args.mode,
        model_alias=args.model_alias,
        target_path=args.target_model,
        draft_path=args.draft_model,
        mtp_path=args.mtp_model,
        mtp_vocab=args.mtp_vocab,
        mtp_depth=args.mtp_depth,
        num_draft_tokens=args.num_draft_tokens,
        idle_timeout_s=args.idle_timeout,
        coalesce_ms=args.coalesce_ms,
        preload=not args.lazy,
    )
    if not args.lazy:
        engine._ready.wait(timeout=60.0)

    httpd = PlamoHTTPServer((args.host, args.port), PlamoHandler, engine)
    print(
        f"[plamo-mlx] Listening on http://{args.host}:{args.port} "
        f"(mode={args.mode}, mtp_d={args.mtp_depth}, K={args.num_draft_tokens}, idle={args.idle_timeout}s)",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine._shutdown = True
        httpd.server_close()


if __name__ == "__main__":
    main()
