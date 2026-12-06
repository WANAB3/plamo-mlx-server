#!/usr/bin/env python3
"""Download and convert PLaMo 3 Translate 0.8B + MTP-D3 drafter to native MLX 4-bit g128.

Creates:
  <models_dir>/plamo-3-translate-0.8b-draft/   (4-bit affine g128, all layers quantized)
  <models_dir>/plamo-3-translate-0.8b-mtp-d3/  (QAT int4 g128 MTP-D3 + vocab-full-49152.npy)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import mlx.core as mx
from mlx_lm.convert import convert

DEFAULT_MODELS_DIR = Path(
    os.environ.get(
        "PLAMO_MODELS_DIR",
        str(Path.home() / ".local/share/plamo-translate/models"),
    )
)

MTP_REPO_BASE = "https://huggingface.co/nilpe0555/PLaMo-3-Translate-0.8B-MTP-drafter-GPU/resolve/main"
MTP_QUANT_SUFFIXES = (
    ".proj.weight",
    ".block.mixer.qkv_proj.weight",
    ".block.mixer.o_proj.weight",
    ".block.mlp.gate_up_proj.weight",
    ".block.mlp.down_proj.weight",
)


def strip_pytorch_automap(model_dir: Path) -> None:
    """Remove PyTorch modeling_plamo auto_map entries so mlx-lm loads without torch."""
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if "auto_map" in cfg:
            cfg.pop("auto_map", None)
            cfg_path.write_text(
                json.dumps(cfg, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    py_model = model_dir / "modeling_plamo.py"
    if py_model.exists():
        py_model.unlink()


def setup_08b(models_dir: Path, force: bool = False) -> None:
    out_dir = models_dir / "plamo-3-translate-0.8b-draft"
    if out_dir.exists():
        if not force:
            print(f"[skip] {out_dir} already exists (use --force to overwrite)")
            return
        shutil.rmtree(out_dir)

    print(f"[0.8B] Converting pfnet/plamo-3-translate-0.8b -> {out_dir} (4-bit affine g128) ...", flush=True)
    convert(
        hf_path="pfnet/plamo-3-translate-0.8b",
        mlx_path=str(out_dir),
        quantize=True,
        q_group_size=128,
        q_bits=4,
        quant_predicate=lambda _path, _module: {"group_size": 128, "bits": 4},
        dtype="bfloat16",
        trust_remote_code=True,
    )
    strip_pytorch_automap(out_dir)
    print(f"[0.8B] Done: {out_dir}", flush=True)


def setup_mtp(models_dir: Path, force: bool = False) -> None:
    out_dir = models_dir / "plamo-3-translate-0.8b-mtp-d3"
    if out_dir.exists() and (out_dir / "model.safetensors").exists() and not force:
        print(f"[skip] {out_dir} already exists (use --force to overwrite)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="plamo-mtp-tmp-"))
    try:
        downloads = [
            ("qat-int4g128/model.safetensors", tmp_dir / "fp32_model.safetensors"),
            ("qat-int4g128/config.json", out_dir / "config.json"),
            ("data/vocab-full-49152.npy", out_dir / "vocab-full-49152.npy"),
            ("PLaMo-NOTICE.md", out_dir / "PLaMo-NOTICE.md"),
            ("LICENSE-PLaMo-en.md", out_dir / "LICENSE-PLaMo-en.md"),
        ]
        for rel, dst in downloads:
            url = f"{MTP_REPO_BASE}/{rel}"
            print(f"[MTP] Downloading {rel} ...", flush=True)
            urllib.request.urlretrieve(url, str(dst))

        raw = mx.load(str(tmp_dir / "fp32_model.safetensors"))
        out_weights = {}
        q_count = 0
        for key, val in raw.items():
            v_bf = val.astype(mx.bfloat16)
            if key.endswith(MTP_QUANT_SUFFIXES):
                prefix = key[: -len(".weight")]
                wq, scales, biases = mx.quantize(v_bf, group_size=128, bits=4, mode="affine")
                out_weights[f"{prefix}.weight"] = wq
                out_weights[f"{prefix}.scales"] = scales
                out_weights[f"{prefix}.biases"] = biases
                q_count += 1
            else:
                out_weights[key] = v_bf

        mx.eval(list(out_weights.values()))
        out_path = out_dir / "model.safetensors"
        mx.save_safetensors(str(out_path), out_weights)
        print(
            f"[MTP] Quantized {q_count} linear tensors -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Download and convert PLaMo 3 Translate 0.8B + MTP-D3 drafter to MLX 4-bit g128."
    )
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--skip-08b", action="store_true", help="Skip downloading/converting the 0.8B target model")
    ap.add_argument("--skip-mtp", action="store_true", help="Skip downloading/converting the MTP-D3 drafter")
    ap.add_argument("--force", action="store_true", help="Overwrite existing model directories")
    args = ap.parse_args()

    args.models_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_08b:
        setup_08b(args.models_dir, force=args.force)
    if not args.skip_mtp:
        setup_mtp(args.models_dir, force=args.force)


if __name__ == "__main__":
    main()
