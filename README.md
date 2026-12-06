# plamo-mlx-server

**Built with PLaMo**

Apple Silicon（M4 等）向けに最適化された **PLaMo 3 Translate** 専用の軽量 MLX 推論サーバーです。個人環境（`thinking-ja` / ブラウザ拡張 `Sakutto`）向けに組んだ構成の **公開・保存用リポジトリ** として置いています。

## 主な特徴・最適化

- **カスタム融合 Metal カーネル (`plamo_kernels.py`)**
  - `mlx-lm` の `plamo3` 融合カーネル（標準は `B=L=1` 限定）を任意 `(B, L)`・バッチオフセット対応に拡張
  - `Plamo3Model.__call__` 全体で `post_mlp_norm + residual + 次層 pre_mixer_norm / 最終 norm` を融合（2B で 48 回/step・0.8B で 32 回/step のカーネル起動削減、ビット完全一致）
  - 最終層融合カーネルから `return_residual=True` で残差ストリーム `h^0` を追加計算ゼロで取り出し
- **ネイティブ MLX 4-bit `MTP-D3` ドラフター (`mtp_drafter.py`)**
  - `nilpe0555/PLaMo-3-Translate-0.8B-MTP-drafter-GPU`（DeepSeek-V3 方式 MTP, `qat-int4g128`）を MLX の 4-bit `g128` `affine`（約 63 MB）へ変換してネイティブ実行
  - ドラフト側 `lm_head` を `vocab-full-49152.npy` でターゲット `lm_head` から直接スライス（107K → 49K で帯域半減、最終検証はフル 107,520 語彙で厳密に実行）
- **ハイブリッド推論サーバー (`server.py`)**
  - 単発リクエスト: ゼロ途中同期の `MTP-D3` ループ（`--mode mtp`）または `2B + 0.8B` 投機的デコード（`--mode spec2b`）、`stream=True` 時はトークン 0 を即時送出
  - 複数並列リクエスト: `logsumexp` と不要な `mx.clear_cache()` を排除した貪欲デコード専用バッチ処理（固定 36 トークン PFML3 プレフィックスキャッシュ・最終 1 トークン `lm_head`・`mx.async_eval` パイプライン・終了スロットの動的 `bcache.filter()`）
  - `mx.set_cache_limit(256 MB)` によるメモリ膨張防止＋600 秒アイドル自動アンロード＆透過リロード
  - OpenAI 互換 `/v1/completions`（SSE ストリーミング / JSON）・`/v1/models`・`/health`・`/v1/models/<alias>/unload`

## 実測ベンチマーク（Apple M4 / 24 GB Unified Memory）

`127.0.0.1:8095` での実測推移（5 プロンプト単発 + 8 並列バースト 463–464 tok）：

| 項目 | `llama-server` Q4_K_M (2B) | `oMLX` oQ3e (2B) | `plamo-mlx` v1 (2B) | `plamo-mlx` v2 (2B) | **`plamo-mlx` v3 (0.8B+MTP-D3)** |
|---|---:|---:|---:|---:|---:|
| `short_en` (22–23 tok) | 0.69s (st 0.51s) | 1.16s (st 0.57s) | 0.52s (st 0.42s) | 0.42s (st 0.35s) | **0.21s (st 0.16s / TTFT 0.06s)** |
| `medium_en_code` (80 tok) | 2.09s / 39.3 t/s | 1.44s / 56.1 t/s | 1.29s / 62.0 t/s | 1.07s / 74.8 t/s | **0.61s / 130.2 t/s (st 0.41s / 194 t/s)** |
| `cli_heavy_en` (133 tok) | 3.33s / 40.9 t/s | 2.31s / 57.0 t/s | 2.43s / 54.4 t/s | 1.48s / 89.1 t/s | **0.82s / 163.1 t/s (st 0.68s / 196 t/s)** |
| `long_en` (274–294 tok) | 6.79s / 40.8 t/s | 5.13s / 53.7 t/s | 3.68s / 74.7 t/s | 3.06s / 89.5 t/s | **1.36s / 215.7 t/s (st 1.35s / 218 t/s)** |
| `short_zh` (33 tok) | 1.05s / 32.4 t/s | 0.68s / 48.4 t/s | 0.71s / 46.3 t/s | 0.80s / 41.3 t/s | **0.24s / 134.8 t/s (st 0.23s / TTFT 0.06s)** |
| **`burst_8way` (8並列)** | 3.31s / 140.0 t/s | 7.03s / 66.0 t/s | 2.96s / 156.9 t/s | 1.92s / 242.1 t/s | **0.75s / 616.5 t/s** |
| 実メモリ (`top mem`) | ~10 GB | 2.39 GB | 2.69 GB | 2.44 GB | **1.14 GB** |

## セットアップ

モデル重みはこのリポジトリに含めていません。`setup_models.py` で HuggingFace から取得・4-bit 変換します（デフォルト保存先: `~/.local/share/plamo-translate/models`、環境変数 `PLAMO_MODELS_DIR` で変更可能）。

```bash
python3 -m venv ~/.local/share/plamo-translate/venv
source ~/.local/share/plamo-translate/venv/bin/activate
pip install -r requirements.txt

# 0.8B (4-bit g128) + MTP-D3 (4-bit g128) + vocab-full-49152.npy を準備
python setup_models.py

# サーバー起動（デフォルト: 127.0.0.1:8095, --mode mtp）
python server.py --host 127.0.0.1 --port 8095 --mode mtp --idle-timeout 600
```

`2B` モデル（`~/.local/share/plamo-translate/models/plamo-3-translate-2b`）を用意している場合は `--mode spec2b` で 2B + 0.8B 投機的デコードモードに切り替えられます。

macOS で常駐させる場合は `local.plamo-translate.plist.example` の `YOUR_USER` を書き換えて `~/Library/LaunchAgents/local.plamo-translate.plist` に配置し、`launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.plamo-translate.plist` で起動できます。

## クライアント接続例

### Sakutto（Zen Browser / Firefox / Chrome）
「ローカルサーバー（実験的）」設定に以下を入力：
- **サーバー URL**: `http://127.0.0.1:8095/v1`
- **モデル名**: 空欄（自動検出）または `plamo-3-translate-2b`（`--model-alias` で変更可）
- **並列数（Parallel）**: `8` 推奨

### thinking-ja
OpenAI 互換の `/v1/completions`（PFML3 生プロンプト + SSE ストリーミング）として `http://127.0.0.1:8095/v1/completions` にそのまま接続できます。

## クレジット・ライセンス

- このリポジトリ内のサーバー・カーネルコードは **MIT License**（`LICENSE` 参照）です。
  - `plamo_kernels.py` の Metal カーネルは `mlx-lm`（`mlx_lm/models/plamo3.py`, Copyright © 2026 Apple Inc., MIT License）をベースに拡張しています（詳細は `LICENSE` 内の Third-Party Notices を参照）。
- モデル重みはこのリポジトリに含まれていません。ダウンロードして利用する PLaMo 3 Translate 本体および派生 MTP ドラフターは **PLaMo Community License**（[日本語版](https://plamo.preferredai.jp/info/plamo-community-license-ja) / [English](https://plamo.preferredai.jp/info/plamo-community-license-en)）の対象です：
  - 個人・学術の非商用利用は無償ですが、**商用・業務利用（社内利用・サービス提供・API 公開等を含む）には PFN 公式サイトでの事前登録**（[登録フォーム](https://forms.gle/mTL8tBLrMYXKNZD56)）および年間売上 10 億円未満の条件（第 3 条第 3 項）を満たす必要があります。
  - Base models: [pfnet/plamo-3-translate-0.8b](https://huggingface.co/pfnet/plamo-3-translate-0.8b), [pfnet/plamo-3-translate-2b](https://huggingface.co/pfnet/plamo-3-translate-2b) (Preferred Networks, Inc.)
  - MTP-D3 drafter (`qat-int4g128` & `vocab-full-49152.npy`): [nilpe0555/PLaMo-3-Translate-0.8B-MTP-drafter-GPU](https://huggingface.co/nilpe0555/PLaMo-3-Translate-0.8B-MTP-drafter-GPU)
