# QAペア生成 (De-Dr)

> [English README](./README.md)

## 概要

Qwen3-VLを使用した二段階QA生成パイプラインです。各PDFページに対して、De（抽出型QA）ペアを生成した後、Dr（自己説明/推論型QA）ペアを生成します。ページ単位のJSONファイルにDe-Drペアを出力します。

- **De（Stage 1）**: 抽出型QA -- 可視コンテンツ（テキスト、図表、数値）に関する質問
- **Dr（Stage 2）**: 推論型QA -- 各Deペアに対する「なぜ/どこで/どのようにその回答が得られたか」

## スクリプト

| スクリプト | 用途 |
|-----------|------|
| `run_qa_dir.py` | 分散バッチQA生成（torchrunによる8 GPU） |
| `run_qa_single.py` | ローカルテスト用の単一PDF QA生成 |

## 使い方

```bash
# 分散処理（8 GPU）
torchrun --nproc_per_node=8 run_qa_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# 単一PDF（ローカル、低VRAM）
python run_qa_single.py \
    --input_pdf doc.pdf \
    --output_dir ./output \
    --load_in_4bit
```

## 主要引数 (run_qa_dir.py)

| 引数 | 型 | デフォルト | 説明 |
|------|------|---------|------|
| `--input_dir` | str[] | - | PDFを含む入力ディレクトリ |
| `--manifest_file` | str | None | JSONマニフェスト（--input_dirの代替） |
| `--output_dir` | str | 必須 | JSONファイルの出力ディレクトリ |
| `--model_name` | str | `Qwen/Qwen3-VL-32B-Instruct` | モデル名 |
| `--dpi` | int | `150` | PDFレンダリングのDPI |
| `--max_retries` | int | `3` | 失敗ページの最大リトライ回数 |
| `--max_new_tokens` | int | `8192` | 生成する最大トークン数 |
| `--checkpoint_interval` | int | `10` | Nページごとにチェックポイントを保存 |
| `--torch_dtype` | str | `auto` | Torch dtype: auto, float16, bfloat16, float32 |
| `--attn_implementation` | str | `eager` | Attention実装: eager, flash_attention_2, sdpa |
| `--no_resume` | flag | - | チェックポイント再開を無効化 |
| `--max_pages` | int | None | デバッグ用: PDFあたり最初のNページのみ処理 |
| `--max_total_pages` | int | None | 全PDFの合計ページ数上限 |

## 主要引数 (run_qa_single.py)

| 引数 | 型 | デフォルト | 説明 |
|------|------|---------|------|
| `--input_pdf` | str | 必須 | 入力PDFファイルのパス |
| `--output_dir` | str | 必須 | 出力ディレクトリのパス |
| `--model_name` | str | `Qwen/Qwen3-VL-4B-Instruct` | モデル名 |
| `--dpi` | int | `150` | PDFレンダリングのDPI |
| `--max_retries` | int | `3` | 最大リトライ回数 |
| `--max_new_tokens` | int | `4096` | 生成する最大トークン数 |
| `--torch_dtype` | str | `bfloat16` | Torch dtype: auto, float16, bfloat16, float32 |
| `--attn_implementation` | str | `eager` | Attention実装: eager, flash_attention_2, sdpa |
| `--load_in_4bit` | flag | - | 4-bit量子化 |
| `--load_in_8bit` | flag | - | 8-bit量子化 |
| `--max_pages` | int | None | デバッグ用: 最初のNページのみ処理 |

## プロンプト言語

- `run_qa_dir.py` はDe/Dr生成に**英語**プロンプトを使用します。
- `run_qa_single.py` はDe/Dr生成に**日本語**プロンプトを使用します。

プロンプト言語に関わらず、両スクリプトとも同一のJSON出力形式を生成します。

## 出力

```
output_dir/{pdf_stem}/
  page_0001.json    # {"source_pdf", "page_num", "total_pages", "qa_pairs": [{"de": {...}, "dr": {...}}], "metadata"}
  page_0002.json
  ...
  summary.json      # PDF単位の統計（成功/失敗件数、De/Drペア数）
```
