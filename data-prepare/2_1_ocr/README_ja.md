# OCRテキスト抽出

> [English README](./README.md)

> 現在パイプラインでは未使用です。OCRはPhase 1の学習で直接処理されます。

## 概要

HuggingFace Transformers + Qwen3-VLを使用した分散バッチOCRパイプラインです。マルチGPUサポートにより、PDFページをページ単位のストリーミングOCRでMarkdownテキストに変換します。

## スクリプト

| スクリプト | 用途 |
|-----------|------|
| `run_ocr_dir.py` | PDFディレクトリの分散バッチOCR（torchrunによる8 GPU） |
| `run_ocr_single.py` | ローカルテスト用の単一PDF OCR（単一GPU、4-bit/8-bit量子化対応） |

## 使い方

```bash
# 分散処理（8 GPU）
torchrun --nproc_per_node=8 run_ocr_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# 単一GPU
python run_ocr_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# 単一PDF（ローカル、低VRAM）
python run_ocr_single.py \
    --input_pdf doc.pdf \
    --output_md out.md \
    --load_in_4bit
```

## 主要引数 (run_ocr_dir.py)

| 引数 | 型 | デフォルト | 説明 |
|------|------|---------|------|
| `--input_dir` | str[] | - | PDFを含む入力ディレクトリ |
| `--manifest_file` | str | None | JSONマニフェスト（--input_dirの代替） |
| `--output_dir` | str | 必須 | Markdownファイルの出力ディレクトリ |
| `--model_name` | str | `Qwen/Qwen3-VL-32B-Instruct` | モデル名 |
| `--dpi` | int | `150` | PDFレンダリングのDPI |
| `--max_retries` | int | `3` | 失敗ページの最大リトライ回数 |
| `--max_new_tokens` | int | `8192` | 生成する最大トークン数 |
| `--checkpoint_interval` | int | `10` | Nページごとにチェックポイントを保存 |
| `--torch_dtype` | str | `auto` | Torch dtype: auto, float16, bfloat16, float32 |
| `--attn_implementation` | str | `eager` | Attention実装: eager, flash_attention_2, sdpa |
| `--no_resume` | flag | - | チェックポイント再開を無効化 |
| `--max_pages` | int | None | デバッグ用: PDFあたり最初のNページのみ処理 |
| `--skip_page_headers` | flag | - | Phase 1学習用に ---PAGE:X--- デリミタを使用 |

## 主要引数 (run_ocr_single.py)

| 引数 | 型 | デフォルト | 説明 |
|------|------|---------|------|
| `--input_pdf` | str | 必須 | 入力PDFファイルのパス |
| `--output_md` | str | 必須 | 出力Markdownファイルのパス |
| `--model_name` | str | `Qwen/Qwen3-VL-4B-Instruct` | モデル名 |
| `--dpi` | int | `150` | PDFレンダリングのDPI |
| `--max_retries` | int | `3` | 最大リトライ回数 |
| `--max_new_tokens` | int | `4096` | 生成する最大トークン数 |
| `--torch_dtype` | str | `bfloat16` | Torch dtype: auto, float16, bfloat16, float32 |
| `--attn_implementation` | str | `eager` | Attention実装: eager, flash_attention_2, sdpa |
| `--load_in_4bit` | flag | - | 4-bit量子化（bitsandbytes必須） |
| `--load_in_8bit` | flag | - | 8-bit量子化（bitsandbytes必須） |
| `--max_pages` | int | None | デバッグ用: 最初のNページのみ処理 |

## プロンプト言語

- `run_ocr_dir.py` はOCR抽出に**英語**プロンプトを使用します。
- `run_ocr_single.py` はOCR抽出に**日本語**プロンプトを使用します。

プロンプト言語に関わらず、両スクリプトとも同一の出力形式を生成します。

## 出力

PDF単位のMarkdownファイル。YAMLフロントマターとページレベルのコンテンツセクションを含みます。
