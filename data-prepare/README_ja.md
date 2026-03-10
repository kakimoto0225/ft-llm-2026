# データ準備

> [English README](./README.md)

## 概要

PDF文書から学習データを生成します。OCRテキスト抽出、QAペア生成、投票ベースの回答検証付きドメイン固有金融QAの3つの機能を提供します。このモジュールで準備されたデータはVLM事前学習パイプライン（Phase 1）に供給されます。

## 前提条件

- Python 3.10以上
- CUDAサポート付きPyTorch
- `transformers`（Qwen3-VLサポート対応の最新版）
- `PyMuPDF`（`fitz`）または `pdf2image` - PDFレンダリング
- `Pillow` - 画像処理
- `tqdm`（任意）- プログレスバー
- `PyYAML`（任意）- split_pdfs.pyのYAMLソース設定
- GPU: 単一GPU用に12GB以上のVRAM（2B/4Bモデル）、分散処理用に8x H100（32B以上のモデル）

## セットアップ

```bash
pip install torch transformers pillow pymupdf tqdm pyyaml
```

## ディレクトリ構成

| サブディレクトリ | 用途 | ステータス |
|-----------------|------|----------|
| `2_1_ocr/` | OCRテキスト抽出（PDF→Markdown） | 現在未使用 |
| `2_2_qa/` | ページ単位のDe-Dr QAペア生成 | アクティブ |
| `2_3_domain_qa/` | Jaccard投票付き金融ドメインQA | アクティブ |
| `split_pdfs.py` | ABCIジョブマニフェスト用のPDF分割 | ユーティリティ |

## 使い方

### ステップ0: PDFのジョブマニフェスト分割 (split_pdfs.py)

大量のPDFコレクションをABCI用の重複なしOCR・QAジョブマニフェストに分割します。並列ページカウント、永続キャッシュ、チェックポイント/再開をサポートしています。

```bash
# 基本的な使い方
python split_pdfs.py \
    --source_dirs /path/to/folder1 /path/to/folder2 \
    --output_manifest_dir ./manifests

# YAMLソース設定を使用
python split_pdfs.py \
    --source_config ./pdf_sources.yaml \
    --output_manifest_dir ./manifests

# 中断された処理を再開
python split_pdfs.py \
    --source_dirs /path/to/pdfs \
    --resume
```

### ステップ1: OCR (2_1_ocr/) -- 現在未使用

詳細は [2_1_ocr/README.md](./2_1_ocr/README.md) を参照してください。このステップは現在アクティブなパイプラインでは使用されていません。

### ステップ2: QA生成 (2_2_qa/)

二段階QA生成: De（抽出型）の後にDr（自己説明/推論型）を生成します。

```bash
# 分散処理（8 GPU）
torchrun --nproc_per_node=8 2_2_qa/run_qa_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# 単一GPU
python 2_2_qa/run_qa_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# 単一PDF（ローカルテスト）
python 2_2_qa/run_qa_single.py \
    --input_pdf doc.pdf \
    --output_dir ./output \
    --load_in_4bit
```

詳細は [2_2_qa/README.md](./2_2_qa/README.md) を参照してください。

### ステップ3: ドメイン固有金融QA (2_3_domain_qa/)

複雑な金融質問を生成し、Jaccard類似度による複数回繰り返し投票（デフォルト8回、`--num_answer_iterations`で設定可能）で回答を検証します。

```bash
# 分散処理（8 GPU）
torchrun --nproc_per_node=8 2_3_domain_qa/run_financial_qa_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# 単一PDF（ローカルテスト）
python 2_3_domain_qa/run_financial_qa_single.py \
    --input_pdf doc.pdf \
    --output_dir ./output \
    --load_in_4bit
```

詳細は [2_3_domain_qa/README.md](./2_3_domain_qa/README.md) を参照してください。

## 引数

### split_pdfs.py

| 引数 | 型 | デフォルト | 説明 |
|------|------|---------|------|
| `--source_dirs` | Path[] | - | PDFを含むソースディレクトリ |
| `--source_config` | Path | - | PDFソースのYAML設定ファイル（代替） |
| `--output_manifest_dir` | Path | `./manifests` | マニフェストファイルの出力ディレクトリ |
| `--ocr_max_pages` | int | `100000` | OCRの最大合計ページ数 |
| `--qa_max_pages` | int | `20000` | QAの最大合計ページ数 |
| `--ocr_pages_per_job` | int | `5000` | OCRジョブあたりの最大ページ数 |
| `--qa_pages_per_job` | int | `1000` | QAジョブあたりの最大ページ数 |
| `--ocr_max_jobs` | int | `20` | OCRジョブの最大数 |
| `--qa_max_jobs` | int | `20` | QAジョブの最大数 |
| `--ocr_output_dir` | str | `./outputs/ocr_data` | OCR結果の出力ディレクトリ |
| `--qa_output_dir` | str | `./outputs/qa_data` | QA結果の出力ディレクトリ |
| `--ratio` | float | `5.0` | OCR:QAページ比率（デフォルト5:1） |
| `--cache_file` | Path | `.page_count_cache.json` | ページカウントキャッシュファイル |
| `--checkpoint_file` | Path | `.discovery_checkpoint.json` | チェックポイントファイル |
| `--resume` | flag | - | チェックポイントから再開 |
| `--workers` | int | `32` | ページカウントの並列ワーカー数 |
| `--batch_size` | int | `1000` | 並列処理のバッチサイズ |
| `--no_cache` | flag | - | ページカウントキャッシュを無効化 |
| `--default_pages` | int | `1` | ページカウントに失敗したPDFのデフォルトページ数 |

## 出力

### split_pdfs.py

```
manifests/
  ocr_job_01.json ... ocr_job_XX.json    # OCRジョブマニフェスト
  qa_job_01.json ... qa_job_XX.json      # QAジョブマニフェスト
  summary.json                            # 全体サマリー
```

### QA生成 (2_2_qa/)

```
output_dir/
  {pdf_stem}/
    page_0001.json    # ページ単位のDe-Dr QAペア
    page_0002.json
    ...
    summary.json      # PDF単位の統計サマリー
```

### ドメインQA (2_3_domain_qa/)

```
output_dir/
  {pdf_stem}/
    page_0001.json    # ページ単位の金融QA（投票結果付き）
    page_0002.json
    ...
    summary.json
```

## 注意事項

- **2_1_ocrは現在パイプラインで使用されていません**。OCRはPhase 1の学習で直接処理されます。
- すべてのパイプラインはHuggingFace Transformers（vLLMではない）を推論に使用しています。
- すべての分散パイプラインは `.checkpoint.json` によるチェックポイント/再開に対応しています。
- ABCI環境では `torchrun --nproc_per_node=8` を使用して8GPU分散処理を行います。
- OCR・QA分散処理のデフォルトモデルは `Qwen/Qwen3-VL-32B-Instruct`、ドメインQA分散処理のデフォルトモデルは `Qwen/Qwen3-VL-235B-A22B-Thinking` です。単一GPUテスト用には `Qwen/Qwen3-VL-4B-Instruct` を `--load_in_4bit` と共に使用してください。
- 分散スクリプト（`run_*_dir.py`）は**英語**プロンプト、単一スクリプト（`run_*_single.py`）は**日本語**プロンプトを使用します。出力形式は同一です。
