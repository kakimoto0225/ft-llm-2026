# ドメイン固有金融QA

> [English README](./README.md)

## 概要

複数回繰り返し回答投票を備えた金融ドメインQA生成パイプラインです。ドメイン専門知識を必要とする複雑な金融質問を生成し、設定可能な回数（デフォルト: 8回）の回答生成とJaccard類似度投票によって最も信頼性の高い正解を決定します。

各ページはまず金融・経済コンテンツの関連性が検証されます（1-5のスコア）。ドメイン閾値を満たすページのみQA生成に進みます。

## 処理フロー

1. ページの金融・経済コンテンツ関連性を検証（ドメイン関連スコア 1-5）
2. ページがドメイン閾値を通過した場合（デフォルト: >= 3）、複雑な金融ドメイン質問を生成
3. 各質問に対して、異なるtemperatureでN回の回答イテレーション（デフォルト: 8回）を生成
4. すべての短い回答ペア間のJaccard類似度を計算
5. 多数決投票により正解を決定
6. 出力で正解と不正解を分離

## スクリプト

| スクリプト | 用途 |
|-----------|------|
| `run_financial_qa_dir.py` | 分散バッチ処理（torchrunによる8 GPU） |
| `run_financial_qa_single.py` | ローカルテスト用の単一PDF処理 |
| `run_page_filter.py` / `run_page_filter_single.py` | 金融コンテンツ関連性によるページフィルタリング |
| `run_qa_direct.py` / `run_qa_direct_single.py` | 直接QA生成（投票なし） |
| `run_qa_direct_all.py` / `run_qa_direct_all_parallel.py` | バッチ直接QA生成 |
| `run_qa_from_filtered.py` / `run_qa_from_filtered_single.py` | フィルタリング済みページからのQA生成 |

## 使い方

```bash
# 分散処理（8 GPU）
torchrun --nproc_per_node=8 run_financial_qa_dir.py \
    --input_dir /path/to/pdfs \
    --output_dir /path/to/output

# 単一PDF（ローカル、低VRAM）
python run_financial_qa_single.py \
    --input_pdf doc.pdf \
    --output_dir ./output \
    --load_in_4bit
```

## 主要引数 (run_financial_qa_dir.py)

| 引数 | 型 | デフォルト | 説明 |
|------|------|---------|------|
| `--input_dir` | str[] | 必須 | PDFを含む入力ディレクトリ |
| `--output_dir` | str | 必須 | JSONファイルの出力ディレクトリ |
| `--model_name` | str | `Qwen/Qwen3-VL-235B-A22B-Thinking` | モデル名 |
| `--dpi` | int | `150` | PDFレンダリングのDPI |
| `--max_retries` | int | `3` | 失敗ページの最大リトライ回数 |
| `--max_new_tokens` | int | `8192` | 生成する最大トークン数 |
| `--checkpoint_interval` | int | `10` | Nページごとにチェックポイントを保存 |
| `--torch_dtype` | str | `auto` | Torch dtype: auto, float16, bfloat16, float32 |
| `--attn_implementation` | str | `eager` | Attention実装: eager, flash_attention_2, sdpa |
| `--num_answer_iterations` | int | `8` | 投票用の回答イテレーション回数 |
| `--similarity_threshold` | float | `0.5` | Jaccard類似度の投票閾値 |
| `--domain_threshold` | int | `3` | QA生成の最小関連スコア（1-5） |
| `--max_pages` | int | None | デバッグ用: PDFあたり最初のNページのみ処理 |
| `--max_total_pages` | int | None | 全PDFの合計ページ数上限 |
| `--no_resume` | flag | - | チェックポイント再開を無効化 |

## 主要引数 (run_financial_qa_single.py)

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
| `--num_answer_iterations` | int | `8` | 投票用の回答イテレーション回数 |
| `--similarity_threshold` | float | `0.5` | Jaccard類似度の閾値 |
| `--domain_threshold` | int | `3` | QA生成の最小関連スコア（1-5） |
| `--load_in_4bit` | flag | - | 4-bit量子化 |
| `--load_in_8bit` | flag | - | 8-bit量子化 |
| `--max_pages` | int | None | デバッグ用: 最初のNページのみ処理 |

## 出力

```
output_dir/{pdf_stem}/
  page_0001.json
  page_0002.json
  ...
  summary.json
```

ページ単位のJSON構造:

```json
{
  "source_pdf": "document.pdf",
  "page_num": 1,
  "total_pages": 10,
  "relevance_score": 4,
  "passes_threshold": true,
  "qa_pairs": [
    {
      "question": "...",
      "question_type": "Type_A",
      "difficulty": "medium",
      "answer": "正解の簡潔な回答",
      "reasoning": "段階的な推論",
      "explanation": "補足説明",
      "correct_short_answer": "正解の簡潔な回答",
      "incorrect_short_answers": ["不正解1", "不正解2"],
      "answer_iterations": [
        {"answer": "...", "reasoning": "...", "explanation": "..."}
      ],
      "jaccard_matrix": [[1.0, 0.5], [0.5, 1.0]],
      "voting_details": {
        "method": "majority_voting",
        "correct_index": 0,
        "similarity_threshold": 0.5,
        "similarity_counts": [3, 2],
        "avg_similarities": [0.65, 0.45],
        "num_candidates": 1,
        "total_iterations": 8
      }
    }
  ],
  "metadata": {
    "model": "Qwen/Qwen3-VL-235B-A22B-Thinking",
    "generated_at": "...",
    "success": true,
    "pipeline": "financial-qa-voting",
    "num_answer_iterations": 8,
    "similarity_threshold": 0.5,
    "domain_relevance_threshold": 3
  }
}
```
