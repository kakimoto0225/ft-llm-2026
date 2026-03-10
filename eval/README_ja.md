# 評価スクリプト

> [English README](./README.md)

ファインチューニング済み日本語金融ドメイン言語モデルの包括的な評価スイートです。

## 概要

本ディレクトリには、複数のベンチマークでモデル性能を評価するためのスクリプトが含まれています。各ベンチマークは独立したサブディレクトリに整理され、個別の評価手法と標準化された出力形式を持ちます。

### 対応ベンチマーク

| ベンチマーク | 種別 | 言語 | ドメイン | 評価指標 | データセットサイズ |
|-------------|------|------|---------|---------|------------------|
| **GSM8K** | 数学的推論 | 英語 | 汎用 | 完全一致精度 | 1,319 テスト |
| **JDocQA** | 文書QA (MCQ) | 日本語 | 金融 | 精度 | 約1,000 |
| **JP Harness** | 多肢選択 | 日本語 | 金融 | 精度 (chabsaではmacro F1も) | タスクにより異なる |
| **EDINET Bench** | 分類 | 日本語 | 金融 | 精度 | 約2,000以上 |

### 評価ワークフロー

```mermaid
graph LR
    A[Fine-tuned Model] --> B{Choose Benchmark}
    B --> C[GSM8K]
    B --> D[JDocQA]
    B --> E[JP Harness]
    B --> F[EDINET Bench]
    C --> G[Results JSON]
    D --> G
    E --> G
    F --> G
    G --> H[Analysis & Comparison]
```

## ディレクトリ構成

```
eval/
├── README.md               # English README
├── README_ja.md            # 本ファイル
├── download_eval_datasets.sh # データセットダウンロードスクリプト
├── gsm8k/                  # 数学的推論の評価
│   ├── README.md
│   ├── eval_gsm8k.py
│   └── run_eval_gsm8k.sh
├── JDocQA/                 # 文書QA評価（VLM, MCQ）
│   ├── README.md
│   ├── eval_jdocqa.py
│   ├── run_eval_jdocqa.sh
│   └── script/
├── JP_Harness/             # 金融ドメインMCQ評価
│   ├── README.md
│   ├── eval_harness.py
│   ├── run_eval_jp_harness.sh
│   └── jlm_fin_eval/       # データセットファイル
├── EDINET_Bench/           # 金融分類
│   ├── README.md
│   ├── eval_edinet.py
│   └── run_eval_edinet.sh
└── .gitignore
```

## 前提条件

**システム要件:**
- Python 3.10以上
- CUDA 11.8以上（GPU高速化向け）
- 32GB以上のRAMを推奨
- 40GB以上のGPU VRAMが大規模モデル（8B+パラメータなど）に必要

**Python依存パッケージ:**
```bash
pip install torch>=2.0.0
pip install transformers>=4.48.0
pip install accelerate>=0.34.0
pip install datasets>=2.20.0
pip install pandas>=2.0.0 openpyxl>=3.1.2  # JP Harness (cpa_auditタスク) 用
pip install tqdm>=4.65.0
pip install PyMuPDF  # または: pip install pdf2image
```

**オプション（高速推論向け）:**
```bash
pip install flash-attn>=2.0.0
```

プライベートなHuggingFaceモデルを使用する場合は、`.env`ファイルに`HF_TOKEN`を設定してください。必要な形式は、リポジトリルートの`.env.sample`を参照してください。

## データセットダウンロード

```bash
bash eval/download_eval_datasets.sh
```

## クイックスタート

### 1. GSM8K: 数学的推論

**説明:** 多段階推論を必要とする小学校レベルの数学文章題です。

**ソース:** [openai/grade-school-math](https://github.com/openai/grade-school-math)

```bash
# ローカルモデルを使用
python eval/gsm8k/eval_gsm8k.py \
    --model_path /path/to/local/model \
    --output_dir ./eval_results/gsm8k \
    --n_shots 8

# HuggingFaceモデルを使用
python eval/gsm8k/eval_gsm8k.py \
    --model_path Yana/compass-vlm-modelB \
    --output_dir ./eval_results/gsm8k \
    --n_shots 8

# プライベートHuggingFaceモデルを使用（.envにHF_TOKENが必要）
python eval/gsm8k/eval_gsm8k.py \
    --model_path Yana/compass-vlm-private \
    --output_dir ./eval_results/gsm8k \
    --n_shots 8
```

**主要パラメータ:**
| パラメータ | 説明 | デフォルト |
|-----------|------|-----------|
| `--model_path` | モデルパスまたはHuggingFaceモデルID（必須） | - |
| `--output_dir` | 結果出力ディレクトリ | `./eval_results/gsm8k` |
| `--n_shots` | Few-shot例の数 (0-8) | 8 |
| `--use_cot` / `--no_cot` | Chain-of-Thoughtプロンプティング | 有効 |
| `--use_chat_template` / `--no_chat_template` | チャットテンプレート使用 | 有効 |
| `--torch_dtype` | モデルdtype (`auto`, `bf16`, `fp16`, `fp32`) | `auto` |
| `--max_samples` | 評価サンプル数の上限（テスト用） | None |

**参考文献:** Cobbe et al. (2021) - [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)

**詳細ドキュメント:** [gsm8k/README.md](gsm8k/README.md)

---

### 2. JDocQA: 日本語文書QA

**説明:** Vision-Language Model を用いた日本語文書質問応答評価です。PDF ページ画像を読み取り、4択の正答を選ぶ **多肢選択 (A/B/C/D)** タスクです。

**ソース:** [mizuumi/JDocQA](https://github.com/mizuumi/JDocQA)

```bash
python eval/JDocQA/eval_jdocqa.py \
    --model_path /path/to/vlm_checkpoint \
    --output_dir ./eval_results/jdocqa
```

**主要パラメータ:**
| パラメータ | 説明 | デフォルト |
|-----------|------|-----------|
| `--model_path` | VLMチェックポイントのパス（必須） | - |
| `--llm_name_or_path` | アダプタのみチェックポイント向けのベースLLMパス | None |
| `--vision_tower_name` | Vision encoder 名 | `google/siglip2-so400m-patch14-384` |
| `--split` | データセット分割 (`train` / `test`) | `test` |
| `--output_dir` | 結果出力ディレクトリ | `outputs/JDocQA` |
| `--max_samples` | 評価サンプル数の上限（テスト用） | None |

**前提:**
- PDFレンダラとして PyMuPDF または pdf2image が必要
- PDF ファイルは `dataset/pdf_files/` に配置
- アノテーション JSONL は `dataset/annotation_files/` に配置

**詳細ドキュメント:** [JDocQA/README.md](JDocQA/README.md)

---

### 3. JP Harness: 金融ドメインMCQ

**説明:** 5つのタスクにまたがる日本語金融ドメインの多肢選択問題の評価です。

**ソース:** [pfnet-research/japanese-lm-fin-harness](https://github.com/pfnet-research/japanese-lm-fin-harness)

**タスク:**
| タスク | 説明 | 問題数 |
|--------|------|--------|
| `chabsa` | 金融センチメント分析 | 約800 |
| `cma_basics` | 証券アナリスト基礎 | 約500 |
| `cpa_audit` | 公認会計士監査知識 | 約600 |
| `fp2` | ファイナンシャルプランナー2級 | 約400 |
| `security_sales_1` | 証券外務員一種 | 約300 |

```bash
# ローカルモデルを使用
python eval/JP_Harness/eval_harness.py \
    --model_path /path/to/local/model \
    --task chabsa \
    --output_dir ./eval_results/jp_harness

# HuggingFaceモデルを使用
python eval/JP_Harness/eval_harness.py \
    --model_path Yana/compass-vlm-modelB \
    --task chabsa \
    --output_dir ./eval_results/jp_harness

# 全タスク実行
for task in chabsa cma_basics cpa_audit fp2 security_sales_1; do
    python eval/JP_Harness/eval_harness.py \
        --model_path /path/to/model \
        --task $task \
        --output_dir ./eval_results/jp_harness/${task}
done
```

注記: `chabsa`タスクでは、メトリクスに`macro_f1`と`macro_f1_adjusted`も含まれます。

**詳細ドキュメント:** [JP_Harness/README.md](JP_Harness/README.md)

---

### 4. EDINET Bench: 金融分類

**説明:** EDINETベースの3つのタスクにまたがる金融分類の評価です。

**ソース:** [SakanaAI/EDINET-Bench](https://github.com/SakanaAI/EDINET-Bench)（[EDINET（金融庁）](https://disclosure.edinet-fsa.go.jp/)に基づく）

**タスク:**
| タスク | 種別 | クラス数 | サンプル数 |
|--------|------|---------|-----------|
| `fraud_detection` | 二値分類 | 2 | 約1,000 |
| `earnings_forecast` | 二値分類 | 2 | 約1,500 |
| `industry_prediction` | 多クラス分類 | 16 | 約800 |

```bash
# ローカルモデルを使用
python eval/EDINET_Bench/eval_edinet.py \
    --model_path /path/to/local/model \
    --task fraud_detection \
    --output_dir ./eval_results/edinet

# HuggingFaceモデルを使用
python eval/EDINET_Bench/eval_edinet.py \
    --model_path Yana/compass-vlm-modelB \
    --task fraud_detection \
    --output_dir ./eval_results/edinet

# 全タスク実行
for task in fraud_detection earnings_forecast industry_prediction; do
    python eval/EDINET_Bench/eval_edinet.py \
        --model_path /path/to/model \
        --task $task \
        --output_dir ./eval_results/edinet
done
```

**詳細ドキュメント:** [EDINET_Bench/README.md](EDINET_Bench/README.md)

---

## 使用例

### 例 1: GSM8Kの完全評価

```bash
python eval/gsm8k/eval_gsm8k.py \
    --model_path /path/to/fine-tuned-model \
    --output_dir ./eval_results/gsm8k \
    --n_shots 8 \
    --torch_dtype bf16
```

### 例 2: JP Harnessの全タスク実行

```bash
for task in chabsa cma_basics cpa_audit fp2 security_sales_1; do
    python eval/JP_Harness/eval_harness.py \
        --model_path /path/to/model \
        --task $task \
        --output_dir ./eval_results/jp_harness/${task}
done
```

### 例 3: EDINETの全タスク実行

```bash
for task in fraud_detection earnings_forecast industry_prediction; do
    python eval/EDINET_Bench/eval_edinet.py \
        --model_path /path/to/model \
        --task $task \
        --output_dir ./eval_results/edinet
done
```

### 例 4: 簡易スモークテスト

```bash
python eval/gsm8k/eval_gsm8k.py --model_path /path/to/model --max_samples 5
python eval/JP_Harness/eval_harness.py --model_path /path/to/model --task chabsa --output_dir ./eval_results/smoke --max_samples 5
python eval/EDINET_Bench/eval_edinet.py --model_path /path/to/model --task fraud_detection --max_samples 5
```

---

## 結果の読み方

### 結果スキーマ

```json
{
  "config": { ... },
  "metrics": {
    "accuracy": 0.75,
    "correct": 750,
    "total": 1000
  },
  "results": [...]
}
```

---

## トラブルシューティング

### 1. メモリ不足 (OOM)

```bash
--max_samples 5
--torch_dtype fp16
--dtype float16
```

### 2. 推論速度が遅い

```bash
pip install flash-attn
python eval/gsm8k/eval_gsm8k.py --model_path /path/to/model --use_flash_attention
```

### 3. モデル読み込みエラー

```bash
ls /path/to/model/
python -c "from transformers import AutoModel; AutoModel.from_pretrained('/path/to/model')"
```

### 4. トークナイザーエラー

```bash
# GSM8Kではチャットテンプレートを無効化
--no_chat_template
```

---

## 参考文献

### 研究論文

1. **GSM8K:**
   - Cobbe et al. (2021) - "Training Verifiers to Solve Math Word Problems"
   - arXiv: https://arxiv.org/abs/2110.14168

### データセット

| データセット | ソース | ライセンス | 引用 |
|-------------|--------|-----------|------|
| GSM8K | [GitHub](https://github.com/openai/grade-school-math) | MIT | Cobbe et al. 2021 |
| EDINET-Bench | [GitHub](https://github.com/SakanaAI/EDINET-Bench) | - | SakanaAI |
| JP Harness | [GitHub](https://github.com/pfnet-research/japanese-lm-fin-harness) | Various | - |

### ツール・ライブラリ

- [Transformers](https://github.com/huggingface/transformers) - モデルの学習と推論
- [Accelerate](https://github.com/huggingface/accelerate) - 分散学習
- [Datasets](https://github.com/huggingface/datasets) - データセット管理
