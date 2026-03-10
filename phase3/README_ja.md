# Phase 3: ドメインファインチューニング

> [English README](./README.md)

金融QAデータセットを用いてLLM（またはVLM全体）をファインチューニングし、ドメイン特化の推論能力を向上させます。本フェーズでは、3つの公開金融QAベンチマーク -- **ConvFinQA**、**FinQA**、**TAT-QA** -- と、スクレイピングした日本政府PDF（CAO、FSA、MOF）から生成した**ドメイン特化QA**ペアで学習を行います。

**注意:** Competitionの時間上の制限から、本フェーズではEDINET-Benchは使用できませんでした。

## アーキテクチャ概要

```
Phase 1 チェックポイント ────────────────────────────────────────┐
     │                                                            │
     ▼                                                            │
┌──────────────────────────────────────────────────────────┐      │
│  テキストのみの金融QAファインチューニング                  │      │
│  (ConvFinQA, FinQA, TAT-QA)                               │      │
│  → LLMのみ学習（ビジョンコンポーネントなし）               │      │
└──────────────────────────────────────────────────────────┘      │
                                                                   │
┌──────────────────────────────────────────────────────────┐      │
│  ドメイン特化VLMファインチューニング                       │      │
│  (train_domain_qa.py)                                     │◄─────┘
│  → PDFページ画像付きでプロジェクター + LLMを学習           │
│  → ビジョンエンコーダーは凍結                              │
└──────────────────────────────────────────────────────────┘
     │
     ▼
  出力: ドメイン適応済みLLM / VLM
```

## 学習スクリプト

| スクリプト | 目的 | 入力 |
|-----------|------|------|
| `train_convfinqa.py` | マルチターン会話型金融QA | ConvFinQAデータセット |
| `train_finqa.py` | シングルターン数値推論 | FinQAデータセット |
| `train_tatqa.py` | 表形式・テキスト混合QA | TAT-QAデータセット |
| `train_domain_qa.py` | PDFページ画像付きVLMファインチューニング | ドメイン特化QA + PDF |
| `download_datasets.py` | ConvFinQA、FinQA、TAT-QAをGitHubからダウンロード | - |

## ハイパーパラメータ

| パラメータ | ConvFinQA / FinQA / TAT-QA | Domain QA | 備考 |
|-----------|---------------------------|-----------|------|
| `learning_rate` | 2e-5 | 2e-5 | - |
| `batch_size` | 2 | 2 | デバイスあたり |
| `gradient_accumulation_steps` | 8 | 8 | 実効バッチ = GPUあたり16 |
| `epochs` | 3 | 3 | - |
| `warmup_ratio` | 0.03 | 0.03 | 標準ウォームアップ |
| `weight_decay` | 0.01 | 0.01 | 標準正則化 |
| `max_seq_length` | 2048 | 2048 | サンプルあたりのトークン上限 |
| `mixed_precision` | bf16 | bf16 | 最新GPUで推奨 |
| `seed` | 42 | 42 | 再現性のため固定 |

## データセットサポート

### 金融QAデータセット

| データセット | ソース | サンプル数 | 形式 |
|-------------|--------|-----------|------|
| ConvFinQA | [czyssrs/ConvFinQA](https://github.com/czyssrs/ConvFinQA) | 約3.6k会話 | マルチターン会話型 |
| FinQA | [czyssrs/FinQA](https://github.com/czyssrs/FinQA) | 約8k質問 | シングルターン数値推論 |
| TAT-QA | [NExTplusplus/TAT-QA](https://github.com/NExTplusplus/TAT-QA) | 約16.5k質問 | 表形式・テキスト混合 |

### ドメイン特化QAデータセット

| データセット | HuggingFace | サンプル数 | 必要な画像 |
|-------------|-------------|-----------|-----------|
| ft-llm-2026-domain-specific-qa | [Yana/ft-llm-2026-domain-specific-qa](https://huggingface.co/datasets/Yana/ft-llm-2026-domain-specific-qa) | 可変 | PDFページ画像（実行時レンダリング） |

## プロジェクト構成

```
phase3/
├── datasets/
│   ├── ConvFinQA/             # ConvFinQAデータセット（ダウンロード済み）
│   ├── FinQA/                 # FinQAデータセット（ダウンロード済み）
│   └── TAT-QA/               # TAT-QAデータセット（ダウンロード済み）
├── download_datasets.py       # データセットダウンローダー（GitHubリポジトリ）
├── train_convfinqa.py         # ConvFinQAファインチューニング
├── train_finqa.py             # FinQAファインチューニング
├── train_tatqa.py             # TAT-QAファインチューニング
├── train_domain_qa.py         # PDFページ画像付きドメイン特化QA
├── requirements.txt           # Python依存パッケージ
├── README.md                  # English README
└── README_ja.md               # 本ファイル
```

## クイックスタート

### ステップ1: データセットダウンロード

```bash
# 全データセットをダウンロード（ConvFinQA、FinQA、TAT-QA）
python download_datasets.py --output_dir ./datasets

# 特定のデータセットのみダウンロード
python download_datasets.py --output_dir ./datasets --datasets ConvFinQA

# 強制再ダウンロード
python download_datasets.py --output_dir ./datasets --force
```

### ステップ2: テキストのみの金融QAファインチューニング

#### ConvFinQA（マルチターン会話型）

```bash
# シングルGPU
python train_convfinqa.py \
    --llm_path llm-jp/llm-jp-4-8b \
    --data_path ./datasets/ConvFinQA/data.zip \
    --output_dir ./outputs/convfinqa

# マルチGPU（分散学習）
torchrun --nproc_per_node=8 train_convfinqa.py \
    --llm_path llm-jp/llm-jp-4-8b \
    --data_path ./datasets/ConvFinQA/data.zip \
    --output_dir ./outputs/convfinqa
```

#### FinQA（シングルターン数値推論）

```bash
python train_finqa.py \
    --llm_path llm-jp/llm-jp-4-8b \
    --data_path ./datasets/FinQA \
    --output_dir ./outputs/finqa
```

#### TAT-QA（表形式・テキスト混合）

```bash
python train_tatqa.py \
    --llm_path llm-jp/llm-jp-4-8b \
    --data_path ./datasets/TAT-QA \
    --output_dir ./outputs/tatqa
```

### ステップ3: ドメイン特化QAファインチューニング（PDF画像付き）

```bash
# シングルGPU
python train_domain_qa.py \
    --llm_path ./outputs/phase1/stage1-2/checkpoint-final \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --qa_data_dir ./prepared_data/domain_qa \
    --pdf_dir ./pdf_downloads/specified_pdfs \
    --output_dir ./outputs/phase3/domain_qa

# 分散学習（8 GPU）
torchrun --nproc_per_node=8 train_domain_qa.py \
    --llm_path ./outputs/phase1/stage1-2/checkpoint-final \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --qa_data_dir ./prepared_data/domain_qa \
    --pdf_dir ./pdf_downloads/specified_pdfs \
    --output_dir ./outputs/phase3/domain_qa
```

## 学習モード

### テキストのみのファインチューニング（ConvFinQA、FinQA、TAT-QA）

ビジョンコンポーネントなしでLLMをファインチューニングします。フル微調整、LoRA、4bit量子化をサポートします。

```bash
# フルファインチューニング（デフォルト）
python train_convfinqa.py --llm_path llm-jp/llm-jp-4-8b ...

# LoRAファインチューニング
python train_convfinqa.py --use_lora --lora_r 16 --lora_alpha 32 ...

# 4bit量子化 + LoRA
python train_convfinqa.py --use_4bit --use_lora ...
```

### VLMファインチューニング（Domain QA）

PDFページからのビジョン入力を使用して、VLMパイプライン全体（プロジェクター + LLM）をファインチューニングします。

```bash
# LoRA付きDomain QA
python train_domain_qa.py --use_lora --lora_r 128 --lora_alpha 256 ...
```

## 出力構造

```
outputs/<dataset_name>/
├── checkpoint-best/             # 最良モデル（最低バリデーション損失）
├── checkpoint-epoch1/           # エポック1チェックポイント
├── checkpoint-epoch2/           # エポック2チェックポイント
├── checkpoint-epoch3/           # エポック3チェックポイント
├── checkpoint-final/            # 全エポック完了後の最終モデル
├── metrics/
│   ├── <run_name>_train_metrics.csv   # ステップレベルの学習メトリクス
│   ├── <run_name>_eval_metrics.csv    # エポックごとのバリデーションメトリクス
│   ├── <run_name>_test_metrics.csv    # エポックごとのテストメトリクス
│   ├── <run_name>_epoch_metrics.csv   # エポックサマリー
│   ├── <run_name>_config.json         # 学習設定のスナップショット
│   ├── <run_name>_summary.json        # 最終学習サマリー
│   └── <run_name>_test_examples_epoch*.txt  # テスト生成サンプル
└── plots/
    ├── <run_name>_dashboard.png       # 4パネル統合ダッシュボード
    ├── <run_name>_training_loss.png   # ステップごとの損失
    ├── <run_name>_learning_rate.png   # 学習率スケジュール
    └── <run_name>_epoch_comparison.png # エポックごとの訓練・評価損失比較
```

各チェックポイントディレクトリにはモデル重み、トークナイザーファイル、`training_state.bin`（オプティマイザ・スケジューラの状態）が含まれます。

VLMスクリプト（`train_domain_qa.py`）のチェックポイントには以下も含まれます:
- `mm_projector.bin` -- MLPプロジェクターの重み
- `vlm_config.json` -- VLM設定（ビジョン隠れ層サイズ、LLM隠れ層サイズなど）

## 必要パッケージ

```
torch>=2.0.0
transformers>=4.40.0
datasets>=2.19.0
Pillow>=10.0.0
tqdm>=4.66.0
matplotlib>=3.8.0
PyMuPDF>=1.23.0

# オプション
bitsandbytes>=0.41.0    # 4bit量子化用
peft>=0.5.0             # LoRAファインチューニング用
```

依存パッケージの一括インストール:

```bash
pip install -r requirements.txt
```

## 注意事項

- **データセット**: ConvFinQAは会話型（マルチターン）データを使用します。FinQAとTAT-QAはシングルターン形式です。TAT-QAには財務報告書からの16,552問の表形式・テキスト混合コンテキストが含まれます。
- **分散学習**: 全スクリプトはDDP（DistributedDataParallel）を使用し、`RANK`/`WORLD_SIZE`環境変数、SLURM変数、またはOpenMPI変数を自動検出します。マルチGPUの場合は`torchrun --nproc_per_node=N`で起動してください。DeepSpeedおよびFSDPはサポートされていません。
- **LoRA**: テキストのみのスクリプトではデフォルト無効です。`train_domain_qa.py`は有効時により大きなLoRA設定（r=128、alpha=256）を使用します。
- **4bit量子化**: ConvFinQA、FinQA、TAT-QAスクリプトで`--use_4bit`で利用可能です。`bitsandbytes`が必要です。
- **PyMuPDF**: `train_domain_qa.py`では、実行時にPDFページを画像にレンダリングするためにPyMuPDFが必要です。
- **チェックポイント**: 各エポック終了時にチェックポイントが保存されます（`checkpoint-epoch{N}`）。最良モデル（`checkpoint-best`、最低バリデーション損失）と最終モデル（`checkpoint-final`）も保存されます。`--save_steps`と`--eval_steps`引数は受け付けますが、現在は未使用です（保存と評価はエポック境界でのみ実行）。`--save_total_limit`引数（テキストのみのスクリプト）も受け付けますが、適用されません。
- **チェックポイント再開なし**: `training_state.bin`は各チェックポイントに保存されますが、チェックポイントからの自動再開は実装されていません。同じコマンドを再実行すると最初から学習が開始されます。
- **VLMインポートパス**: `train_domain_qa.py`はphase1のモデルコードを`Path(__file__).parent.parent.parent / 'phase1'`で参照します。このパスはリポジトリ構造に依存しており、構造が変更された場合はインポートが失敗する可能性があります。
- **EDINETなし**: Competitionの時間上の制限から、EDINET-Benchデータは本フェーズでは使用しません。
- **ログ**: ローカルCSV + matplotlib（wandb/tensorboard不使用）。
- パイプラインの実行順序は: **phase1**（VLM事前学習）-> **phase2**（SFT/DPO）-> **phase3**（ドメインファインチューニング）-> **eval** です。

## データ生成プロンプト

### 質問生成 (data-prepare/2_3_domain_qa)

ドメイン固有QAペア（[Yana/ft-llm-2026-domain-specific-qa](https://huggingface.co/datasets/Yana/ft-llm-2026-domain-specific-qa)）は、Qwen3-VLを用いた2段階プロセスで生成されました:

**ステージ1 - 質問生成:**
モデルが金融文書画像を分析し、ページごとに3〜5問の質問を生成します。
- Type A: 数値抽出・理解（易）
- Type B: 変化率・比較（中）
- Type C: 金融公式の適用（中〜難）
- Type D: 複雑な推論（難）

システムプロンプト（抜粋）:
```
You are an expert in financial and economic education.
Based on the attached document, create 3-5 questions that meet the following requirements...
```
（あなたは金融・経済教育の専門家です。添付の文書に基づき、以下の要件を満たす3〜5問の質問を作成してください...）

**ステージ2 - 回答生成:**
別のモデル呼び出しで、推論ステップ付きの構造化された回答を生成します。

出力形式:
```json
{
  "answer": "正しい形式/単位を含む簡潔な回答",
  "reasoning": "ステップバイステップの計算過程",
  "explanation": "補足的な説明"
}
```

## 参考文献

- [ConvFinQA](https://arxiv.org/abs/2210.03849): Exploring the Chain of Numerical Reasoning in Conversational Finance QA
- [FinQA](https://arxiv.org/abs/2109.00122): A Dataset of Numerical Reasoning over Financial Data
- [TAT-QA](https://arxiv.org/abs/2105.07624): A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance
