# Phase 1: 日本語VLM事前学習

> [English README](./README.md)

LLaVA-OneVisionスタイルのアーキテクチャを用いた、日本語ビジョン・ランゲージモデル (VLM) の事前学習コードベースです。

## アーキテクチャ

```mermaid
graph TD
    A["Input Image"]
    B["Input Text"]
    A --> C["SigLIP-v2 Vision Encoder"]
    C --> D["MLP Projector"]
    D --> E["LLM-JP-4-8B-Instruct Large Language Model"]
    B --> E
    E --> F["Output Text"]
```

| コンポーネント | モデル | パラメータ |
|--------------|-------|----------|
| Vision Encoder | `google/siglip2-so400m-patch14-384` | Stage 1-1凍結、Stage 1-2学習可能 (lr=2e-6) |
| MLP Projector | Linear(1152→4096) → GELU → Linear(4096→4096) | ~8M, 両ステージで学習対象 |
| LLM | LLM-JP-4-8B-Instruction-model | デフォルトで凍結（`--use_lora`で学習対象に変更可能） |

## 学習ステージ

### Stage 1-1: 画像キャプション事前学習

**目標**: ビジョントークンをLLM埋め込み空間に整合させる

- **データセット**: STAIR Captions（license_id=4のみ、5キャプションからランダムサンプリング）、OCRデータ（[Yana/ft-llm-2026-ocr-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-ocr-dataset)）
- **学習対象**: MLPプロジェクターのみ
- **凍結**: ビジョンエンコーダー + LLM
- **学習率**: 1e-3（LLaVA-OneVision論文準拠）
- **エポック数**: 2（デフォルト）または 10+1（二段階: STAIR + OCR）
- **学習後評価**: License ID 5のSTAIRサンプルおよびOCRサンプルに対するraw output を自動生成

### Stage 1-2: ビジュアルインストラクションチューニング

**目標**: VQAとインストラクション遂行を可能にする

- **データセット**: [Yana/ft-llm-2026-qa-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-qa-dataset)（自動ダウンロード）、[ja-vg-vqa-conversation](https://huggingface.co/datasets/llm-jp/ja-vg-vqa-conversation)、ローカルQAデータ
- **学習対象**: MLPプロジェクター（デフォルト）、または MLPプロジェクター + LLM（`--use_lora`使用時）
- **凍結**: ビジョンエンコーダー（常に）、LLM（デフォルト、LoRA有効時を除く）
- **学習率**: 2e-5
- **エポック数**: 1

## ハイパーパラメータ

| パラメータ | Stage 1-1 | Stage 1-2 | 備考 |
|-----------|-----------|-----------|------|
| `learning_rate` | 1e-3（標準）/ 1e-3（二段階） | 2e-5 | LLaVA-OneVision論文準拠 |
| `llm_learning_rate` | N/A（凍結）/ 1e-5（二段階+LoRA） | N/A | 二段階バリアントでLoRA使用時のみ |
| `batch_size` | 2 | 2 | デバイスあたり |
| `gradient_accumulation_steps` | 64 | 64 | 実効バッチ = 128（1 GPU: 2x64） |
| `epochs` | 2 | 1 | 下記の根拠を参照 |
| `warmup_ratio` | 0.03（標準）/ 0.1（二段階） | 0.03 | 二段階バリアントでは安定性のため高い値 |
| `weight_decay` | 0.0 | 0.0 | LLaVA-OneVision論文準拠 |
| `max_seq_length` | 2048 | 2048 | サンプルあたりのトークン上限 |
| `mixed_precision` | bf16 | bf16 | 最新GPUで推奨 |
| `seed` | 42 | 42 | 再現性のため固定 |

### Stage 1-1 ハイパーパラメータ変更の根拠

`gradient_accumulation_steps` と `epochs` を、データセットサイズの差を補正するために LLaVA のデフォルトから調整しました。

| | 変更前 | 変更後 | 根拠 |
|---|--------|--------|------|
| `gradient_accumulation_steps` | 128 | **64** | 半減することでエポックあたりの最適化ステップ数を2倍に |
| `effective_batch_size` | 256 | **128** | 小バッチ → より頻繁な勾配更新 |
| `epochs` | 1 | **2** | サンプル数不足を補うための追加エポック |
| 推定最適化ステップ数 | ~703 | **~2,812** | LLaVA-1.5 の ~2,180 ステップに近い値 |

**背景**: LLaVA-1.5（[arXiv:2310.03744](https://arxiv.org/abs/2310.03744)）は558Kサンプルを実効バッチ256で1エポック学習し、約2,180最適化ステップを実行します。本データセット（約180Kサンプル）で同じ設定を使用すると約703ステップしか得られず、ランダム初期化されたMLPプロジェクターの収束には不十分です。

**参考論文**:
- LLaVA-1.5（[arXiv:2310.03744](https://arxiv.org/abs/2310.03744)）: lr=1e-3, batch=256, warmup=0.03, 558Kサンプルで1エポック
- LLaVA-OneVision（[arXiv:2408.03326](https://arxiv.org/abs/2408.03326)）: 同設定
- TinyLLaVA（[arXiv:2402.14289](https://arxiv.org/abs/2402.14289)）: lr=1e-3, batch=256
- Small Batch Training（[arXiv:2507.07101](https://arxiv.org/abs/2507.07101)）: 小バッチサイズは正則化効果があり、ハイパーパラメータへの頑健性が向上

## データセットサポート

### Stage 1-1 データセット（画像キャプション + OCR）

| データセット | HuggingFace | サンプル数 | 必要な画像 | OCRモード |
|-------------|-------------|-----------|-----------|----------|
| STAIR Captions | [shunk031/STAIR-Captions](https://huggingface.co/datasets/shunk031/STAIR-Captions) | 約330k（license_id=4のみ） | MS-COCO train2014 | N/A |
| OCRデータ（HuggingFace） | [Yana/ft-llm-2026-ocr-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-ocr-dataset) | 可変 | データセットに埋め込み | `--ocr_mode huggingface`（デフォルト） |
| OCRデータ（ローカル） | スクレイピングした政府PDFから生成 | 可変 | レンダリングされたPDFページ | `--ocr_mode precomputed`または`paddle` |

**STAIR Captions 複数キャプション対応**: STAIR CaptionsではCOCOの各画像に対して5個の日本語キャプションが用意されています。学習時には最初のキャプションのみ使用するのではなく、アクセスごとにランダムに1つを選択します。これにより、データセットサイズを増やすことなく**実質5倍のデータ多様性**を実現します。

**STAIR Captions ライセンスフィルタリング**:
- **License ID 4**（CC BY 2.0）: 学習に使用（デフォルト）
- **License ID 5**（CC BY-ND 2.0）: 学習からは除外。ただし**学習後の評価**でraw output生成に使用

ライセンス上の制約（License ID 5 の CC BY-ND 2.0 は改変・再配布に制限がある）により、学習には License ID 4（CC BY 2.0）のデータのみを使用しました。これにより、モデル学習に必要な再配布・改変の権利を確保しています。

**OCRソース選択**: `--ocr_mode`でOCRデータソースを選択:
- `huggingface`（デフォルト）: HuggingFace Hubから自動ダウンロード
- `precomputed`: ローカルの事前生成OCR markdownファイルを使用
- `paddle`: 学習時にPaddleOCRでPDFを処理
- `both`: precomputed + PaddleOCRの組み合わせ

> **注意:** PaddleOCR（`paddle`モード）は不安定性と依存関係の問題のため、推奨しません。代わりに`huggingface`モードを使用してください。

### Stage 1-2 データセット（インストラクションチューニング）

`--use_huggingface`が有効な場合（デフォルト）、Stage 1-2は複数のデータソースを自動的に組み合わせます:

| データセット | HuggingFace | サンプル数 | 必要な画像 | 自動ダウンロード |
|-------------|-------------|-----------|-----------|----------------|
| ft-llm-2026-qa-dataset | [Yana/ft-llm-2026-qa-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-qa-dataset) | 可変 | データセットに埋め込み | あり |
| ja-vg-vqa-conversation | [llm-jp/ja-vg-vqa-conversation](https://huggingface.co/datasets/llm-jp/ja-vg-vqa-conversation) | 約90k | Visual Genome | あり（`--image_dir`が必要） |
| JA-VG-VQA-500 | [SakanaAI/JA-VG-VQA-500](https://huggingface.co/datasets/SakanaAI/JA-VG-VQA-500) | 約1.5k | データセットに埋め込み | あり |
| ローカルQAデータ | data-prepareパイプラインから生成 | 可変 | PDFページ画像 | なし |

### 必要な画像ダウンロード

| 画像ソース | ダウンロードURL | サイズ | 画像数 | 使用先 |
|-----------|----------------|--------|-------|--------|
| MS-COCO train2014 | http://images.cocodataset.org/zips/train2014.zip | 約13GB | 82,783 | STAIR Captions |
| Visual Genome | https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip + images2.zip | 約20GB | 108,077 | ja-vg-vqa（Stage 1-2） |

**必要な合計ストレージ**: 約33GB（データセット + 画像）

> **注意**: HuggingFace OCRおよびQAデータセットは画像が埋め込まれているため、別途画像ダウンロードは不要です。

## チャットテンプレート & 入力プロンプト

### LLM-JP v4 Instruct形式

学習パイプラインではLLM-JP v4 instructチャットテンプレートを使用します:

**システムメッセージ:**
```
以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。
```

**会話フォーマット:**
```
以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。

### 指示:
{ユーザーメッセージ}

### 応答:
{アシスタントメッセージ}<|eos|>
```

**Stage 1-1 キャプションプロンプト:**
```
この画像を端的に説明してください。
```

**Stage 1-2 インストラクションプロンプト:**
```
この画像を見て、質問に答えてください。
```

**特殊トークン:**

| トークン | 用途 |
|---------|------|
| `<image>` | 画像プレースホルダー（ビジョン埋め込みで置換） |
| `<|eos|>` | ターン終了トークン |

## プロジェクト構成

```
phase1/
├── models/
│   ├── __init__.py
│   ├── vision_encoder.py      # SigLIP-v2 + S2-Wrapper
│   ├── projector.py           # 2層MLPプロジェクター
│   └── vlm.py                 # 完全なVLMモデル
├── data/
│   ├── __init__.py
│   ├── preprocessing.py       # 画像前処理
│   ├── datasets.py            # キャプション＆インストラクションデータセット
│   ├── ocr_qa_datasets.py     # OCRおよびQAデータセットクラス
│   └── paddle_ocr_dataset.py  # PaddleOCRベースのデータセット
├── utils/
│   ├── __init__.py
│   ├── constants.py           # 特殊トークン、デフォルト値
│   ├── conversation.py        # 会話テンプレート
│   └── siglip_verifier.py     # SigLIPモデル検証
├── download_datasets.py       # データセット＆画像ダウンローダー
├── train_stage1_1.py          # Stage 1-1: キャプション + OCR事前学習
├── train_stage1_1_two_phase.py # Stage 1-1: 二段階バリアント（STAIR → OCR）
├── train_stage1_2.py          # Stage 1-2: インストラクション + QAチューニング
├── evaluate_vlm.py            # 評価スクリプト
├── requirements.txt           # Python依存パッケージ
├── README.md                  # English README
└── README_ja.md               # 本ファイル
```

## クイックスタート

### ステップ1: データセットダウンロード

```bash
# すべてダウンロード（合計約35GB）
python download_datasets.py --output_dir ./data --download_all
```

### ステップ2: 学習実行

#### Stage 1-1: キャプション + OCR事前学習

```bash
python train_stage1_1.py \
    --llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --no_anyres \
    --ocr_mode huggingface \
    --output_dir ./outputs/phase1/stage1-1
```

#### Stage 1-2: インストラクション + QAチューニング

```bash
python train_stage1_2.py \
    --llm_path ./outputs/phase1/stage1-1/checkpoint-best \
    --base_llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --use_anyres \
    --vision_lr 2e-6 \
    --use_huggingface \
    --image_dir ./data/images \
    --output_dir ./outputs/phase1/stage1-2 \
    --use_lora \
    --lora_r 64 \
    --lora_alpha 128
```

### ローカル生成データを使うワークフロー

HuggingFace の OCR/QA データセットではなく、このリポジトリ内で PDF から生成したデータを使って学習したい場合は、先に `data-prepare/` でローカルデータを作成し、その出力ディレクトリを Phase 1 スクリプトに渡します。

#### Stage 1-1: ローカル OCR markdown を使う場合

```bash
python train_stage1_1.py \
    --llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --ocr_mode precomputed \
    --ocr_data_dir ./data/prepared_data/ocr \
    --pdf_dir ./data/pdf_downloads/other_pdfs \
    --output_dir ./outputs/phase1/stage1-1
```

#### Stage 1-1: 二段階バリアントでローカル OCR を使う場合

```bash
python train_stage1_1_two_phase.py \
    --llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --ocr_data_dir ./data/prepared_data/ocr \
    --pdf_dir ./data/pdf_downloads/other_pdfs \
    --image_dir ./data/images/coco/train2014 \
    --stair_epochs 10 \
    --ocr_epochs 1 \
    --ocr_mode precomputed \
    --output_dir ./outputs/phase1/stage1-1
```

#### Stage 1-2: ローカル QA データを使う場合

```bash
python train_stage1_2.py \
    --llm_path ./outputs/phase1/stage1-1/checkpoint-best \
    --base_llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --qa_data_dir ./data/prepared_data/qa \
    --pdf_dir ./data/pdf_downloads/other_pdfs \
    --output_dir ./outputs/phase1/stage1-2
```

ローカル OCR/QA データの期待ディレクトリ構造は `data-prepare/README.md` の出力仕様に従います。

## 学習モード

### オプションA: プロジェクターのみ学習（Stage 1-1デフォルト）

```bash
python train_stage1_1.py --llm_path $LLM_PATH ...
```

### オプションB: プロジェクター + LLMをLoRAで学習

```bash
python train_stage1_1.py --use_lora --lora_r 64 --lora_alpha 128 ...
python train_stage1_2.py --use_lora --lora_r 16 --lora_alpha 32 ...
```

## 出力構造

```
outputs/phase1/
├── stage1-1/
│   ├── checkpoint-best/          # 最良のチェックポイント（検証損失基準）
│   │   ├── mm_projector.bin      # プロジェクター重み
│   │   └── vlm_config.json
│   ├── checkpoint-final/         # 最終チェックポイント
│   ├── checkpoint-epoch{N}/      # エポックごとのチェックポイント
│   ├── metrics/
│   │   ├── {run_name}_train.csv  # 学習損失
│   │   └── {run_name}_eval.csv   # 検証損失
│   ├── eval_outputs/
│   │   ├── {run_name}_license5_eval.json      # 学習後: License ID 5 raw output
│   │   └── {run_name}_ocr_samples_eval.json   # 学習後: OCRサンプル raw output
│   └── plots/
│       └── {run_name}_dashboard.png            # 学習ダッシュボードプロット
├── stage1-2/
│   ├── checkpoint-best/
│   │   ├── mm_projector.bin      # プロジェクター重み
│   │   └── model.safetensors     # LLM重み
│   └── checkpoint-final/
└── eval_results/
    └── evaluation_results.json   # 評価メトリクス
```

## 必要パッケージ

```
torch>=2.0.0
transformers>=4.40.0
datasets>=2.19.0
Pillow>=10.0.0
matplotlib>=3.8.0
tqdm>=4.66.0
peft>=0.10.0
```

依存パッケージの一括インストール:

```bash
pip install -r requirements.txt
```

## 注意事項

- 分散学習はNCCLバックエンドを使用し、`torchrun`、SLURM、OpenMPIに対応しています。
- メモリ使用量削減のため、勾配チェックポイントがデフォルトで有効になっています。
- すべての学習は再現性のためにシード固定（42）を使用しています。
- リポジトリ内で PDF から作成したデータを使う場合は、`data-prepare/` で OCR/QA データを準備し、`--ocr_data_dir`、`--qa_data_dir`、`--pdf_dir` を明示的に指定してください。
- パイプラインの実行順序は: **phase1** → **phase2** → **phase3** → **eval** です。
- STAIR Captionsは**ランダム複数キャプションサンプリング**を使用: 各画像に5個のキャプションがあり、アクセスごとに異なるキャプションがランダム選択されます。
- Stage 1-1学習完了後、**License ID 5**のSTAIRサンプルと**OCRテストサンプル**に対するモデル出力を自動生成します。

## 参考文献

- [LLaVA-1.5](https://arxiv.org/abs/2310.03744): Improved Baselines with Visual Instruction Tuning
- [LLaVA-JP](https://github.com/tosiyuki/LLaVA-JP): Japanese LLaVA implementation
- [SigLIP](https://arxiv.org/abs/2303.15343): Sigmoid Loss for Language Image Pre-Training
- [Training Strategy](https://aclanthology.org/2025.findings-emnlp.666.pdf): VLM training best practices

