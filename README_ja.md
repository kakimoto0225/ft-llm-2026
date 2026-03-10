<p align="center">
  <h1 align="center">FT-LLM 2026: COMPASS</h1>
  <p align="center">
    <strong>日本語 Vision-Language Model ファインチューニングパイプライン</strong><br>
    <em>推論強化と文書読解の統合による日本語金融VLMの開発</em>
  </p>
  <p align="center">
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
    <a href="https://huggingface.co/collections/Yana/compass"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Models%20%26%20Datasets-yellow.svg" alt="HuggingFace"></a>
  </p>
</p>

> **[English README](README.md)**

## 概要

本プロジェクトは、[FT-LLM 2026 の自由形タスク](https://llm-jp.github.io/tuning-competition/2026/feature.html)の一環として実施されました。SigLIP-v2 Vision Encoder、MLP Projector、LLM-JP-4-8B-Instruct 言語モデルを組み合わせ、複雑な金融文書の読解と推論が可能な日本語 Vision-Language Model を構築し、VLM事前学習・推論強化（SFT + DPO）・金融ドメイン特化の3フェーズにわたって段階的にファインチューニングを行います。

**著者:** [栁澤篤](https://atsushiyanaigsawa768.github.io/mysite/ja/) ・ [柿本源心](https://github.com/kakimoto0225)

| リソース | リンク |
|----------|--------|
| HuggingFace Collection | [Yana/compass](https://huggingface.co/collections/Yana/compass) |
| Blog（英語） | [atsushiyanaigsawa768.github.io](https://atsushiyanaigsawa768.github.io/mysite/en/blog/compass/) |
| Blog（日本語） | [atsushiyanaigsawa768.github.io](https://atsushiyanaigsawa768.github.io/mysite/ja/blog/compass/) |
| 共著リポジトリ | [AtsushiYanaigsawa768/ft-llm-2026](https://github.com/AtsushiYanaigsawa768/ft-llm-2026) |

## 目次

- [VLMアーキテクチャ](#vlmアーキテクチャ)
- [パイプライン概要](#パイプライン概要)
- [ディレクトリ構成](#ディレクトリ構成)
- [主要データセット](#主要データセット)
- [クイックスタート](#クイックスタート)
- [ドキュメント](#ドキュメント)
- [ライセンス](#ライセンス)

## VLMアーキテクチャ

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
| Vision Encoder | `google/siglip2-so400m-patch14-384` | Stage 1-1凍結、Stage 1-2学習可能 |
| MLP Projector | Linear(1152→4096) → GELU → Linear(4096→4096) | ~8M, 学習可能 |
| LLM | LLM-JP-4-8B-Instruction-model | 8B |

## パイプライン概要

学習パイプラインは以下の順序で段階的に実行します:

```
phase1 (VLM事前学習)
  ├── Stage 1-1: 画像キャプション事前学習（Projectorのみ学習）
  └── Stage 1-2: 視覚指示チューニング（Projector + LLM学習）
        └─→ phase2 (LLMファインチューニング)
              ├── SFT: Qwen3-30Bからの知識蒸留
              └── DPO: Direct Preference Optimization
                    └─→ phase3 (ドメインファインチューニング)
                          ├── TAT-QA / ConvFinQA / FinQA
                          └── ドメイン固有QA
                                └─→ eval (評価)
                                      ├── GSM8K (数学)
                                      ├── JDocQA (文書QA)
                                      ├── JP Harness (金融MCQ)
                                      └── EDINET Bench (分類)
```

> [!WARNING]
> スクレイピングおよびデータ生成スクリプト（`scraping/`、`data-prepare/`）にはPythonの構文上の問題が存在する可能性があります。これらのスクリプトは参考実装として提供されています。

## ディレクトリ構成

| ディレクトリ | フェーズ | 目的 |
|------------|---------|------|
| `scraping/` | データ収集 | 日本の政府系サイト（内閣府、金融庁、財務省）からのPDFスクレイピング |
| `data-prepare/` | データ準備 | QAペア生成、ドメイン固有の金融QA |
| `phase1/` | VLM事前学習 | Stage 1-1 キャプション事前学習 + Stage 1-2 指示チューニング |
| `phase2/` | LLMファインチューニング | SFT（教師あり微調整）+ DPO（選好最適化） |
| `phase3/` | ドメインファインチューニング | 金融QA（TAT-QA, ConvFinQA, FinQA）+ ドメイン固有QA |
| `eval/` | 評価 | GSM8K, JDocQA, JP Harness (5タスク), EDINET Bench (3タスク) |

## 主要データセット

### 学習データセット

| データセット | フェーズ | ソース |
|------------|---------|--------|
| STAIR Captions (~330k, license_id=4) | Phase 1 Stage 1-1 | [shunk031/STAIR-Captions](https://huggingface.co/datasets/shunk031/STAIR-Captions) |
| OCR Dataset | Phase 1 Stage 1-1 | [Yana/ft-llm-2026-ocr-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-ocr-dataset) |
| QA Dataset | Phase 1 Stage 1-2 | [Yana/ft-llm-2026-qa-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-qa-dataset) |
| ja-vg-vqa-conversation (~90k) | Phase 1 Stage 1-2 | [llm-jp/ja-vg-vqa-conversation](https://huggingface.co/datasets/llm-jp/ja-vg-vqa-conversation) |
| SFT Reasoning Dataset | Phase 2 SFT | [Yana/ft-llm-2026-reasoning-sft](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-sft) |
| DPO Reasoning Dataset | Phase 2 DPO | [Yana/ft-llm-2026-reasoning-dpo](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-dpo) |
| Domain-specific QA | Phase 3 | [Yana/ft-llm-2026-domain-specific-qa](https://huggingface.co/datasets/Yana/ft-llm-2026-domain-specific-qa) |
| TAT-QA, ConvFinQA, FinQA | Phase 3 | [phase3/README.md](phase3/README.md) 参照 |

### 評価ベンチマーク

| ベンチマーク | タイプ | 言語 | ドメイン |
|------------|--------|------|---------|
| GSM8K | 数学推論 | 英語 | 一般 |
| JDocQA | 文書QA | 日本語 | 金融 |
| JP Harness (5タスク) | 多肢選択 | 日本語 | 金融 |
| EDINET Bench (3タスク) | 分類 | 日本語 | 金融 |

## クイックスタート

### 環境構築

- Python 3.10以上
- CUDA 12.1以上
- NVIDIA GPU 1枚以上（フルパイプラインにはH100 80GB推奨）

```bash
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows
pip install -r phase1/requirements.txt       # VLM事前学習
pip install -r phase3/requirements.txt       # ドメインファインチューニング
```

### パイプラインの実行 (Model B)

```bash
# 環境変数の設定
export LLM_PATH="/path/to/llm-jp-4-8b-instruct"
export VG_IMAGE_DIR="/path/to/visual_genome"
export HF_TOKEN="hf_xxxxx"

# Phase 1 Stage 1-1: キャプション + OCR事前学習（Projectorのみ）
python phase1/train_stage1_1.py \
    --llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --no_anyres \
    --output_dir ./outputs/modelB/phase1/stage1-1 \
    --ocr_mode huggingface \
    --batch_size 2 \
    --gradient_accumulation_steps 64 \
    --epochs 2 \
    --learning_rate 1e-3 \
    --warmup_ratio 0.03 \
    --max_seq_length 2048 \
    --mixed_precision bf16 \
    --save_steps 500 \
    --logging_steps 10

# Phase 1 Stage 1-2: インストラクション + QAチューニング（VE + Projector + LLM）
python phase1/train_stage1_2.py \
    --llm_path ./outputs/modelB/phase1/stage1-1/checkpoint-best \
    --base_llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --use_anyres \
    --vision_lr 2e-6 \
    --output_dir ./outputs/modelB/phase1/stage1-2 \
    --use_huggingface \
    --image_dir $VG_IMAGE_DIR \
    --batch_size 2 \
    --gradient_accumulation_steps 128 \
    --epochs 1 \
    --learning_rate 1e-5 \
    --warmup_ratio 0.03 \
    --max_seq_length 2048 \
    --mixed_precision bf16 \
    --use_lora \
    --lora_r 64 \
    --lora_alpha 128 \
    --save_steps 500 \
    --logging_steps 10

# LoRAマージ（Phase 1）
python phase2/merge_adapter.py \
    --base_model $LLM_PATH \
    --adapter_path ./outputs/modelB/phase1/stage1-2/checkpoint-best \
    --output_dir ./outputs/modelB/phase1/merged_llm \
    --torch_dtype bfloat16

cp ./outputs/modelB/phase1/stage1-2/checkpoint-best/mm_projector.bin \
   ./outputs/modelB/phase1/merged_llm/

# Phase 2 SFT
python phase2/SFT/train_sft.py \
    --base_model ./outputs/modelB/phase1/merged_llm \
    --hf_dataset Yana/ft-llm-2026-reasoning-sft \
    --output_dir ./outputs/modelB/phase2/SFT \
    --dataset_fraction 1.0 \
    --learning_rate 2e-4 \
    --global_batch_size 64 \
    --micro_batch_size 2 \
    --num_epochs 1 \
    --lora_r 32 \
    --lora_alpha 64 \
    --max_seq_length 2048 \
    --num_gpus 1 \
    --gradient_checkpointing \
    --warmup_ratio 0.03 \
    --save_steps 500

# Phase 2 マージ
python phase2/merge_adapter.py \
    --base_model ./outputs/modelB/phase1/merged_llm \
    --adapter_path ./outputs/modelB/phase2/SFT \
    --output_dir ./outputs/modelB/phase2/merged \
    --torch_dtype bfloat16

# Phase 3: ドメインファインチューニング（例: ConvFinQA）
python phase3/download_datasets.py --output_dir ./datasets --datasets all

python phase3/train_convfinqa.py \
    --llm_path ./outputs/modelB/phase2/merged \
    --data_path ./datasets/ConvFinQA/data.zip \
    --output_dir ./outputs/modelB/phase3/convfinqa \
    --data_format turn \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --epochs 3 \
    --learning_rate 5e-6 \
    --max_seq_length 2048 \
    --mixed_precision bf16 \
    --use_lora \
    --lora_r 16 \
    --lora_alpha 32 \
    --save_steps 500 \
    --logging_steps 10

# 評価
python eval/gsm8k/eval_gsm8k.py \
    --model_path ./outputs/modelB/phase2/merged \
    --output_dir ./eval_results/gsm8k \
    --n_shots 8 \
    --torch_dtype bf16
```

## ドキュメント

- [Phase 1: VLM事前学習](phase1/README.md)
- [Phase 2: LLMファインチューニング](phase2/README.md)
- [Phase 3: ドメインファインチューニング](phase3/README.md)
- [評価](eval/README.md)
- [VLM Build Guide（全パイプライン詳細）](VLM_BUILD_GUIDE.md)

## 注意事項

| 項目 | 詳細 |
|------|------|
| **チェックポイント / レジューム** | 全パイプラインはチェックポイントベースのレジュームに対応。同じコマンドの再実行で最後のチェックポイントから自動再開します。 |
| **データセットキャッシュ** | 学習スクリプトはトークン化済みデータを `.pkl` として保存します。データセット変更時はキャッシュを削除してください。 |
| **レート制限** | スクレイピングスクリプトには遅延（0.5 – 1.0 秒）が組み込まれています。サーバー過負荷防止のため値を下げないでください。 |
| **JDocQA 評価** | `eval/JDocQA/` は個別の README と評価スクリプトを備え、引き続き利用可能です。 |
| **プラットフォーム** | Windows 環境で開発・テスト済み。`python3` ではなく `python` を使用してください。 |

## ライセンス

本プロジェクトは [MIT License](./LICENSE) の下で公開されています。

---

<p align="center">
  <sub>❤️ <a href="https://llm-jp.github.io/tuning-competition/2026/feature.html">FT-LLM 2026 Competition</a> のために開発</sub>
</p>
