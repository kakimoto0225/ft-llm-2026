# VLM Build Guide — 2 Vision Encoder Variants

2種類のVision Encoderを用いた日本語VLMの構築ガイド。
1台の **H100 SXM (80GB)** で全パイプラインを順次実行する想定。

---

## 1. 概要

### 1.1 モデル比較

| | Model A (CLIP-Japanese) | Model B (SigLIP-v2 SO400M) |
|---|---|---|
| **Model ID** | `line-corporation/clip-japanese-base-v2` | `google/siglip2-so400m-patch14-384` |
| **アーキテクチャ** | CLYP (EVA02 backbone via timm) | SigLIP-v2 |
| **hidden_size** | 768 (backbone) / 256 (neck out) | 1152 |
| **image_size** | 224 | 384 |
| **patch_size** | 16 | 14 |
| **AnyRes-9 tokens** | 9 (CLIP mode: 1 token/crop) | 729×9 = 6,561 |
| **Stage 1-1** | AnyRes ON, Projector only | AnyRes OFF (729 tokens), Projector only |
| **Stage 1-2** | AnyRes ON, Projector + LLM | AnyRes ON (6,561 tokens), VE + Projector + LLM |
| **Projector** | Linear(768→4096)→GELU→Linear(4096→4096) | Linear(1152→4096)→GELU→Linear(4096→4096) |
| **trust_remote_code** | 必須 (True) | 不要 |
| **追加依存** | `timm` | なし |

> **Note**: Model A はCLIPモードのため、各cropから1つの特徴ベクトルのみ出力される（計9トークン）。
> Model B はSigLIPモードで各cropから729パッチを出力する（計6,561トークン）。
> LLaVA-OneVision準拠で、Model B の Stage 1-1 は AnyRes OFF（ベース解像度のみ、729トークン）、Stage 1-2 は AnyRes ON。

### 1.2 パイプライン全体図

```
[ローカルLLM ($LLM_PATH)]
       │
Phase1 Stage1-1 ──→ outputs/$MODEL/phase1/stage1-1/
  (projector only)    └── mm_projector.bin
       │
Phase1 Stage1-2 ──→ outputs/$MODEL/phase1/stage1-2/
  (projector+LLM)    ├── mm_projector.bin
       │              └── adapter_model.safetensors (LoRA)
       │
merge_adapter.py ──→ outputs/$MODEL/phase1/merged_llm/
       │              └── model.safetensors (完全マージ済みLLM)
       │
Phase2 SFT ────────→ outputs/$MODEL/phase2/SFT/
  (HF dataset)       └── adapter_model.safetensors
       │
merge_adapter.py ──→ outputs/$MODEL/phase2/merged/
       │              └── model.safetensors (最終LLM)
       │
Phase3 ConvFinQA ──→ outputs/$MODEL/phase3/convfinqa/
Phase3 FinQA ──────→ outputs/$MODEL/phase3/finqa/
Phase3 TAT-QA ─────→ outputs/$MODEL/phase3/tatqa/
Phase3 domain_qa ──→ outputs/$MODEL/phase3/domain_qa/
  (VLM: projector      └── 最終VLMチェックポイント
   + vision tower
   + merged LLM)
       │
Evaluation ────────→ eval_results/$MODEL/
  (run_all.py)
```

---

## 2. 環境構築

### 2.1 Python依存パッケージ

```bash
# PyTorch (CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Phase 1 依存
pip install -r phase1/requirements.txt

# Phase 3 依存
pip install -r phase3/requirements.txt

# Phase 2 依存 (手動)
pip install trl>=0.8.0 peft>=0.10.0 datasets>=2.19.0

# Model A 追加依存
pip install timm
```

### 2.2 確認

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
# → NVIDIA H100 SXM
```

---

## 3. 事前準備

### 3.1 変数定義

以下の変数をシェルで定義する（実際のパスに置き換えること）:

```bash
export LLM_PATH="/root/v4-8b-decay2m-ipt_v3.1-instruct4"      # ローカルLLMのパス
export REPO_ROOT="$(pwd)"                     # リポジトリルート
export HF_TOKEN="hf_xxxxx"                    # HuggingFace トークン
```

### 3.2 Vision Encoder

Vision Encoder は HuggingFace から自動ダウンロードされる。事前ダウンロードは不要。

### 3.3 Visual Genome 画像（Stage 1-2 用）

Stage 1-2 では `llm-jp/ja-vg-vqa-conversation`（約98k件のマルチターンVQA）を使用する。
このデータセットの画像は HuggingFace に含まれて**いない**ため、Visual Genome の画像を事前にダウンロードする必要がある。

```bash
# ダウンロード先ディレクトリ
export VG_IMAGE_DIR="root/data/visual_genome"
mkdir -p $VG_IMAGE_DIR

# Visual Genome Part 1 (VG_100K): ~14GB
wget -P $VG_IMAGE_DIR https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip
unzip $VG_IMAGE_DIR/images.zip -d $VG_IMAGE_DIR
# → $VG_IMAGE_DIR/VG_100K/

# Visual Genome Part 2 (VG_100K_2): ~6GB
wget -P $VG_IMAGE_DIR https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip
unzip $VG_IMAGE_DIR/images2.zip -d $VG_IMAGE_DIR
# → $VG_IMAGE_DIR/VG_100K_2/

# 確認
ls $VG_IMAGE_DIR/VG_100K/ | head -5
ls $VG_IMAGE_DIR/VG_100K_2/ | head -5
```

ダウンロード後のディレクトリ構造:
```
$VG_IMAGE_DIR/
├── VG_100K/       (~50k images)
│   ├── 2316104.jpg
│   ├── ...
└── VG_100K_2/     (~58k images)
    ├── 2395966.jpg
    ├── ...
```

> Stage 1-2 コマンドに `--image_dir $VG_IMAGE_DIR` を指定する。
> `--image_dir` を省略した場合、`llm-jp/ja-vg-vqa-conversation` は自動的にスキップされ、
> `Yana/ft-llm-2026-qa-dataset` のみで学習が行われる。

### 3.4 Stage 1-2 で使用されるデータセット

| データセット | ソース | 画像 | 用途 |
|---|---|---|---|
| `Yana/ft-llm-2026-qa-dataset` | HuggingFace 自動DL | 埋め込み済み | 文書QA (De/Dr) |
| `llm-jp/ja-vg-vqa-conversation` | HuggingFace 自動DL | **VG画像が必要** | マルチターンVQA (~98k件) |
| `SakanaAI/JA-VG-VQA-500` | HuggingFace 自動DL | 埋め込み済み | VQA (~1.5k件) |

---

## 4. Model A パイプライン (`line-corporation/clip-japanese-base-v2`)

### 4.1 Phase 1 Stage 1-1 — Projector学習

Caption + OCR データで MLP Projector のみを学習。Vision Encoder と LLM は凍結。

```bash
python phase1/train_stage1_1.py \
    --llm_path $LLM_PATH \
    --vision_tower line-corporation/clip-japanese-base-v2 \
    --output_dir ./outputs/modelA/phase1/stage1-1 \
    --ocr_mode huggingface \
    --batch_size 2 \
    --gradient_accumulation_steps 64 \
    --epochs 2 \
    --learning_rate 1e-3 \
    --warmup_ratio 0.03 \
    --max_seq_length 2048 \
    --mixed_precision bf16 \
    --no_verify_siglip \
    --save_steps 500 \
    --logging_steps 10
```

> **`--no_verify_siglip`**: Model A は SigLIP ではないため、SigLIP 固有の検証をスキップする。

### 4.2 Phase 1 Stage 1-2 — Projector + LLM LoRA学習

Instruction + QA データで Projector と LLM (LoRA) を学習。
`--image_dir` で Visual Genome 画像を指定し、`llm-jp/ja-vg-vqa-conversation` も利用する。

```bash
python phase1/train_stage1_2.py \
    --llm_path ./outputs/modelA/phase1/stage1-1/checkpoint-best \
    --base_llm_path $LLM_PATH \
    --vision_tower line-corporation/clip-japanese-base-v2 \
    --output_dir ./outputs/modelA/phase1/stage1-2 \
    --use_huggingface \
    --image_dir $VG_IMAGE_DIR \
    --batch_size 2 \
    --gradient_accumulation_steps 128 \
    --epochs 1 \
    --learning_rate 2e-5 \
    --warmup_ratio 0.03 \
    --max_seq_length 2048 \
    --mixed_precision bf16 \
    --use_lora \
    --lora_r 64 \
    --lora_alpha 128 \
    --save_steps 500 \
    --logging_steps 10
```

> `--llm_path`: Stage 1-1 チェックポイント（tokenizer + mm_projector.bin の読み込み元）。
> `--base_llm_path $LLM_PATH`: LLM本体の重み。Stage 1-1 では LLM は凍結のため保存されないので、別途指定が必要。
> `--image_dir $VG_IMAGE_DIR`: VG画像のパス（セクション 3.3 参照）。省略すると `ja-vg-vqa-conversation` が使用されない。

### 4.3 LoRA マージ (Phase 1)

Stage 1-2 で学習した LoRA アダプタをベースLLMにマージ。

```bash
python phase2/merge_adapter.py \
    --base_model $LLM_PATH \
    --adapter_path ./outputs/modelA/phase1/stage1-2/checkpoint-best \
    --output_dir ./outputs/modelA/phase1/merged_llm \
    --torch_dtype bfloat16
```

> マージ後、`mm_projector.bin` を手動でコピーする:
> ```bash
> cp ./outputs/modelA/phase1/stage1-2/checkpoint-best/mm_projector.bin \
>    ./outputs/modelA/phase1/merged_llm/
> ```

### 4.3a Phase 1 VLM アップロード (任意)

Phase 1 完了時点の VLM を HuggingFace にアップロード。

```bash
python phase2/upload_vlm.py \
    --base_model ./outputs/modelA/phase1/merged_llm \
    --vlm_checkpoint ./outputs/modelA/phase1/stage1-2/checkpoint-best \
    --output_dir ./outputs/modelA/phase1/vlm_merged \
    --repo_name compass-vlm-modelA-phase1 \
    --hf_token $HF_TOKEN
```

> Model A は Vision Tower が凍結のため `vision_tower/` は含まれない。
> 推論時は `line-corporation/clip-japanese-base-v2` を HuggingFace から直接ロードする。

### 4.4 Phase 2 SFT

HuggingFace データセットを使った Supervised Fine-Tuning。
`--dataset_fraction` でデータセットの使用割合を指定可能（デフォルト: 1.0 = 全量）。

```bash
python phase2/SFT/train_sft.py \
    --base_model ./outputs/modelA/phase1/merged_llm \
    --hf_dataset Yana/ft-llm-2026-reasoning-sft \
    --output_dir ./outputs/modelA/phase2/SFT \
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
```

> **`--dataset_fraction`**: `0.5` にすると 597K の 50% (約 299K) のみで学習。時間短縮に有効。

### 4.5 Phase 2 マージ

SFT アダプタをベースモデルにマージ。

```bash
python phase2/merge_adapter.py \
    --base_model ./outputs/modelA/phase1/merged_llm \
    --adapter_path ./outputs/modelA/phase2/SFT \
    --output_dir ./outputs/modelA/phase2/merged \
    --torch_dtype bfloat16
```

### 4.5a Phase 2 VLM アップロード (任意)

Phase 2 SFT マージ後の VLM をアップロード。

```bash
python phase2/upload_vlm.py \
    --base_model ./outputs/modelA/phase2/merged \
    --vlm_checkpoint ./outputs/modelA/phase1/stage1-2/checkpoint-best \
    --output_dir ./outputs/modelA/phase2/vlm_merged \
    --repo_name compass-vlm-modelA-phase2 \
    --hf_token $HF_TOKEN
```

### 4.6 Phase 3 データセットダウンロード

```bash
python phase3/download_datasets.py \
    --output_dir ./datasets \
    --datasets all
```

### 4.7 Phase 3 ConvFinQA

```bash
python phase3/train_convfinqa.py \
    --llm_path ./outputs/modelA/phase2/merged \
    --data_path ./datasets/ConvFinQA/data.zip \
    --output_dir ./outputs/modelA/phase3/convfinqa \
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
```

### 4.8 Phase 3 FinQA

```bash
python phase3/train_finqa.py \
    --llm_path ./outputs/modelA/phase2/merged \
    --data_path ./datasets/FinQA/dataset \
    --output_dir ./outputs/modelA/phase3/finqa \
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
```

### 4.9 Phase 3 TAT-QA

```bash
python phase3/train_tatqa.py \
    --llm_path ./outputs/modelA/phase2/merged \
    --data_path ./datasets/TAT-QA/dataset \
    --output_dir ./outputs/modelA/phase3/tatqa \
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
```

### 4.10 Phase 3 Domain QA (VLM)

VLM全体（Projector + LLM）をドメイン固有QAでファインチューニング。

```bash
python phase3/train_domain_qa.py \
    --llm_path ./outputs/modelA/phase1/merged_llm \
    --vision_tower line-corporation/clip-japanese-base-v2 \
    --adapter_path ./outputs/modelA/phase2/merged \
    --output_dir ./outputs/modelA/phase3/domain_qa \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --epochs 3 \
    --learning_rate 5e-6 \
    --max_seq_length 2048 \
    --mixed_precision bf16 \
    --use_lora \
    --lora_r 16 \
    --lora_alpha 32 \
    --dpi 150 \
    --save_steps 500 \
    --logging_steps 10
```

### 4.10a Phase 3 VLM アップロード

Phase 3 Domain QA の LoRA をマージし、最終 VLM をアップロード。

```bash
# Domain QA LoRA をマージ
python phase2/merge_adapter.py \
    --base_model ./outputs/modelA/phase2/merged \
    --adapter_path ./outputs/modelA/phase3/domain_qa \
    --output_dir ./outputs/modelA/phase3/merged \
    --torch_dtype bfloat16

# 最終 VLM アップロード
python phase2/upload_vlm.py \
    --base_model ./outputs/modelA/phase3/merged \
    --vlm_checkpoint ./outputs/modelA/phase1/stage1-2/checkpoint-best \
    --output_dir ./outputs/modelA/phase3/vlm_merged \
    --repo_name compass-vlm-modelA \
    --hf_token $HF_TOKEN
```

### 4.11 評価

```bash
python eval/run_all.py \
    --model_path ./outputs/modelA/phase2/merged \
    --output_dir ./eval_results/modelA \
    --include_vlm \
    --vision_tower_name line-corporation/clip-japanese-base-v2 \
    --llm_name_or_path ./outputs/modelA/phase1/merged_llm \
    --use_chat_template \
    --torch_dtype bf16
```

---

## 5. Model B パイプライン (`google/siglip2-so400m-patch14-384`)

Model A と同一構成。`--vision_tower` と出力ディレクトリのみ異なる。
LLaVA-OneVision準拠で、Stage 1-1 は AnyRes OFF（ベース解像度のみ）、Stage 1-2 は AnyRes ON + VE学習。

### 5.1 Phase 1 Stage 1-1 (AnyRes OFF, Projector only)

```bash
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
```

> Model B は SigLIP-v2 なので `--no_verify_siglip` は不要。
> `--no_anyres` で AnyRes を無効化し、ベース解像度（729トークン）のみで学習。

### 5.2 Phase 1 Stage 1-2 (AnyRes ON, VE + Projector + LLM)

```bash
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
```

> `--use_anyres` で AnyRes-9 を有効化。`--vision_lr 2e-6` で VE も低学習率で学習。
> `--base_llm_path $LLM_PATH`: LLM本体の重み。`--llm_path` は Stage 1-1 チェックポイント（projector + tokenizer）。
> `--image_dir $VG_IMAGE_DIR`: VG画像のパス（セクション 3.3 参照）。

### 5.3 LoRA マージ (Phase 1)

```bash
python phase2/merge_adapter.py \
    --base_model $LLM_PATH \
    --adapter_path ./outputs/modelB/phase1/stage1-2/checkpoint-best \
    --output_dir ./outputs/modelB/phase1/merged_llm \
    --torch_dtype bfloat16

cp ./outputs/modelB/phase1/stage1-2/checkpoint-best/mm_projector.bin \
   ./outputs/modelB/phase1/merged_llm/
```

### 5.3a Phase 1 VLM アップロード (任意)

Phase 1 完了時点の VLM を HuggingFace にアップロード。
Model B は Vision Tower を学習しているため、`vision_tower/` も含まれる。

```bash
python phase2/upload_vlm.py \
    --base_model ./outputs/modelB/phase1/merged_llm \
    --vlm_checkpoint ./outputs/modelB/phase1/stage1-2/checkpoint-best \
    --vision_tower_dir ./outputs/modelB/phase1/stage1-2/checkpoint-best/vision_tower \
    --output_dir ./outputs/modelB/phase1/vlm_merged \
    --repo_name compass-vlm-modelB-phase1 \
    --hf_token $HF_TOKEN
```

### 5.4 Phase 2 SFT

```bash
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
```

> **`--dataset_fraction`** でデータ使用割合を変更可能:
> ```bash
> --dataset_fraction 0.5   # 50% (約299K samples, ~4,700 steps)
> --dataset_fraction 0.3   # 30% (約179K samples, ~2,800 steps)
> --dataset_fraction 0.1   # 10% (約60K samples,  ~930 steps)
> ```

### 5.5 Phase 2 マージ

```bash
python phase2/merge_adapter.py \
    --base_model ./outputs/modelB/phase1/merged_llm \
    --adapter_path ./outputs/modelB/phase2/SFT \
    --output_dir ./outputs/modelB/phase2/merged \
    --torch_dtype bfloat16
```

### 5.5a Phase 2 VLM アップロード (任意)

Phase 2 SFT マージ後の VLM をアップロード。

```bash
python phase2/upload_vlm.py \
    --base_model ./outputs/modelB/phase2/merged \
    --vlm_checkpoint ./outputs/modelB/phase1/stage1-2/checkpoint-best \
    --vision_tower_dir ./outputs/modelB/phase1/stage1-2/checkpoint-best/vision_tower \
    --output_dir ./outputs/modelB/phase2/vlm_merged \
    --repo_name compass-vlm-modelB-phase2 \
    --hf_token $HF_TOKEN
```

### 5.6 Phase 3 データセットダウンロード

4.6 と同じ（共通データセット）。既にダウンロード済みならスキップ。

```bash
python phase3/download_datasets.py --output_dir ./datasets --datasets all
```

### 5.7 Phase 3 ConvFinQA

```bash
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
```

### 5.8 Phase 3 FinQA

```bash
python phase3/train_finqa.py \
    --llm_path ./outputs/modelB/phase2/merged \
    --data_path ./datasets/FinQA/dataset \
    --output_dir ./outputs/modelB/phase3/finqa \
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
```

### 5.9 Phase 3 TAT-QA

```bash
python phase3/train_tatqa.py \
    --llm_path ./outputs/modelB/phase2/merged \
    --data_path ./datasets/TAT-QA/dataset \
    --output_dir ./outputs/modelB/phase3/tatqa \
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
```

### 5.10 Phase 3 Domain QA (VLM)

```bash
python phase3/train_domain_qa.py \
    --llm_path ./outputs/modelB/phase1/merged_llm \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --adapter_path ./outputs/modelB/phase2/merged \
    --output_dir ./outputs/modelB/phase3/domain_qa \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --epochs 3 \
    --learning_rate 5e-6 \
    --max_seq_length 2048 \
    --mixed_precision bf16 \
    --use_lora \
    --lora_r 16 \
    --lora_alpha 32 \
    --dpi 150 \
    --save_steps 500 \
    --logging_steps 10
```

### 5.10a Phase 3 VLM アップロード

Phase 3 Domain QA の LoRA をマージし、最終 VLM をアップロード。

```bash
# Domain QA LoRA をマージ
python phase2/merge_adapter.py \
    --base_model ./outputs/modelB/phase2/merged \
    --adapter_path ./outputs/modelB/phase3/domain_qa \
    --output_dir ./outputs/modelB/phase3/merged \
    --torch_dtype bfloat16

# 最終 VLM アップロード
python phase2/upload_vlm.py \
    --base_model ./outputs/modelB/phase3/merged \
    --vlm_checkpoint ./outputs/modelB/phase1/stage1-2/checkpoint-best \
    --vision_tower_dir ./outputs/modelB/phase1/stage1-2/checkpoint-best/vision_tower \
    --output_dir ./outputs/modelB/phase3/vlm_merged \
    --repo_name compass-vlm-modelB \
    --hf_token $HF_TOKEN
```

### 5.11 評価

```bash
python eval/run_all.py \
    --model_path ./outputs/modelB/phase2/merged \
    --output_dir ./eval_results/modelB \
    --include_vlm \
    --vision_tower_name google/siglip2-so400m-patch14-384 \
    --llm_name_or_path ./outputs/modelB/phase1/merged_llm \
    --use_chat_template \
    --torch_dtype bf16
```

---

## 6. ハイパーパラメータまとめ (1x H100 SXM 80GB)

| Phase | batch_size | grad_accum | effective_batch | 備考 |
|-------|-----------|-----------|----------------|------|
| Phase1 s1-1 | 2 | 64 | 128 | Projector only → 低VRAM |
| Phase1 s1-2 | 2 | 128 | 256 | LoRA + Projector |
| Phase2 SFT | 2 (micro) | 32 (auto) | 64 (global) | QLoRA 4-bit, `num_gpus=1` |
| Phase3 text | 2 | 8 | 16 | LoRA |
| Phase3 domain_qa | 2 | 8 | 16 | VLM + LoRA |

### `--dataset_fraction` によるSFT時間短縮

Phase 2 SFT (597K samples) がパイプライン最大のボトルネック。
`--dataset_fraction` で使用割合を調整してトレードオフ可能:

| fraction | samples | 推定steps (eff_batch=64) |
|----------|---------|------------------------|
| 1.0 | 597K | ~9,300 |
| 0.5 | 299K | ~4,700 |
| 0.3 | 179K | ~2,800 |
| 0.1 | 60K | ~930 |

---

## 7. トラブルシューティング

### Model A: `AutoImageProcessor` エラー

CLYP モデルは `AutoImageProcessor` の auto_map を持たないため、以下のようなエラーが出る場合がある:

```
ValueError: Unrecognized image processor in ...
```

`vision_encoder.py` に組み込まれたフォールバック機能により、自動的に `CLIPImageProcessor` が使用される。
手動で対処する必要はない。

### Model A: `trust_remote_code` 警告

CLYP はカスタムモデルのため `trust_remote_code=True` が必要。
`vision_encoder.py` では自動的に設定されている。

### Phase 3 Domain QA: VLM読み込み失敗

`mm_projector.bin` が `llm_path` ディレクトリに存在しない場合、通常の CausalLM として読み込まれる。
VLM として読み込むには、Phase 1 Stage 1-2 のチェックポイントまたはマージ後のディレクトリに `mm_projector.bin` が含まれている必要がある。

### チェックポイントからの再開

全パイプラインはチェックポイントベースの再開をサポート。
同じコマンドを再実行すれば、最後のチェックポイントから自動再開される。

### VRAM不足 (OOM)

- `batch_size` を 1 に下げ、`gradient_accumulation_steps` を倍にして effective batch size を維持
- `--gradient_checkpointing` が有効になっていることを確認
- Phase 2 SFT は QLoRA (4-bit量子化) がデフォルトで有効
- それでもOOMの場合は `max_seq_length` を 1024 に下げる

### データセットキャッシュ

学習スクリプトはトークナイズ済みデータを `.pkl` ファイルとしてキャッシュする。
データセットを変更した場合はキャッシュファイルを削除すること:

```bash
find ./outputs -name "*.pkl" -delete
```

### Dry-run テスト

本番実行前に少ステップで動作確認:

```bash
# Model A
python phase1/train_stage1_1.py \
    --llm_path $LLM_PATH \
    --vision_tower line-corporation/clip-japanese-base-v2 \
    --output_dir /tmp/dryrun_modelA \
    --ocr_mode huggingface \
    --no_verify_siglip \
    --max_steps 2

# Model B
python phase1/train_stage1_1.py \
    --llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --no_anyres \
    --output_dir /tmp/dryrun_modelB \
    --ocr_mode huggingface \
    --max_steps 2
```
