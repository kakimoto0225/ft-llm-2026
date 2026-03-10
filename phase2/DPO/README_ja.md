# DPO: Direct Preference Optimization

> [English README](./README.md)

モデルアライメント学習のための選好最適化。

## 概要

DPO (Direct Preference Optimization) は、正しい推論を不正確な推論より選好するよう学習することで、SFTモデルをさらに改善します。

**主な特徴**: デフォルトでは、データ蒸留と学習に利用可能なすべてのデータセット（`source` フォルダを含む）が使用されます。これにより、利用可能なすべてのデータソースを自動的に取り込む統合パイプラインが構築されます。

### 学習パイプライン

```
SFTモデル → DPOペア生成 → DPO学習 → 整合済みモデル
   ↓              ↓                      ↓
採用応答      不採用応答（合成）    選好学習
```

### 主な特徴

- **統合データセット処理**: すべてのデータセットを自動的に含む（デフォルトでsourceフォルダも含む）
- **合成不採用応答**: 否定例生成のための3つの戦略
- **選好学習**: 報酬モデルなしの直接最適化
- **LoRA効率化**: LoRAアダプターによるメモリ効率的な学習

本ディレクトリにはDPO学習用のスクリプトとデータ処理ツールが含まれています。

## ディレクトリ構成

```
DPO/
├── train_dpo.py              # メインDPO学習スクリプト
├── build_pairs.py            # SFTからDPOペアへの変換
├── create_dpo_pairs.py      # DPOペア生成ラッパー
├── synth_rejected.py        # 不採用応答の合成ロジック
├── distill_dpo_main.py      # DPO蒸留スクリプト
├── run_dpo.sh               # DPO学習実行スクリプト
└── README.md                # English README
```

## データ形式

### DPOデータ形式

DPO学習には、プロンプト、採用（望ましい）応答、不採用応答のペアが必要です:

```json
{
  "prompt": "<question>...</question>",
  "chosen": "<Problem>...</Problem><Thinking>Correct reasoning...</Thinking><Answer>Correct</Answer>",
  "rejected": "<Problem>...</Problem><Thinking>Incorrect reasoning...</Thinking><Answer>Incorrect</Answer>",
  "strategy": "omit_thinking"
}
```

### 不採用応答の合成戦略

`synth_rejected.py` は以下の戦略を使用して不採用応答を生成します:

- **omit_thinking**: `<Thinking>` タグを削除
- **tamper_thinking_numbers**: `<Thinking>` 内の数値を改ざん
- **tamper_answer**: `<Answer>` の値を不正な値に変更

## 学習の実行

### HuggingFaceデータセットを直接使用（推奨）

蒸留・ペア生成ステップをスキップし、事前作成済みのHuggingFaceデータセットを直接使用できます:

```bash
python train_dpo.py \
    --base_model /path/to/base_model \
    --sft_adapter /path/to/sft_adapter \
    --hf_dataset Yana/ft-llm-2026-reasoning-dpo \
    --output_dir /path/to/output \
    --num_gpus 4
```

データセット: [Yana/ft-llm-2026-reasoning-dpo](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-dpo) (130Kサンプル、`prompt`/`chosen`/`rejected` 形式)

### ローカルJSONLファイルを使用

```bash
python train_dpo.py \
    --base_model /path/to/base_model \
    --sft_adapter /path/to/sft_adapter \
    --data_file /path/to/dpo_data.jsonl \
    --output_dir /path/to/output \
    --num_gpus 4 \
    --learning_rate 5e-6 \
    --global_batch_size 32 \
    --micro_batch_size 1 \
    --num_epochs 1 \
    --beta 0.1
```

**注意:** DPO学習は `--sft_adapter` を通じて既存のSFTアダプターをロードします。新しいLoRA設定は作成しません -- `--lora_r` / `--lora_alpha` 引数はありません。

### 主なパラメータ

| パラメータ | 説明 | デフォルト |
|-----------|------|----------|
| `--base_model` | ベースモデルパス（必須） | - |
| `--sft_adapter` | SFTアダプターパス | `{REPO_ROOT}/phase2/outputs/Phase2/SFT` |
| `--hf_dataset` | HuggingFaceデータセット名（`--data_file` より優先） | None |
| `--data_file` | DPOデータファイル（JSONL形式） | `./output/train_dpo.jsonl` |
| `--output_dir` | 出力ディレクトリ | `{REPO_ROOT}/phase2/outputs/Phase2/DPO` |
| `--num_gpus` | 使用GPU数 | 4 |
| `--learning_rate` | 学習率 | 5e-6 |
| `--global_batch_size` | グローバルバッチサイズ | 32 |
| `--micro_batch_size` | マイクロバッチサイズ | 1 |
| `--num_epochs` | エポック数 | 1 |
| `--beta` | DPOベータパラメータ | 0.1 |
| `--max_length` | 最大シーケンス長 | 4096 |
| `--max_prompt_length` | 最大プロンプト長 | 1024 |
| `--max_steps` | 最大学習ステップ数（テスト用） | -1 |
| `--attn_implementation` | Attention実装 | `flash_attention_2` |

### 実行スクリプトの使用

```bash
bash run_dpo.sh
```

環境に合わせてスクリプト内のパスとパラメータ（GPU数、バッチサイズなど）を編集してください。

## データ準備

### SFT形式からDPO形式への変換

SFT形式のデータ（`messages` 形式）をDPO形式に変換するには:

```bash
python create_dpo_pairs.py \
    --input_sft_jsonl path/to/sft_data.jsonl \
    --output_dpo_jsonl path/to/dpo_data.jsonl \
    --seed 42 \
    --mix_weights "0.34,0.33,0.33" \
    --require_tags
```

### 完全なDPOデータパイプライン

教師モデルからのデータ蒸留を含む完全なワークフロー:

```bash
# 1. 教師モデルから推論を蒸留（デフォルトで全データセットを含む）
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/distilled_dpo.jsonl \
    --tensor_parallel_size 8 \
    --include_source  # sourceフォルダを含む（デフォルト: True）

# 2. DPOペアを生成
python create_dpo_pairs.py \
    --input_sft_jsonl ./output/distilled_dpo.jsonl \
    --output_dpo_jsonl ./output/train_dpo.jsonl

# 3. DPOモデルを学習（「学習の実行」セクションを参照）
python train_dpo.py \
    --base_model path/to/base_model \
    --data_file ./output/train_dpo.jsonl
```

### データセットソースのオプション

`distill_dpo_main.py` スクリプトは複数のデータセットソースを処理します:

```bash
# sourceフォルダを含む（デフォルト動作）
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/dpo_all.jsonl \
    --include_source

# sourceフォルダを除外（--excluded_datasetsを使用。
# --no-include_sourceはstore_trueアクションでは動作しないため。
# あるいは--include_sourceを省略）
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/dpo_no_source.jsonl \
    --excluded_datasets source

# 追加のデータセットを除外
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/dpo_filtered.jsonl \
    --excluded_datasets "dataset1" "dataset2"
```

## 学習ワークフロー

1. **ベースモデルの準備**
   - SFT学習済みモデルまたは事前学習済みモデルを使用

2. **データの準備**
   - DPO形式のデータ（`prompt`、`chosen`、`rejected`）を準備
   - 任意で、SFT形式からDPO形式に変換

3. **学習の実行**
   - `train_dpo.py` を実行
   - または `run_dpo.sh` を使用

4. **モデルの保存**
   - 学習済みモデルは `--output_dir` に保存
   - モデルはLoRAアダプターとして保存されます。ベースモデルとのマージが必要な場合は、別途マージ操作を実行してください

## 出力構造

```
output_dir/
├── adapter_config.json       # LoRA設定
├── adapter_model.safetensors # LoRA重み
├── tokenizer_config.json     # トークナイザー設定
└── ...
```

## トラブルシューティング

### よくある問題

1. **メモリ不足 (OOM)**
   - `--micro_batch_size` を削減（例: 1 → 0.5）
   - `--max_length` を削減（例: 4096 → 2048）

2. **学習が進まない**
   - `--learning_rate` を調整（例: 5e-6 → 1e-5）
   - `--beta` を調整（例: 0.1 → 0.2）

3. **データ形式エラー**
   - データファイルに `prompt`、`chosen`、`rejected` フィールドが含まれていることを確認
   - JSONL形式が正しいことを確認（各行が有効なJSON）

---

## 参考文献

### 研究論文

1. **DPO: Direct Preference Optimization**
   - Paper: https://arxiv.org/abs/2305.18290
   - Rafailov et al. (2023)
   - "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"

2. **LoRA: Low-Rank Adaptation**
   - Paper: https://arxiv.org/abs/2106.09685
   - Hu et al. (2021)

3. **RLHF（関連研究）**
   - Paper: https://arxiv.org/abs/2203.02155
   - Ouyang et al. (2022)
   - "Training language models to follow instructions with human feedback"

### データセット

| データセット | サイズ | ソース | ライセンス |
|-------------|--------|--------|-----------|
| OpenHermes 2.5 | 1M+ | Teknium | Apache 2.0 |
| UltraFeedback | 64K | OpenBMB | MIT |
| GSM8K | 7.5K | OpenAI | MIT |
| MATH | 12.5K | Hendrycks et al. | MIT |

### ツール

- [TRL](https://github.com/huggingface/trl) - DPO実装
- [vLLM](https://github.com/vllm-project/vllm) - 高速推論
- [PEFT](https://github.com/huggingface/peft) - LoRAアダプター
