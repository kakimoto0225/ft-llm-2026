# SFT: Supervised Fine-Tuning

> [English README](./README.md)

教師モデルからの知識蒸留によるファインチューニング。

## 概要

SFT (Supervised Fine-Tuning) は、大規模教師モデル（例: Qwen3-30B）から知識を蒸留し、より小さな生徒モデルを学習します。学習プロセスでは、XMLタグを使用した構造化された推論トレースを生成するようモデルを訓練します。

### 学習パイプライン

```
教師モデル → 蒸留 → 学習データ → SFT学習 → ファインチューニング済みモデル
```

### 主な特徴

- **vLLM統合**: テンソル並列による高速蒸留
- **マルチデータセット対応**: 10以上の数学データセットを自動処理
- **構造化出力**: `<Problem>`、`<Thinking>`、`<Answer>` タグを使用するようモデルを学習
- **LoRA効率化**: LoRAアダプターによるメモリ効率的なファインチューニング

## ディレクトリ構成

```
SFT/
├── train_sft.py          # メインSFT学習スクリプト
├── distill_main.py       # 蒸留スクリプト（教師 → 生徒、vLLM使用）
├── prompts.py            # プロンプトテンプレート
└── README.md             # English README
```

## データ形式

### SFTデータ形式

SFT学習には会話形式のデータが必要です:

```json
{
  "messages": [
    {"role": "user", "content": "<question>Math problem...</question>"},
    {"role": "assistant", "content": "<Problem>...</Problem><Thinking>Reasoning process...</Thinking><Answer>Answer</Answer>"}
  ]
}
```

## 学習の実行

### HuggingFaceデータセットを直接使用（推奨）

蒸留ステップをスキップし、事前作成済みのHuggingFaceデータセットを直接使用できます:

```bash
python train_sft.py \
    --base_model /path/to/base_model \
    --hf_dataset Yana/ft-llm-2026-reasoning-sft \
    --output_dir /path/to/output \
    --num_gpus 4
```

データセット: [Yana/ft-llm-2026-reasoning-sft](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-sft) (597Kサンプル、`messages` 形式)

### ローカルJSONLファイルを使用

```bash
python train_sft.py \
    --base_model /path/to/base_model \
    --data_file /path/to/sft_data.jsonl \
    --output_dir /path/to/output \
    --num_gpus 4 \
    --learning_rate 2e-4 \
    --global_batch_size 64 \
    --micro_batch_size 2 \
    --num_epochs 1
```

### 主なパラメータ

| パラメータ | 説明 | デフォルト |
|-----------|------|----------|
| `--base_model` | ベースモデルパス（必須） | - |
| `--hf_dataset` | HuggingFaceデータセット名（`--data_file` より優先） | None |
| `--data_file` | SFTデータファイル（JSONL形式） | `./output/train_sft.jsonl` |
| `--output_dir` | 出力ディレクトリ | `{REPO_ROOT}/phase2/outputs/Phase2/SFT` |
| `--num_gpus` | 使用GPU数 | 4 |
| `--learning_rate` | 学習率 | 2e-4 |
| `--global_batch_size` | グローバルバッチサイズ | 64 |
| `--micro_batch_size` | マイクロバッチサイズ | 2 |
| `--num_epochs` | エポック数 | 1 |
| `--lora_r` | LoRAランク | 32 |
| `--lora_alpha` | LoRAアルファ | 64 |
| `--max_seq_length` | 最大シーケンス長 | 4096 |
| `--eval_file` | 評価用データファイル（任意） | None |
| `--max_steps` | 最大学習ステップ数（テスト用） | -1 |
| `--report_to` | ログ出力先 (`none`, `wandb`, `tensorboard`) | `none` |

## データ蒸留

### 教師モデルからの蒸留

大規模教師モデルからデータを生成するには:

```bash
python distill_main.py \
    --model path/to/teacher_model \
    --output_file path/to/distilled_data.jsonl \
    --tensor_parallel_size 8 \
    --max_new_tokens 512
```

**主なオプション**:
- `--model`: 教師モデルのパス（必須）
- `--output_file`: 出力JSONLファイルパス（必須）
- `--dataset_base`: 入力データセットのベースディレクトリ（デフォルト: SFT/dataset）
- `--excluded_datasets`: 除外するデータセット（デフォルト: なし、全データセットを含む）
- `--tensor_parallel_size`: 並列推論のGPU数（デフォルト: 1）
- `--max_new_tokens`: 生成あたりの最大トークン数（デフォルト: 512）
- `--max_model_len`: モデルの最大コンテキスト長（デフォルト: 4096）
- `--enforce_eager`: デバッグ用にCUDAグラフキャプチャを無効化
- `--limit_per_dataset`: データセットあたりのサンプル数上限（テスト用）

### 利用可能なデータセット

蒸留スクリプトはデフォルトで `SFT/dataset/` 内のすべての数学データセットを処理します:

利用可能なデータセット:
- `gsm8k/`: Grade School Math 8K
- `math/`: MATH コンペ問題
- `hendrycks/`: MATH データセットバリアント
- `svamp/`: Simple Variations of Math Problems
- `aqua/`: Algebra Question Answering
- `math_instruct/`: 数学インストラクションデータセット
- `mgsm_ja/`: Multilingual GSM8K（日本語）
- `openr1_math/`: OpenR1 Math データセット
- `orca_math/`: Orca Math データセット
- `numina_math/`: Numina Math データセット
- `open_math_reasoning/`: Open Math Reasoning データセット

**注意:** デフォルトですべてのデータセットが含まれます。特定のデータセットを除外する場合は `--excluded_datasets` を使用してください。

## 学習ワークフロー

1. **ベースモデルの準備**
   - 事前学習済みモデルまたはPhase 2のチェックポイントを使用

2. **データの準備**
   - SFT形式のデータ（`messages` 形式）を準備
   - 任意で、教師モデルから蒸留データを生成

3. **学習の実行**
   - `train_sft.py` を実行
   - 環境に合わせてパラメータを調整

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
   - `--micro_batch_size` を削減
   - `--max_seq_length` を削減
   - `--lora_r` を削減

2. **学習が進まない**
   - `--learning_rate` を調整
   - データ品質を確認

3. **データ形式エラー**
   - データファイルに `messages` フィールドが含まれていることを確認
   - JSONL形式が正しいことを確認

---

## 参考文献

### 研究論文

1. **LoRA: Low-Rank Adaptation**
   - Paper: https://arxiv.org/abs/2106.09685
   - Hu et al. (2021)

2. **Qwen Technical Report**
   - Paper: https://arxiv.org/abs/2309.16609
   - Model: https://huggingface.co/Qwen

3. **GSM8K Benchmark**
   - Paper: https://arxiv.org/abs/2110.14168
   - Dataset: https://github.com/openai/grade-school-math

### データセット

| データセット | サイズ | ソース | ライセンス |
|-------------|--------|--------|-----------|
| GSM8K | 7.5K | OpenAI | MIT |
| MATH | 12.5K | Hendrycks et al. | MIT |
| SVAMP | 1K | Patel et al. | MIT |
| AQUA | 100K | Ling et al. | Apache 2.0 |
| Math Instruct | 262K | Community | Various |

### ツール

- [vLLM](https://github.com/vllm-project/vllm) - 高速推論エンジン
- [TRL](https://github.com/huggingface/trl) - 学習ライブラリ
- [PEFT](https://github.com/huggingface/peft) - パラメータ効率的ファインチューニング
