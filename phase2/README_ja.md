# Phase 2: LLMファインチューニング

> [English README](./README.md)

Supervised Fine-Tuning (SFT) と Direct Preference Optimization (DPO) による数学的推論能力の強化。

Phase 2（SFT/DPO）は、[柿本源心](https://github.com/kakimoto0225)が主に実装・実行を行いました。

共著リポジトリもご参照ください: [AtsushiYanaigsawa768/ft-llm-2026](https://github.com/AtsushiYanaigsawa768/ft-llm-2026)

> **注意:** データ生成・蒸留スクリプト（ステップ0）は、APIの変更や依存関係の問題により、正常に動作しない可能性があります。代替として、HuggingFace上に生成済みデータセットが利用可能です。

### 生成済みデータセット（推奨）

蒸留を実行する代わりに、生成済みデータセットを直接使用できます:

| データセット | URL | 用途 |
|-------------|-----|------|
| SFTデータセット | [Yana/ft-llm-2026-reasoning-sft](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-sft) | SFT学習データ |
| DPOデータセット | [Yana/ft-llm-2026-reasoning-dpo](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-dpo) | DPO学習データ |

## 概要

Phase 2 は、2段階の学習プロセスを通じてLLM-JP-4-8B-Instruction-modelの数学的推論能力を向上させることに焦点を当てています:

1. **SFT (Supervised Fine-Tuning)**: 教師モデルから蒸留されたデータを用いて、詳細な推論パスを生成できるようモデルを学習
2. **DPO (Direct Preference Optimization)**: 正しい推論を不正確な推論より選好するようモデルをさらに整合

### 学習パイプライン

```mermaid
graph TD
    A[ベースモデル] --> B[ステップ 0: データ蒸留]
    B --> C[教師モデルが推論トレースを生成]
    C --> D[ステップ 1: SFT 学習]
    D --> E[SFT モデル]
    E --> F[ステップ 2: DPO ペア生成]
    F --> G[ステップ 3: DPO 学習]
    G --> H[最終モデル]
    H --> I[評価]
```

### 主な特徴

- **知識蒸留**: 大規模教師モデル（Qwen3-30B）からの推論抽出
- **統合データセット処理**: 利用可能なすべてのデータセットを自動処理
- **柔軟な設定**: 特定のデータセットの包含/除外が容易
- **LoRA適応**: Low-Rank Adaptationによる効率的なファインチューニング
- **本番環境対応**: クラスタ環境向けPBSジョブスクリプト

## ディレクトリ構成

```
phase2/
├── README.md               # English README
│
├── SFT/                   # Supervised Fine-Tuning
│   ├── README.md
│   ├── train_sft.py          # メイン学習スクリプト
│   ├── distill_main.py       # 教師モデルからの知識蒸留
│   ├── prompts.py            # プロンプトテンプレート
│   ├── dataset/              # 学習データセット（シンボリックリンク）
│   │   ├── gsm8k/
│   │   ├── math/
│   │   ├── hendrycks/
│   │   ├── svamp/
│   │   ├── aqua/
│   │   ├── math_instruct/
│   │   ├── mgsm_ja/
│   │   ├── openr1_math/
│   │   ├── orca_math/
│   │   ├── numina_math/
│   │   └── open_math_reasoning/  # デフォルトで含まれる
│   └── output/               # 生成された蒸留データ
│
├── DPO/                   # Direct Preference Optimization
│   ├── README.md
│   ├── train_dpo.py          # メイン学習スクリプト
│   ├── distill_dpo_main.py   # DPO用知識蒸留
│   ├── build_pairs.py        # SFT → DPOペア変換
│   ├── create_dpo_pairs.py   # DPOペア生成ラッパー
│   ├── synth_rejected.py     # 不採用応答の合成
│   ├── run_dpo.sh            # PBSジョブスクリプト
│   ├── dataset/              # DPOデータセット（シンボリックリンク）
│   │   ├── source/           # ソースデータセット（デフォルトで含まれる）
│   │   │   ├── openhermes_dpo/
│   │   │   └── ultrafeedback/
│   │   ├── gsm8k/
│   │   ├── math/
│   │   ├── hendrycks/
│   │   ├── svamp/
│   │   └── aqua/
│   └── output/               # 生成されたDPOペア
│
└── outputs/               # 学習出力（gitignored）
    └── Phase2/
        ├── SFT/              # SFT LoRAアダプター
        └── DPO/              # DPO LoRAアダプター
```

## クイックスタート

### 前提条件

**システム要件:**
- Python 3.10+
- CUDA 11.8+
- マルチGPUシステム推奨（4-8 GPU）
- 8Bモデルに80GB以上のGPU VRAM（またはLoRA使用）

**ABCI環境:**
- グループアクセス設定済み
- PBSジョブ投入権限

### インストール

1. **phase2ディレクトリに移動:**
```bash
cd phase2
```

2. **環境セットアップ:**
```bash
python -m venv venv
source venv/bin/activate
pip install torch transformers trl peft bitsandbytes datasets accelerate
pip install vllm  # 蒸留用
```

### クイック学習テスト

**SFTクイックテスト:**
```bash
cd SFT
python train_sft.py \
    --base_model path/to/base_model \
    --data_file ./output/distilled_sft.jsonl \
    --output_dir ./test_output \
    --num_epochs 1 \
    --max_steps 10  # 限定ステップでクイックテスト
```

## 完全なワークフロー

### ステップ 0: データ蒸留（任意）

大規模教師モデルを使用して学習データを生成します。

#### SFTデータ蒸留

**全数学データセットを処理（デフォルトで全データセット含む）:**

```bash
cd SFT

python distill_main.py \
    --model path/to/teacher_model \
    --output_file ./output/distilled_sft.jsonl \
    --tensor_parallel_size 8 \
    --max_new_tokens 512
```

**利用可能なデータセット:**
| データセット | 説明 | サイズ | 状態 |
|-------------|------|--------|------|
| `gsm8k` | Grade School Math 8K | 7,473 | 含む |
| `math` | MATH コンペ問題 | 7,500 | 含む |
| `hendrycks` | MATH データセットバリアント | 12,500 | 含む |
| `svamp` | 簡単な数学問題 | 1,000 | 含む |
| `aqua` | 代数問題 | 100,000 | 含む |
| `math_instruct` | 数学インストラクションデータセット | 262,000 | 含む |
| `mgsm_ja` | 日本語 GSM8K | 250 | 含む |
| `openr1_math` | OpenR1 Math | 10,000 | 含む |
| `orca_math` | Orca Math | 200,000 | 含む |
| `numina_math` | Numina Math | 50,000 | 含む |
| `open_math_reasoning` | 数学推論 | 100,000 | 含む |

**主なオプション:**
```bash
--model path/to/teacher_model          # 教師モデルパス（必須）
--output_file ./output/distilled.jsonl # 出力ファイル
--dataset_base ./dataset               # データセットディレクトリ
--excluded_datasets dataset_name       # 除外するデータセット（デフォルト: なし）
--tensor_parallel_size 8               # GPU数
--max_new_tokens 512                   # 最大生成長
--max_model_len 4096                   # 最大コンテキスト長
--limit_per_dataset 1000               # データセットあたりの上限（テスト用）
```

**詳細な手順は [SFT/README.md](SFT/README.md) を参照**

---

#### DPOデータ蒸留

**全データセットを処理（デフォルトでsourceフォルダを含む）:**

```bash
cd DPO

# 全データセットを含む（デフォルト動作）
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/distilled_dpo.jsonl \
    --tensor_parallel_size 8 \
    --include_source  # デフォルト: True
```

**sourceフォルダを除外:**
```bash
python distill_dpo_main.py \
    --model path/to/teacher_model \
    --output_file ./output/distilled_dpo_no_source.jsonl \
    --excluded_datasets source
```

**利用可能なデータセット:**

DPO蒸留スクリプトは `source/` サブフォルダ内のデータセットのみハンドラを持ちます:

| データセット | 場所 | 説明 | 状態 |
|-------------|------|------|------|
| `openhermes_dpo` | source/ | OpenHermes DPOデータ | サポート済み |
| `ultrafeedback` | source/ | UltraFeedback | サポート済み |

**主なオプション:**
```bash
--model path/to/teacher_model          # 教師モデル（必須）
--output_file ./output/distilled.jsonl # 出力ファイル
--dataset_base ./dataset               # データセットディレクトリ（デフォルト: DPO/dataset）
--include_source                       # source/ フォルダを含む（デフォルト: True）
--excluded_datasets dataset1 dataset2  # 追加の除外
--tensor_parallel_size 8               # GPU数
--max_new_tokens 1024                  # 最大生成長（DPOではより長い値）
```

**詳細な手順は [DPO/README.md](DPO/README.md) を参照**

---

### ステップ 1: SFT学習

蒸留データを使用してベースモデルを学習します。

**コマンド:**
```bash
cd SFT

python train_sft.py \
    --base_model path/to/base_model \
    --data_file ./output/distilled_sft.jsonl \
    --output_dir ./outputs/Phase2/SFT \
    --num_gpus 4 \
    --learning_rate 2e-4 \
    --global_batch_size 64 \
    --micro_batch_size 2 \
    --num_epochs 1 \
    --lora_r 32 \
    --lora_alpha 64
```

**主なパラメータ:**
| パラメータ | 説明 | デフォルト | 推奨値 |
|-----------|------|----------|--------|
| `--base_model` | ベースモデルパス | - | 必須 |
| `--data_file` | 学習データJSONL | `./output/train_sft.jsonl` | 蒸留データを使用 |
| `--output_dir` | 出力ディレクトリ | `{REPO_ROOT}/phase2/outputs/Phase2/SFT` | - |
| `--num_gpus` | GPU数 | 4 | 4-8 |
| `--learning_rate` | 学習率 | 2e-4 | 1e-4 ~ 5e-4 |
| `--global_batch_size` | グローバルバッチサイズ | 64 | 32-128 |
| `--micro_batch_size` | デバイスあたりのバッチサイズ | 2 | 1-2 |
| `--num_epochs` | 学習エポック数 | 1 | 1-3 |
| `--lora_r` | LoRAランク | 32 | 32-128 |
| `--lora_alpha` | LoRAアルファ | 64 | 64-256 |
| `--max_seq_length` | 最大シーケンス長 | 4096 | 2048-8192 |

**出力:** LoRAアダプターが `{output_dir}/` に保存されます

**詳細な手順は [SFT/README.md](SFT/README.md) を参照**

---

### ステップ 2: DPOペア生成

SFTデータをDPO形式（prompt, chosen, rejected）に変換します。

**コマンド:**
```bash
cd DPO

python create_dpo_pairs.py \
    --input_sft_jsonl ./output/distilled_dpo.jsonl \
    --output_dpo_jsonl ./output/train_dpo.jsonl \
    --seed 42 \
    --mix_weights "0.34,0.33,0.33"
```

**不採用応答の合成戦略:**
| 戦略 | 重み | 説明 |
|------|------|------|
| `omit_thinking` | 0.34 | `<Thinking>` タグを完全に削除 |
| `tamper_thinking_numbers` | 0.33 | 推論中の数値を改ざん |
| `tamper_answer` | 0.33 | 最終回答を変更 |

**主なオプション:**
```bash
--input_sft_jsonl ./output/distilled.jsonl  # 入力SFTデータ
--output_dpo_jsonl ./output/train_dpo.jsonl # 出力DPOペア
--seed 42                                    # 乱数シード
--mix_weights "0.34,0.33,0.33"              # 戦略の重み
--require_tags                               # 適切なXMLタグを要求
```

**詳細な手順は [DPO/README.md](DPO/README.md) を参照**

---

### ステップ 3: DPO学習

選好最適化でモデルを学習します。

**コマンド:**
```bash
cd DPO

python train_dpo.py \
    --base_model path/to/base_model \
    --sft_adapter path/to/sft_adapter \
    --data_file ./output/train_dpo.jsonl \
    --output_dir ./outputs/Phase2/DPO \
    --num_gpus 4 \
    --learning_rate 5e-6 \
    --global_batch_size 32 \
    --micro_batch_size 1 \
    --num_epochs 1 \
    --beta 0.1
```

**またはPBSスクリプトを使用:**
```bash
bash run_dpo.sh
```

**主なパラメータ:**
| パラメータ | 説明 | デフォルト | 推奨値 |
|-----------|------|----------|--------|
| `--base_model` | ベースモデルパス | - | 必須 |
| `--sft_adapter` | SFTアダプターパス | - | ステップ1の出力を使用 |
| `--data_file` | DPO学習データ | `./output/train_dpo.jsonl` | ステップ2の出力を使用 |
| `--output_dir` | 出力ディレクトリ | `./outputs/Phase2/DPO` | - |
| `--learning_rate` | 学習率 | 5e-6 | 1e-6 ~ 1e-5 |
| `--beta` | DPOベータパラメータ | 0.1 | 0.05-0.2 |
| `--num_epochs` | 学習エポック数 | 1 | 1-2 |

**出力:** LoRAアダプターが `{output_dir}/` に保存されます

**詳細な手順は [DPO/README.md](DPO/README.md) を参照**

---

## データ形式

### SFTデータ形式

```json
{
  "messages": [
    {
      "role": "user",
      "content": "<question>If John has 5 apples and gives 2 to Mary, how many does he have left?</question>"
    },
    {
      "role": "assistant",
      "content": "<Problem>John starts with 5 apples and gives away 2.</Problem><Thinking>Initial apples: 5\nApples given: 2\nRemaining: 5 - 2 = 3</Thinking><Answer>3</Answer>"
    }
  ],
  "origin_dataset": "gsm8k"
}
```

### DPOデータ形式

```json
{
  "prompt": "<question>If John has 5 apples and gives 2 to Mary, how many does he have left?</question>",
  "chosen": "<Problem>John starts with 5 apples and gives away 2.</Problem><Thinking>Initial apples: 5\nApples given: 2\nRemaining: 5 - 2 = 3</Thinking><Answer>3</Answer>",
  "rejected": "<Problem>John starts with 5 apples and gives away 2.</Problem><Thinking></Thinking><Answer>3</Answer>",
  "strategy": "omit_thinking"
}
```

### XMLタグの説明

| タグ | 目的 | 例 |
|-----|------|-----|
| `<question>` | ユーザーの質問 | `<question>What is 2+2?</question>` |
| `<Problem>` | 問題の再記述 | `<Problem>Calculate 2 plus 2</Problem>` |
| `<Thinking>` | 推論プロセス | `<Thinking>2 + 2 = 4</Thinking>` |
| `<Answer>` | 最終回答 | `<Answer>4</Answer>` |

---

## 環境設定

### 必要なPythonパッケージ

**コア依存パッケージ:**
```txt
torch==2.4.0
torchvision==0.19.0
torchaudio==2.4.0
transformers==4.46.0
trl==0.12.0
peft==0.7.1
bitsandbytes==0.44.1
datasets==2.21.0
accelerate==0.34.0
```

**蒸留用:**
```txt
vllm==0.6.3.post1
```

**オプション（パフォーマンス向上）:**
```txt
flash-attn>=2.5.0
deepspeed==0.15.4
wandb  # 実験追跡用
scipy
sentencepiece
protobuf
```

**完全なrequirements.txtの場所:** `phase2/env/src/requirements.txt`

### インストール

**ローカル環境:**
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**ABCI環境:**
```bash
# モジュールをロード
module load python/3.10 cuda/11.8

# セットアップスクリプトを実行
bash setup_env.sh

# 環境を有効化
source venv/bin/activate
```

### ハードウェア要件

| 学習ステージ | 最小GPU数 | 最小VRAM | 推奨構成 |
|-------------|----------|---------|---------|
| 蒸留 | 1 | 40GB | 8x A100 80GB |
| SFT (8Bモデル) | 4 | 40GB/GPU | 4x A100 40GB |
| DPO (8Bモデル) | 4 | 40GB/GPU | 4x A100 40GB |

---

## トラブルシューティング

### よくある問題

#### 1. メモリ不足 (OOM)

**症状:**
```
RuntimeError: CUDA out of memory
```

**解決策:**
```bash
# バッチサイズを削減
--micro_batch_size 1

# シーケンス長を削減（SFT: --max_seq_length、DPO: --max_length）
--max_seq_length 2048  # SFT用
--max_length 2048      # DPO用

# より低いランクのLoRAを使用（SFTのみ）
--lora_r 16  # 32の代わりに
```

#### 2. 学習が遅い

**解決策:**
```bash
# Flash Attentionを使用
pip install flash-attn

# バッチサイズを増加（メモリに余裕がある場合）
--micro_batch_size 2

# DPO: attention実装を指定
--attn_implementation flash_attention_2
```

#### 3. データ読み込みエラー

**症状:**
```
FileNotFoundError: dataset not found
```

**解決策:**
```bash
# データセットをダウンロード
python download_datasets.py

# データセット構造を確認
ls -R SFT/dataset/
ls -R DPO/dataset/

# データセット形式を検証
python -c "from datasets import load_from_disk; ds = load_from_disk('SFT/dataset/gsm8k'); print(len(ds))"
```

#### 4. vLLMエラー（蒸留時）

**症状:**
```
ValueError: prompt longer than max_model_len
```

**解決策:**
```bash
# max_model_lenを増加
--max_model_len 8192

# max_new_tokensを削減
--max_new_tokens 512

# シャーディングを使用
--num_shards 4 --shard_idx 0  # チャンクごとに処理
```

#### 5. LoRAアダプターの問題

**症状:**
```
KeyError: 'lora_alpha'
```

**解決策:**
```bash
# アダプター構造を確認
ls path/to/adapter/
# 含まれるべきファイル: adapter_config.json, adapter_model.safetensors

# アダプター設定を確認
cat path/to/adapter/adapter_config.json

# 必要に応じてアダプターをマージ（マージスクリプトを参照）
```

### パフォーマンスのヒント

**GPU使用率の最適化:**
```bash
# GPU使用状況を監視
nvidia-smi -l 1

# テンソル並列を使用（蒸留時）
--tensor_parallel_size 2
```

**メモリの最適化:**
```bash
# 実行間でキャッシュをクリア
python -c "import torch; torch.cuda.empty_cache()"

# global_batch_size / micro_batch_size の比率を調整して勾配蓄積を増加
--global_batch_size 64 --micro_batch_size 1  # = 4 GPUで16蓄積ステップ
```

---

## 参考文献

### 研究論文

1. **DPO (Direct Preference Optimization)**
   - Rafailov et al. (2023)
   - Paper: https://arxiv.org/abs/2305.18290
   - "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"

2. **LoRA (Low-Rank Adaptation)**
   - Hu et al. (2021)
   - Paper: https://arxiv.org/abs/2106.09685
   - "LoRA: Low-Rank Adaptation of Large Language Models"

3. **GSM8K Benchmark**
   - Cobbe et al. (2021)
   - Paper: https://arxiv.org/abs/2110.14168
   - "Training Verifiers to Solve Math Word Problems"

4. **Qwen Technical Report**
   - Qwen Team (2023)
   - Paper: https://arxiv.org/abs/2309.16609
   - Model: https://huggingface.co/Qwen

### データセット

| データセット | ソース | サイズ | ライセンス | URL |
|-------------|--------|--------|-----------|-----|
| GSM8K | OpenAI | 8.5K | MIT | [Link](https://github.com/openai/grade-school-math) |
| MATH | Hendrycks | 12.5K | MIT | [Link](https://github.com/hendrycks/math) |
| OpenHermes | Teknium | 1M+ | Apache 2.0 | [Link](https://huggingface.co/datasets/teknium/OpenHermes-2.5) |
| UltraFeedback | OpenBMB | 64K | MIT | [Link](https://huggingface.co/datasets/openbmb/UltraFeedback) |
| MGSM | Google | 250 | CC-BY-4.0 | [Link](https://github.com/google-research/multilingual-t5) |
| Orca Math | Microsoft | 200K | MIT | [Link](https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k) |
| Numina Math | AI2 | 50K | Apache 2.0 | [Link](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT) |
| OpenR1 Math | OpenR1 | 10K | Apache 2.0 | [Link](https://huggingface.co/datasets/openr1/openr1-math) |
| SVAMP | ASU | 1K | MIT | [Link](https://github.com/arkilpatel/SVAMP) |
| AQUA-RAT | Google | 100K | Apache 2.0 | [Link](https://github.com/deepmind/AQuA) |
| Math Instruct | Community | 262K | Various | [Link](https://huggingface.co/datasets/TIGER-Lab/MathInstruct) |

### データセットダウンロード

**自動ダウンロード（推奨）:**
```bash
python download_datasets.py
```

**実装上の注意:** `phase2/download_datasets.py` には現在も `{REPO_ROOT}/...` のプレースホルダが残っています。直接実行する前に、実際のパスへ置き換えてください。

**`phase2/download_datasets.py` に現在ハードコードされているデータセット ID:**

| 区分 | データセット ID |
|------|-----------------|
| SFT | `sbintuitions/MGSM_ja` |
| SFT | `TIGER-Lab/MathInstruct` |
| SFT | `nvidia/OpenMathReasoning` |
| SFT | `open-r1/OpenR1-Math-220k` |
| SFT | `microsoft/orca-math-word-problems-200k` |
| SFT | `AI-MO/NuminaMath-1.5` |
| DPO | `HuggingFaceH4/ultrafeedback_binarized` |
| DPO | `argilla/OpenHermes2.5-dpo-binarized-alpha` |

**Hugging Faceから手動ダウンロード:**
```python
from datasets import load_dataset

# SFTデータセット
load_dataset("openai/gsm8k", "main")
load_dataset("hendrycks/competition_math")
load_dataset("microsoft/orca-math-word-problems-200k")
load_dataset("AI-MO/NuminaMath-CoT")

# DPOデータセット
load_dataset("teknium/OpenHermes-2.5")
load_dataset("openbmb/UltraFeedback")
```

**データセットの配置:**
- SFTデータセット: `phase2/SFT/dataset/`
- DPOデータセット: `phase2/DPO/dataset/`
- プロジェクト間での重複を避けるためシンボリックリンクを使用

### ツール・ライブラリ

- **[Transformers](https://github.com/huggingface/transformers)** - モデル学習フレームワーク
- **[TRL](https://github.com/huggingface/trl)** - Transformer向け強化学習
- **[vLLM](https://github.com/vllm-project/vllm)** - 高速推論エンジン
- **[PEFT](https://github.com/huggingface/peft)** - パラメータ効率的ファインチューニング
- **[Accelerate](https://github.com/huggingface/accelerate)** - 分散学習
- **[DeepSpeed](https://github.com/microsoft/DeepSpeed)** - 学習最適化

## チャットテンプレート & 入力プロンプト

### SFT学習フォーマット

SFT学習では数学的推論のためにXML構造化プロンプトを使用します:

**システムプロンプト:**
```
You are an advanced mathematical AI assistant. Your task is to solve the given math problem step-by-step and provide a final answer.
```
（あなたは高度な数学AIアシスタントです。与えられた数学問題をステップバイステップで解き、最終回答を提示してください。）

**出力フォーマット:**
```xml
<Problem>
(問題文)
</Problem>

<Thinking>
(ステップバイステップの推論)
</Thinking>

<Answer>
(最終回答を \boxed{} に格納)
</Answer>
```

**ユーザー入力フォーマット:**
```
Solve the following problem.

Problem:
{problem_text}

Reference Solution:
{reference_solution}
```
（以下の問題を解いてください。\n\n問題:\n{problem_text}\n\n参考解法:\n{reference_solution}）

## 実装メモ

- `phase2/DPO/distill_dpo_main.py` の運用上、`--include_source` はデフォルトワークフローで有効扱いです。`source/` を明示的に除外したい場合は `--excluded_datasets source` を使ってください。
- `phase2/DPO/run_dpo.sh` は `--lora_r`、`--lora_alpha`、`--lora_dropout` を渡しますが、`phase2/DPO/train_dpo.py` 側ではこれらの引数が定義されていません。シェルスクリプトをそのまま使う場合は、先にスクリプト側または学習スクリプト側を調整してください。
