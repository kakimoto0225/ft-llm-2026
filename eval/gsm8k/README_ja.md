# GSM8K: 数学的推論の評価

> [English README](./README.md)

GSM8K (Grade School Math 8K) の生成ベース評価です。

## 概要

本ディレクトリは、GSM8Kの**生成ベース**評価を提供します。各数学文章題に対してモデルが**正しい最終数値回答**を生成できるかを測定することが目的です。

GSM8Kは、多段階推論を必要とする小学校レベルの数学文章題のベンチマークです。

- データセット (HF): https://huggingface.co/datasets/openai/gsm8k
- 論文: https://arxiv.org/abs/2110.14168

## ディレクトリ構成

```
gsm8k/
├── eval_gsm8k.py          # メイン評価スクリプト
├── run_eval_gsm8k.sh      # 実行ラッパースクリプト
├── script/                 # PBSジョブスクリプト
│   ├── common/            # 共通セットアップスクリプト
│   └── run_test.sh        # メインPBSジョブスクリプト
└── README.md              # English README
```

## 評価指標と評価ルール

本評価は、抽出された最終回答の**完全一致精度**を報告します:

$$\text{accuracy} = \frac{\text{correct}}{\text{total}}$$

各項目の意味:
- `correct`: 抽出された最終数値回答が参照回答と一致したサンプル数
- `total`: 評価されたサンプル数

**重要**: これは推論品質の指標**ではありません**。生成されたChain-of-Thoughtは評価されず、最終的に抽出された回答のみが対象です。

### 回答の抽出

評価器は以下のパターンを順番に試行します:

1. `#### <number>` （GSM8Kオリジナル形式）
2. `The answer is <number>`
3. 出力中の最後の数値トークン

比較前に数値は正規化されます（カンマ、`$`、整数・浮動小数点の正規化）。

## 使い方

### クイックスタート（ABCI / PBS推奨）

```bash
cd {REPO_ROOT}/eval

bash gsm8k/run_eval_gsm8k.sh \
  --llm-path {MODEL_PATH}/your_model_path
```

### Pythonでの直接実行

```bash
python eval/gsm8k/eval_gsm8k.py \
  --model_path /path/to/model \
  --output_dir ./eval_results/gsm8k \
  --n_shots 8
```

### 主要パラメータ

| パラメータ | 説明 | デフォルト |
|-----------|------|-----------|
| `--model_path` | モデルディレクトリのパス（必須。フルモデル、マージ済みモデル、PEFTアダプターに対応） | - |
| `--base_model_path` | ベースモデルのパス（model_pathが埋め込みパスなしのPEFTアダプターの場合のみ必須） | None |
| `--output_dir` | 結果出力ディレクトリ | `./eval_results/gsm8k` |
| `--cache_dir` | HuggingFaceデータセットキャッシュディレクトリ | None |
| `--n_shots` | Few-shot例の数 (0-8) | 8 |
| `--use_cot` | Chain-of-Thought使用（デフォルトで有効） | true |
| `--no_cot` | Chain-of-Thoughtを無効化 | - |
| `--use_chat_template` | チャットテンプレート使用（デフォルトで有効） | true |
| `--no_chat_template` | チャットテンプレートを無効化 | - |
| `--torch_dtype` | モデルデータ型 (`auto`, `bf16`, `fp16`, `fp32`) | `auto` |
| `--use_flash_attention` | 利用可能な場合Flash Attention 2を使用 | 無効 |
| `--max_new_tokens` | サンプルあたりの最大生成トークン数 | 512 |
| `--max_samples` | 最初のNサンプルのみ評価（テスト用） | None |

## 出力形式

結果は出力ディレクトリに2つのJSONファイルとして保存されます:
- `gsm8k_metrics_<timestamp>.json` -- メトリクスのみ
- `gsm8k_predictions_<timestamp>.json` -- メトリクス + サンプルごとの結果

予測ファイルの形式:

```json
{
  "metrics": {
    "accuracy": 0.75,
    "correct": 989,
    "total": 1319,
    "n_shots": 8,
    "use_cot": true,
    "use_chat_template": true
  },
  "results": [
    {
      "id": 0,
      "question": "...",
      "reference": "42",
      "generated": "Model output...",
      "predicted": "42",
      "correct": true
    }
  ]
}
```

## データセット分割の使用方法

- `train`分割 (7,473サンプル): Few-shot例のプールとしてのみ使用（`--n_shots > 0`の場合）
- `test`分割 (1,319サンプル): 評価に使用

## PEFT/LoRAアダプターサポート

スクリプトはPEFTアダプターチェックポイント（`adapter_config.json`を含むディレクトリ）を自動検出します。検出された場合:

1. ベースモデルパスが`adapter_config.json`から読み取られます。または`--base_model_path`で指定できます。
2. 高速推論のためアダプターがベースモデルにマージされます。

```bash
python eval/gsm8k/eval_gsm8k.py \
  --model_path /path/to/lora_adapter \
  --base_model_path /path/to/base_model \
  --output_dir ./eval_results/gsm8k
```

## トラブルシューティング

### よくある問題

1. **データセットのダウンロード・キャッシュの問題**
   - 書き込み可能なディレクトリをキャッシュに指定してください (`--cache_dir`)
   - キャッシュパスを所有している場合、古いHFロックファイルを削除してください

2. **CUDA OOM**
   - より小さなモデルを使用してください
   - `--torch_dtype fp16`でメモリ使用量を削減してください
   - メモリ負荷を軽減してください（同時割り当ての削減）

3. **フォーマット不一致による極端に低い精度**
   - プロンプトと回答形式がファインチューニングと評価で一致している必要があります
   - モデルが期待される形式で回答を出力しているか確認してください

4. **チャットテンプレートエラー**
   - モデルがチャットテンプレートをサポートしていない場合は`--no_chat_template`を使用してください

## 参考文献

- GSM8Kデータセット: https://huggingface.co/datasets/openai/gsm8k
- GSM8K論文: https://arxiv.org/abs/2110.14168
