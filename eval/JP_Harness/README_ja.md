# JP Harness: 金融ドメイン評価

> [English README](./README.md)

日本語金融ドメインタスクの多肢選択問題評価です。

## 概要

JP Harnessは、日本語金融ドメインの多肢選択問題を評価するスクリプトです。ローカルのデータセット (JSON/XLSX) を直接読み込み、各サンプルに対して`generate()`を実行し、生成テキストから選択肢IDを抽出して精度を計算し、サンプルごとの`generated`/`predicted`を含むJSONを保存します。

本スクリプトは意図的にlm-eval-harnessのタスクYAMLを使用**しません**。

## 対応タスク

以下の5つのタスクに対応しています:

- **chabsa**: 金融センチメント分析（二値: positive/negative）
- **cma_basics**: 証券アナリスト基礎
- **cpa_audit**: 公認会計士監査
- **fp2**: ファイナンシャルプランナー2級
- **security_sales_1**: 証券外務員一種

## ディレクトリ構成

```
JP_Harness/
├── eval_harness.py          # メイン評価スクリプト
├── run_eval_jp_harness.sh   # 実行ラッパースクリプト
├── jlm_fin_eval/            # データセットとタスク定義
│   ├── datasets/            # 各タスクのデータセットファイル
│   └── tasks/               # タスク定義
├── script/                  # PBSジョブスクリプト
│   ├── common/              # 共通セットアップスクリプト
│   │   └── setup.sh         # 環境セットアップ
│   ├── run_test.sh          # メインPBSジョブスクリプト
│   └── logs/                # PBS標準出力・標準エラーログ（PBSが作成）
└── README.md                # English README
```

## 使い方

### 基本実行

```bash
python eval/JP_Harness/eval_harness.py \
    --model_path /path/to/model \
    --task chabsa \
    --output_dir ./outputs/jp_harness
```

### 主要パラメータ

| パラメータ | 説明 | 必須 | デフォルト |
|-----------|------|------|-----------|
| `--model_path` | 評価対象モデルのパス | はい | - |
| `--task` | タスク名 (`chabsa`, `cma_basics`, `cpa_audit`, `fp2`, `security_sales_1`) | はい | - |
| `--output_dir` | 結果出力ディレクトリ | はい | - |
| `--max_samples` | 最大評価サンプル数（テスト用） | いいえ | None |
| `--max_new_tokens` | サンプルあたりの最大生成トークン数 | いいえ | 32 |
| `--dtype` | モデルデータ型 (`bfloat16`, `float16`, `float32`) | いいえ | `bfloat16` |
| `--use_chat_template` | プロンプトにチャットテンプレートを使用 | いいえ | 無効 |
| `--do_sample` | サンプリングを有効化（それ以外はgreedy） | いいえ | 無効 |
| `--temperature` | サンプリング温度（`--do_sample`使用時のみ） | いいえ | 0.0 |
| `--top_p` | Nucleusサンプリングパラメータ | いいえ | 1.0 |
| `--device` | 使用デバイス (`cuda`, `cpu`) | いいえ | `cuda`（利用可能な場合） |

### 実行スクリプトの使用（ABCI / PBS推奨）

```bash
cd {REPO_ROOT}/eval

bash JP_Harness/run_eval_jp_harness.sh \
    --llm-path {MODEL_PATH}/your_model_path \
    --task chabsa
```

ラッパーは環境変数をPBSに渡し、`JP_Harness/script/run_test.sh`を実行します。

### PBS直接投入（上級者向け）

PBSジョブスクリプトは`qsub -v`経由で以下の変数をサポートします:

- `LLM_PATH`: モデルパス（必須）
- `TASK`: タスク名（必須）
- `OUTPUT_DIR`: 出力ディレクトリ（デフォルト: `outputs/JP_harness/<task>`）
- `MAX_SAMPLES`: 最初のNサンプルのみ評価（テスト用）

例:
```bash
cd {REPO_ROOT}/eval

qsub -v LLM_PATH=/path/to/model,TASK=chabsa,MAX_SAMPLES=50 JP_Harness/script/run_test.sh
```

## 出力形式

評価結果は`jp_harness_<task>_<model_name>_<timestamp>.json`として保存されます:

```json
{
  "config": {
    "model_path": "/path/to/model",
    "task": "chabsa",
    "output_dir": "./outputs/jp_harness",
    "dtype": "bfloat16",
    ...
  },
  "metrics": {
    "accuracy": 0.85,
    "correct": 85,
    "total": 100
  },
  "results": [
    {
      "id": 0,
      "question": "...",
      "choices": [{"id": 0, "text": "positive"}, {"id": 1, "text": "negative"}],
      "label": 0,
      "generated": "Model generated text...",
      "predicted": 0,
      "correct": true,
      "error": null
    }
  ]
}
```

**chabsa**タスクでは、メトリクスに以下も追加されます:
- `macro_f1`: 二値のmacro F1スコア (positive vs negative)
- `macro_f1_adjusted`: `macro_f1 * 1.5`

PBSログ:
- `JP_Harness/script/logs/jp_harness_eval-<JOBID>.out`
- `JP_Harness/script/logs/jp_harness_eval-<JOBID>.err`

## データセット

各タスクのデータセットは`jlm_fin_eval/datasets/`ディレクトリに含まれています:

- `cma_basics/data.json`
- `fp2/data.json`
- `security_sales_1/data.json`
- `cpa/CPA_AUDIT.xlsx`（cpa_audit用）
- `chabsa/chABSA-dataset/*.json`（Kaggleからのダウンロードが必要）

## トラブルシューティング

### よくある問題

1. **データセットが見つからない**
   - `jlm_fin_eval/datasets/<task>/data.json`が存在するか確認してください
   - `cpa_audit`の場合、`jlm_fin_eval/datasets/cpa/CPA_AUDIT.xlsx`を確認してください
   - `chabsa`の場合、KaggleからchABSAデータセットをダウンロードして`jlm_fin_eval/datasets/chabsa/chABSA-dataset/`に展開してください

2. **モデルが選択肢を正しく抽出できない**
   - 生成テキストを確認し、プロンプトテンプレートを調整してください
   - スクリプトはモデル出力から数値の選択肢IDを解析します
   - chabsaでは"positive"と"negative"の単語も認識します

3. **メモリ不足**
   - `--max_samples`でサブセットのテストを行ってください
   - `--dtype float16`でメモリ使用量を削減してください

4. **PBSジョブが即座に失敗する**
   - ラッパースクリプトを使用してリポジトリルートから実行していることを確認してください
   - `LLM_PATH`と`TASK`が正しく設定されているか確認してください
