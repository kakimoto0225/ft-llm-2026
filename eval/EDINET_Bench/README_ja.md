# EDINET Bench: 金融予測と不正検出

> [English README](./README.md)

EDINET-Bench金融タスクの生成ベース評価です。

## 概要

EDINET Benchは、EDINET（金融庁の企業開示システム）のデータを使用した、金融予測と不正検出タスクの生成ベース評価ツールです。JSONデータセットからプロンプトを構築し、モデル出力から正規化された予測を抽出します。

**評価指標:** 精度のみ（正解数/全体数）。F1、適合率、再現率、混同行列は計算しません。

## 対応タスク

- **fraud_detection**: 不正検出（二値分類: 0/1）
- **earnings_forecast**: 業績予測（二値分類: 0/1）
- **industry_prediction**: 業種分類（16クラス、閉集合ラベルマッチング）

## ディレクトリ構成

```
EDINET_Bench/
├── eval_edinet.py          # メイン評価スクリプト
├── run_eval_edinet.sh      # 実行ラッパースクリプト
├── dataset/                 # データセットファイル (<task>.json)
├── script/                  # PBSジョブスクリプト
│   ├── common/             # 共通セットアップスクリプト
│   └── run_test.sh         # メインPBSジョブスクリプト
└── README.md               # English README
```

## 使い方

### 基本実行

```bash
python eval/EDINET_Bench/eval_edinet.py \
    --model_path /path/to/model \
    --task fraud_detection \
    --output_dir ./outputs/edinet
```

### 主要パラメータ

| パラメータ | 説明 | デフォルト |
|-----------|------|-----------|
| `--model_path` | 評価対象モデルのパス（必須） | - |
| `--task` | タスク名 (`fraud_detection`, `earnings_forecast`, `industry_prediction`) | `fraud_detection` |
| `--output_dir` | 結果出力ディレクトリ | `../outputs/benchmark/EDINET_Bench` |
| `--split` | データセット分割 | `test` |
| `--n_shots` | Few-shot例の数 | 0 |
| `--use_cot` | Chain-of-Thoughtプロンプティングを有効化 | 無効 |
| `--use_chat_template` | プロンプトにチャットテンプレートを使用 | 無効 |
| `--max_samples` | 最大評価サンプル数（テスト用） | None |

### 実行スクリプトの使用

```bash
cd {REPO_ROOT}/eval

bash EDINET_Bench/run_eval_edinet.sh \
    --llm-path {MODEL_PATH}/your_model_path \
    --tasks fraud_detection  # 特定タスクのみ実行する場合
```

## 出力形式

結果は`edinet_<task>_<timestamp>.json`として保存されます:

```json
{
  "config": {
    "model_path": "/path/to/model",
    "task": "fraud_detection",
    "split": "test",
    "output_dir": "./outputs/edinet",
    ...
  },
  "metrics": {
    "accuracy": 0.82,
    "correct": 820,
    "total": 1000
  },
  "results": [
    {
      "prediction": "1",
      "label": "1",
      "response": "Model output...",
      "correct": true
    }
  ]
}
```

## タスク詳細

### 不正検出 (fraud_detection)

不正な財務諸表を検出する二値分類タスクです。
- プロンプトは日本語で、モデルに`1`（不正あり）または`0`（不正なし）を出力させます。
- 予測抽出: 応答内の最後の単独の`0`または`1`を検出します。

### 業績予測 (earnings_forecast)

当期純利益が増加するかどうかを予測する二値分類タスクです。
- プロンプトは英語で、モデルに`prediction`、`prob`、`reasoning`を含むJSONオブジェクトを返すよう要求します。
- 予測抽出: 応答からJSONを解析し、失敗した場合は`0`/`1`の正規表現にフォールバックします。

### 業種予測 (industry_prediction)

企業の業種セクターを予測する16クラスの分類タスクです。
- プロンプトは日本語で、候補ラベルリストが付加されます。
- 予測抽出: 応答を既知の業種ラベルの閉集合と照合します。

## プロンプトのカスタマイズ

- **Few-shot例** (`--n_shots`): 例は同じ分割から抽出され、現在のサンプルは除外されます。
- **Chain-of-Thought** (`--use_cot`): プロンプトに推論指示を追加します。fraud_detectionとindustry_predictionでは、最終回答の前に簡潔な説明を求めます。earnings_forecastでは、テンプレートが既に推論を要求しています。
- **チャットテンプレート** (`--use_chat_template`): トークナイザーの`apply_chat_template`を使用して、プロンプトをsystem+userのチャット形式でラップします。

## 入力文の切り詰め

長い金融報告書テキストは、モデルのコンテキストウィンドウに収まるよう切り詰められます:
- トークン予算ベースの切り詰め: プロンプトテンプレート後の利用可能トークン数を推定し、報告書テキストを切り詰めます。先頭と末尾を保持し、`...(abbreviated)...`マーカーを挿入します。
- 文字数ベースのフォールバック: 8,000文字に切り詰めます（先頭4,000文字 + 末尾4,000文字）。

## トラブルシューティング

### よくある問題

1. **モデルパスが見つからない**
   - `--model_path`が有効なモデルディレクトリを指しているか確認してください

2. **タスクが認識されない**
   - タスク名が`fraud_detection`、`earnings_forecast`、`industry_prediction`のいずれかであることを確認してください

3. **データセットが見つからない**
   - データセットファイルが`dataset/<task>.json`（例: `dataset/fraud_detection.json`）に存在することを確認してください
   - 各JSONファイルにはサンプルのリストを含む`test`キーが必要です

4. **業種予測の精度が低い**
   - スクリプトはデータセット全体からラベル候補を構築し、プロンプトに付加します
   - モデル出力に期待される業種ラベルのいずれかが含まれているか確認してください

5. **出力形式の問題**
   - earnings_forecastでは、モデルが有効なJSONを出力する必要があります。スクリプトは複数の抽出戦略を試行します
   - fraud_detectionでは、モデルが単独の`0`または`1`を出力していることを確認してください

## 参考文献

- EDINET: https://disclosure2.edinet-fsa.go.jp/
- 金融庁: https://www.fsa.go.jp/
- EDINET-Bench: https://github.com/SakanaAI/EDINET-Bench
