# JDocQA: 文書質問応答

> [English README](./README.md)

日本語文書に対する文書画像質問応答の評価です。

## 概要

JDocQA評価は、日本語文書質問応答タスクにおけるモデル性能を測定します。Vision-Language Model (VLM) がPDFページ画像を読み取り、4つの選択肢から正解を選択する**多肢選択 (A/B/C/D)** タスクです。

評価には自由形式の生成ではなく、候補A/B/C/Dに対する次トークンの対数確率スコアリングを使用し、より信頼性の高い選択肢抽出を実現します。

**評価指標:** 精度のみ（正しく選択された選択肢の割合）。MCQベースであり自由テキストQAではないため、F1/EM指標は適用されません。

## ディレクトリ構成

```
JDocQA/
├── eval_jdocqa.py          # メイン評価スクリプト
├── run_eval_jdocqa.sh      # 実行ラッパースクリプト
├── dataset/                 # データセットファイル
│   ├── annotation_files/   # JSONLアノテーションファイル (例: jdocqa_test_all.json)
│   └── pdf_files/          # PDF文書
├── script/                  # PBSジョブスクリプト
│   ├── common/             # 共通セットアップスクリプト
│   └── run_test.sh         # メインPBSジョブスクリプト
└── README.md               # English README
```

## 使い方

### 基本実行

```bash
python eval/JDocQA/eval_jdocqa.py \
    --model_path /path/to/vlm_checkpoint \
    --output_dir outputs/JDocQA
```

### 主要パラメータ

| パラメータ | 説明 | デフォルト |
|-----------|------|-----------|
| `--model_path` | VLMチェックポイントパス（必須） | - |
| `--llm_name_or_path` | ベースLLMパス（任意、アダプターのみのチェックポイント用） | None |
| `--vision_tower_name` | ビジョンエンコーダーモデル名 | `google/siglip2-so400m-patch14-384` |
| `--task` | タスク名 | `jdocqa` |
| `--split` | データセット分割 (`train` / `test`) | `test` |
| `--output_dir` | 結果出力ディレクトリ | `outputs/JDocQA` |
| `--n_shots` | Few-shot例の数 | 0 |
| `--use_cot` | Chain-of-Thoughtを有効化 | 無効 |
| `--use_chat_template` | チャットテンプレートを有効化 | 無効 |
| `--dpi` | PDFレンダリングDPI | 150 |
| `--max_new_tokens` | 最大生成トークン数 | 256 |
| `--max_samples` | 評価サンプル数の上限（テスト用） | None |

### 実行スクリプトの使用

```bash
bash eval/JDocQA/run_eval_jdocqa.sh --llm-path /path/to/model
```

## 処理の流れ

1. `dataset/annotation_files/`からJSONLアノテーションファイルを読み込みます。
2. 各質問について、指定されたPDFページを画像にレンダリングします（PyMuPDFまたはpdf2imageを使用）。
3. 複数ページが参照されている場合、それらを垂直方向に結合して1枚の画像にします。
4. モデルにA/B/C/Dから選択させる日本語MCQプロンプトを構築します。
5. 各候補（A, B, C, D）を次トークンの対数確率でスコアリングし、最高スコアを選択します。
6. 予測された選択肢をゴールドラベルと比較します。

## 出力形式

結果は`results_<timestamp>.json`として保存されます:

```json
{
  "config": {
    "model_path": "/path/to/model",
    "task": "jdocqa",
    "split": "test",
    ...
  },
  "metrics": {
    "accuracy": 0.68,
    "correct": 680,
    "total": 1000
  },
  "results": [
    {
      "index": 1,
      "pdf_name": "document.pdf",
      "question_page_number": 5,
      "question_page_numbers": [5],
      "multiple_select_question": "...",
      "gold": "A",
      "pred": "A",
      "raw_response": "A",
      "correct": true,
      "error": null
    }
  ]
}
```

## 前提条件

- `phase1.models.vlm.JapaneseVLM`互換のVLMチェックポイント
- PDFレンダラー: PyMuPDF (`pip install PyMuPDF`) または pdf2image (`pip install pdf2image`)
- `dataset/pdf_files/`内のPDFファイル
- `dataset/annotation_files/`内のアノテーションJSONL

## トラブルシューティング

### よくある問題

1. **モデルパスが見つからない**
   - `--model_path`が有効なVLMチェックポイントディレクトリを指しているか確認してください

2. **PDFレンダリングエラー**
   - PyMuPDFをインストール: `pip install PyMuPDF`
   - または pdf2imageをインストール: `pip install pdf2image`（popplerが必要）

3. **`<image>`トークンが見つからない**
   - トークナイザーに`<image>`特殊トークンが含まれている必要があります。スクリプトは自動的に追加しますが、問題が続く場合はチェックポイントのトークナイザーの互換性を確認してください。

4. **データセットが見つからない**
   - アノテーションファイルが`dataset/annotation_files/jdocqa_test_all.json`に存在することを確認してください
   - PDFファイルが`dataset/pdf_files/`に配置されていることを確認してください
