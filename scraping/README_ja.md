# PDF スクレイピング

> [English README](./README.md)

## 概要

日本の政府系ウェブサイト（CAO、FSA、MOF）から高性能な非同期スクレイピングによりPDF文書をダウンロードします。数十万件の同時ダウンロードに対応しています。

## 前提条件

- Python 3.10以上
- `aiohttp` - 非同期HTTPクライアント
- `beautifulsoup4` - HTML解析
- `uvloop`（任意、Linux限定）- 高速イベントループ
- `requests` - 同期HTTPクライアント（個別スクレイパーで使用）
- `tqdm` - プログレスバー

任意（パフォーマンス向上）:
- `aiohttp_retry` - aiohttp用リトライサポート
- `aiofiles` - 非同期ファイルI/O
- `aiometer` - 非同期レート制限
- `aiolimiter` - トークンバケットレートリミッター

## セットアップ

```bash
pip install -r requirements.txt
# 任意: Linux環境での高速非同期処理
pip install uvloop aiohttp_retry aiofiles aiometer aiolimiter
```

## 使い方

### メインスクレイパー (run_scraping.py)

レート制限およびチェックポイント対応の汎用非同期PDFスクレイパー。

```bash
# 全サイトを実行
python run_scraping.py

# 単一サイトを実行
python run_scraping.py --site FSA

# テスト用にURL数を制限
python run_scraping.py --max-urls 1000

# URL収集のみ（ダウンロードなし）
python run_scraping.py --collect-only --save-urls urls.json

# URLファイルから中断再開
python run_scraping.py --urls-file urls.json --resume

# ドライラン（実際のダウンロードなし）
python run_scraping.py --dry-run
```

### 指定PDF (run_scraping_specified.py)

CAO/FSA/MOFスクレイパー設定のシードURLからPDFをダウンロードします。Phase 2のドメイン固有QAファインチューニング用データに使用されます。

```bash
# 全指定PDFをダウンロード
python run_scraping_specified.py

# 単一機関を指定
python run_scraping_specified.py --site FSA

# ABCIモード（ABCI固有のパスを使用）
python run_scraping_specified.py --abci-mode

# URLのリスト表示のみ（ダウンロードなし）
python run_scraping_specified.py --list-only
```

### 二段階パイプライン (run_scraping_other.py)

二段階のパイプラインを統括します。(1) 個別スクレイパーによる指定PDFのダウンロード、(2) 重複検出付きでその他のPDFをダウンロード。

```bash
# フルパイプラインを実行
python run_scraping_other.py

# Stage 1をスキップしてStage 2のみ実行
python run_scraping_other.py --skip-stage1

# Stage 2をスキップしてStage 1のみ実行
python run_scraping_other.py --skip-stage2

# Stage 2でURL収集のみ
python run_scraping_other.py --collect-only
```

### バッチ実行 (run_all_scrapers.py)

`scrapers/mof`、`scrapers/fsa`、`scrapers/cao` 内の全スクレイパースクリプトをスレッドプールで並列実行します。

```bash
python run_all_scrapers.py
```

## 引数

### run_scraping.py

| 引数 | 型 | デフォルト | 説明 |
|------|------|---------|------|
| `--site` | str | `all` | スクレイピング対象: `FSA`, `MOF`, `CAO`, `all` |
| `--output-dir` | Path | `./pdf_downloads` | PDF出力ディレクトリ |
| `--max-urls` | int | None | 処理するURL数の上限（テスト用） |
| `--max-concurrent` | int | `192` | 最大同時ダウンロード数 |
| `--requests-per-second` | float | `30.0` | サイトあたりの1秒間のリクエスト数 |
| `--resume` | flag | - | （無動作: StateManagerによる自動再開のため不要） |
| `--collect-only` | flag | - | URL収集のみでダウンロードしない |
| `--urls-file` | Path | None | JSONファイルからURLを読み込む |
| `--save-urls` | Path | None | 収集したURLをJSONファイルに保存 |
| `--dry-run` | flag | - | 実際にダウンロードせずに実行内容を表示 |

### run_scraping_specified.py

| 引数 | 型 | デフォルト | 説明 |
|------|------|---------|------|
| `--site` | str | `all` | スクレイピング対象: `CAO`, `FSA`, `MOF`, `all` |
| `--output-dir` | Path | `./data/pdf_downloads/specified_pdfs` | 出力ディレクトリ |
| `--max-urls` | int | None | 処理するURL数の上限（テスト用） |
| `--max-concurrent` | int | `50` | 最大同時ダウンロード数 |
| `--max-depth` | int | `10` | 最大クロール深度 |
| `--list-only` | flag | - | URL収集のみでダウンロードしない |
| `--save-urls` | Path | None | 収集したURLをJSONファイルに保存 |
| `--abci-mode` | flag | - | ABCI固有のパスと設定を使用 |

### run_scraping_other.py

| 引数 | 型 | デフォルト | 説明 |
|------|------|---------|------|
| `--site` | str | `all` | スクレイピング対象: `CAO`, `FSA`, `MOF`, `all` |
| `--output-dir` | Path | `./pdf_downloads/other_pdfs` | その他PDF用の出力ディレクトリ |
| `--max-depth` | int | `10` | Stage 2の最大クロール深度 |
| `--max-urls` | int | None | Stage 2で処理するURL数の上限 |
| `--max-concurrent` | int | `50` | 最大同時ダウンロード数 |
| `--skip-stage1` | flag | - | Stage 1（run_all_scrapers.py）をスキップ |
| `--skip-stage2` | flag | - | Stage 2（run_task2_other.py）をスキップ |
| `--collect-only` | flag | - | Stage 2でURL収集のみ |
| `--save-urls` | Path | None | 収集したURLをJSONファイルに保存 |
| `--save-skip-log` | Path | None | スキップされたファイルのログをJSONに保存 |
| `--abci-mode` | flag | - | ABCI固有のパスと設定を使用 |

## 出力

```
pdf_downloads/
  {agency}/
    *.pdf                      # ダウンロードされたPDFファイル
  .download_state.json         # 再開用の状態ファイル
  failed_urls.json             # 再試行用の失敗URLリスト（存在する場合）
```

`run_scraping_specified.py` の場合:

```
data/pdf_downloads/specified_pdfs/
  {agency}/{scraper_name}/
    *.pdf
  url_manifest.json            # メタデータ付きURLマニフェスト
```

## 注意事項

- レート制限が組み込まれています（メインスクレイパー: デフォルト30 req/sec/サイト、指定スクレイパー: 20 req/sec）。サーバー負荷を超えないように増加させないでください。
- `.download_state.json` によるチェックポイント/再開に対応しています。同じコマンドを再実行すると、ダウンロード済みのファイルは自動的にスキップされます。
- 失敗したURLは `failed_urls.json` に保存されます。**注意**: `--urls-file` による再試行にはJSONキーの不一致（`failed_urls` vs `all_urls`）の既知の問題があります。再試行前にキー名を手動で変更する必要があります。
- Linux環境では `uvloop` が自動的に使用され、非同期パフォーマンスが向上します。
- `run_all_scrapers.py` のバッチ実行は、個別スクレイパースクリプトあたり1時間のタイムアウトが設定されています。
