import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import os
import time
import re

# --- 設定 ---
BASE_DOMAIN = "www.fsa.go.jp"
SAVE_DIR = "fsa_sesc_pdfs" # PDFを保存するディレクトリ名
REQUEST_DELAY = 0.5   # サーバー負荷軽減のため、リクエスト間に0.5秒待機
REQUEST_TIMEOUT = 10  # タイムアウト（秒）

# --- 1. 対象となる一覧ページのURLリストを生成 ---
def get_target_list_pages():
    """1998年から2025年までの対象URLリストを生成する"""
    urls = []
    # 1998年から2025年まで
    for year in range(1998, 2026):
        # URLパターン (例: https://www.fsa.go.jp/sesc/news/c_2024/c_2024.html)
        url = f"https://www.fsa.go.jp/sesc/news/c_{year}/c_{year}.html"
        urls.append(url)
    print(f"🔍 {len(urls)} 件の一覧ページ（1998年～2025年）をスキャン対象とします。")
    return urls

# --- 2. ページからリンクを抽出する関数 ---
def get_links_from_page(page_url):
    """
    単一のHTMLページから、PDFリンクと内部HTMLリンクを抽出する。
    """
    pdf_links = set()
    html_links = set()
    
    print(f"\n🌐 ページスキャン中: {page_url}")
    time.sleep(REQUEST_DELAY) # リクエスト前に待機
    
    try:
        response = requests.get(page_url, timeout=REQUEST_TIMEOUT, headers={'User-Agent': 'Mozilla/5.0'})
        
        # 404エラー（ページが存在しない）はエラーとせず、スキップ
        if response.status_code == 404:
            print(f"🟡 ページなし (404): {page_url}")
            return set(), set() # 空のセットを返す

        response.raise_for_status() # 404以外のHTTPエラーチェック
        
        # 文字化け対策（参考コードでは'utf-8'でしたが、サイトにより異なるため自動判別を使用）
        response.encoding = response.apparent_encoding 
        soup = BeautifulSoup(response.text, 'html.parser')

        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            
            # 相対URLを絶対URLに変換
            abs_url = urljoin(page_url, href)
            
            # URLを解析してドメインなどをチェック
            parsed_url = urlparse(abs_url)
            
            # ドメインが対象（fsa.go.jp）でない場合や、mailtoなどはスキップ
            if parsed_url.netloc != BASE_DOMAIN:
                continue
                
            # フラグメント（#以降）を削除
            abs_url = parsed_url._replace(fragment="").geturl()

            # A. PDFファイルの場合
            if parsed_url.path.lower().endswith('.pdf'):
                pdf_links.add(abs_url)

            # B. HTMLファイル（内部リンク）の場合
            #    ただし、一覧ページ自体（c_XXXX.html）は除外する
            elif parsed_url.path.lower().endswith(('.html', '.htm')) and \
                 not re.search(r'/c_\d{4}/c_\d{4}\.html$', parsed_url.path.lower()):
                html_links.add(abs_url)
                
        print(f"  -> PDF {len(pdf_links)}件, 詳細HTML {len(html_links)}件 を発見")
        return pdf_links, html_links

    except requests.exceptions.RequestException as e:
        # 404以外の通信エラー
        print(f"❌ ページ取得失敗: {page_url} ({e})")
        return set(), set() # 空のセットを返す

# --- 3. PDFファイルをダウンロードする関数 (参考コードの方式を採用) ---
def download_pdf(pdf_url, save_dir, index, total_count):
    """
    単一のPDFファイルをストリームでダウンロードし、保存する。
    """
    try:
        # URLからファイル名を取得 (例: .../all.pdf -> all.pdf)
        # 不正な文字を置換
        file_name = os.path.basename(urlparse(pdf_url).path)
        if not file_name:
            file_name = f"downloaded_pdf_{index}.pdf"
        safe_filename = re.sub(r'[\\/*?:"<>|]', "_", file_name)
        
        save_path = os.path.join(save_dir, safe_filename)

        # ファイルが既に存在する場合はスキップ
        if os.path.exists(save_path):
            print(f"🟡 ({index}/{total_count}) スキップ (既存): {safe_filename}")
            return True

        # ダウンロード実行
        print(f"⬇️ ({index}/{total_count}) ダウンロード中: {safe_filename} (from {pdf_url})")
        time.sleep(REQUEST_DELAY) # ダウンロード前にも待機
        
        # stream=True でレスポンスヘッダのみ取得
        pdf_response = requests.get(pdf_url, stream=True, timeout=REQUEST_TIMEOUT, headers={'User-Agent': 'Mozilla/5.0'})
        
        if pdf_response.status_code == 404:
            print(f"❌ ({index}/{total_count}) ダウンロード失敗 (404): {file_name}")
            return False

        pdf_response.raise_for_status() # HTTPエラーチェック

        # 'wb' (write binary) モードでファイルに書き込む
        with open(save_path, 'wb') as f:
            # iter_contentでメモリを圧迫せずに少しずつ書き込む
            for chunk in pdf_response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"✅ ({index}/{total_count}) 保存完了: {save_path}")
        return True

    except requests.exceptions.RequestException as e:
        print(f"❌ ({index}/{total_count}) ダウンロード失敗: {file_name} ({e})")
        return False
    except IOError as e:
        print(f"❌ ({index}/{total_count}) ファイル保存失敗: {file_name} ({e})")
        return False

# --- 4. メイン処理 ---
def main():
    # 0. 保存用フォルダの作成
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{SAVE_DIR}' を確認しました。")

    # 処理済みURLを記録するセット
    all_pdf_links = set()  # 発見したすべてのPDFのURL
    processed_pages = set() # スキャン済みのHTMLページ
    detail_pages_to_scan = set() # これからスキャンする詳細ページ

    # 1. 指定された一覧ページを取得
    list_pages = get_target_list_pages()
    processed_pages.update(list_pages) # 一覧ページ自体は再スキャンしない

    print("\n=== ステップ1: 一覧ページからPDFと詳細ページURLを収集 ===")
    for list_page_url in list_pages:
        # このステップで、存在しない年（例: c_2025.html）は404となりスキップされる
        pdf_links, html_links = get_links_from_page(list_page_url)
        
        all_pdf_links.update(pdf_links)
        detail_pages_to_scan.update(html_links)

    print(f"\n=== ステップ1完了: {len(all_pdf_links)}件のPDF, {len(detail_pages_to_scan)}件の詳細ページを発見 ===")

    # 2. 詳細ページ（1階層目）を探索してPDFを収集
    print("\n=== ステップ2: 詳細ページ内のPDFをスキャン ===")
    
    # detail_pages_to_scan をリストに変換してイテレート（セットのサイズ変更エラー回避）
    for detail_page_url in list(detail_pages_to_scan):
        if detail_page_url in processed_pages: # 既に処理済み（一覧ページなど）ならスキップ
            continue
            
        pdf_links, _ = get_links_from_page(detail_page_url)
        processed_pages.add(detail_page_url) # 処理済みとして記録
        
        # 新たに見つかったPDFを処理対象に追加
        all_pdf_links.update(pdf_links)

    print(f"\n=== ステップ2完了: PDF合計 {len(all_pdf_links)}件 ===")
    if not all_pdf_links:
        print("🎉 PDFが見つからなかったため、処理を終了します。")
        return

    # 3. 収集したすべてのPDFをダウンロード
    print(f"\n=== ステップ3: 全 {len(all_pdf_links)} 件のPDFダウンロード開始 ===")
    download_count = 0
    
    # リストに変換して順序を固定
    pdf_list_to_download = list(all_pdf_links)
    total_pdfs = len(pdf_list_to_download)

    for i, pdf_url in enumerate(pdf_list_to_download):
        if download_pdf(pdf_url, SAVE_DIR, i + 1, total_pdfs):
            download_count += 1
    
    print("\n🎉 === 全処理完了 ===")
    print(f"処理したHTMLページ（一覧＋詳細）: {len(processed_pages)} 件")
    print(f"発見したユニークPDF URL: {len(all_pdf_links)} 件")
    print(f"ダウンロード成功（または既存）: {download_count} 件")

# スクリプトとして実行された場合のみ、関数を呼び出す
if __name__ == "__main__":
    main()