import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import os
import time
import re

# --- 設定 ---
BASE_DOMAIN = "www8.cao.go.jp"
# スキャン対象の単一ページ
TARGET_URL = "https://www8.cao.go.jp/kisei-kaikaku/suishin/hotline/h_index.html"
SAVE_DIR = "cao_hotline_pdfs" # PDFを保存するディレクトリ名
REQUEST_DELAY = 0.5   # サーバー負荷軽減のため、リクエスト間に0.5秒待機
REQUEST_TIMEOUT = 10  # タイムアウト（秒）


# --- 1. ページからPDFリンクを抽出する関数 ---
def get_pdf_links_from_page(page_url):
    """
    単一のHTMLページから、直接リンクされているPDFリンクのみを抽出する。
    """
    pdf_links = set()
    print(f"\n🌐 ページスキャン中: {page_url}")
    time.sleep(REQUEST_DELAY) # リクエスト前に待機
    
    try:
        response = requests.get(page_url, timeout=REQUEST_TIMEOUT, headers={'User-Agent': 'Mozilla/5.0'})
        
        # 404エラー（ページが存在しない）はエラーとせず、スキップ
        if response.status_code == 404:
            print(f"🟡 ページなし (404): {page_url}")
            return set() # 空のセットを返す

        response.raise_for_status() # 404以外のHTTPエラーチェック
        
        # 文字化け対策
        response.encoding = response.apparent_encoding 
        soup = BeautifulSoup(response.text, 'html.parser')

        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            
            # PDFファイルへのリンクのみを対象
            if href.lower().endswith('.pdf'):
                # 相対URLを絶対URLに変換
                abs_url = urljoin(page_url, href)
                
                # ドメインが対象か、または相対リンクだった場合のみ追加
                parsed_url = urlparse(abs_url)
                if parsed_url.netloc == BASE_DOMAIN or not parsed_url.netloc:
                     # フラグメント（#以降）を削除
                    abs_url = parsed_url._replace(fragment="").geturl()
                    pdf_links.add(abs_url)
                
        print(f"  -> PDF {len(pdf_links)}件 を発見")
        return pdf_links

    except requests.exceptions.RequestException as e:
        # 404以外の通信エラー
        print(f"❌ ページ取得失敗: {page_url} ({e})")
        return set() # 空のセットを返す

# --- 2. PDFファイルをダウンロードする関数 ---
def download_pdf(pdf_url, save_dir, index, total_count):
    """
    単一のPDFファイルをストリームでダウンロードし、保存する。
    """
    try:
        # URLからファイル名を取得
        file_name = os.path.basename(urlparse(pdf_url).path)
        if not file_name:
            file_name = f"downloaded_pdf_{index}.pdf"
        # ファイル名に使えない文字を置換
        safe_filename = re.sub(r'[\\/*?:"<>|]', "_", file_name)
        
        save_path = os.path.join(save_dir, safe_filename)

        # ファイルが既に存在する場合はスキップ
        if os.path.exists(save_path):
            print(f"🟡 ({index}/{total_count}) スキップ (既存): {safe_filename}")
            return True

        # ダウンロード実行
        print(f"⬇️ ({index}/{total_count}) ダウンロード中: {safe_filename} (from {pdf_url})")
        time.sleep(REQUEST_DELAY) # ダウンロード前にも待機
        
        pdf_response = requests.get(pdf_url, stream=True, timeout=REQUEST_TIMEOUT, headers={'User-Agent': 'Mozilla/5.0'})
        
        if pdf_response.status_code == 404:
            print(f"❌ ({index}/{total_count}) ダウンロード失敗 (404): {file_name}")
            return False

        pdf_response.raise_for_status() # HTTPエラーチェック

        # 'wb' (write binary) モードでファイルに書き込む
        with open(save_path, 'wb') as f:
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

# --- 3. メイン処理 ---
def main():
    # 0. 保存用フォルダの作成
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{SAVE_DIR}' を確認しました。")

    # 1. 指定された一覧ページからPDFリンクを収集
    print("\n=== ステップ1: ページからPDFリンクを収集 ===")
    all_pdf_links = get_pdf_links_from_page(TARGET_URL)

    print(f"\n=== ステップ1完了: 合計 {len(all_pdf_links)}件 のユニークなPDFを発見 ===")
    if not all_pdf_links:
        print("🎉 PDFが見つからなかったため、処理を終了します。")
        return

    # 2. 収集したすべてのPDFをダウンロード
    print(f"\n=== ステップ2: 全 {len(all_pdf_links)} 件のPDFダウンロード開始 ===")
    download_count = 0
    
    # リストに変換して順序を固定
    pdf_list_to_download = list(all_pdf_links)
    total_pdfs = len(pdf_list_to_download)

    for i, pdf_url in enumerate(pdf_list_to_download):
        if download_pdf(pdf_url, SAVE_DIR, i + 1, total_pdfs):
            download_count += 1
    
    print("\n🎉 === 全処理完了 ===")
    print(f"処理したHTMLページ: 1 件")
    print(f"発見したユニークPDF URL: {len(all_pdf_links)} 件")
    print(f"ダウンロード成功（または既存）: {download_count} 件")

# スクリプトとして実行された場合のみ、関数を呼び出す
if __name__ == "__main__":
    main()