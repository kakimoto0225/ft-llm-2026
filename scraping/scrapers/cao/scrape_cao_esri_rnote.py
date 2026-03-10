import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import os
import time
import re

# --- 設定 ---
BASE_URL_FILTER = "https://www.esri.cao.go.jp/" 
SAVE_DIR = "cao_esri_e_rnote_pdfs" 
REQUEST_DELAY = 0.5   # サーバー負荷軽減のため、リクエスト間に0.5秒待機
REQUEST_TIMEOUT = 10  # タイムアウト（秒）

# --- 1. 対象となる一覧ページのURLリストを生成 ---
def get_target_list_pages():
    """
    ご依頼のあった単一のトップページURLをリストとして返す
    """
    urls = [
        "https://www.esri.cao.go.jp/jp/esri/archive/e_rnote/menu.html"
    ]
    print(f"🔍 {len(urls)} 件のトップページをスキャン対象とします。")
    return urls

# --- 2. ページからPDFリンクを抽出する関数 ---
def get_pdf_links_from_page(page_url):
    """
    単一のHTMLページから、PDFリンクのみを抽出する。
    """
    pdf_links = set()
    
    print(f"\n🌐 ページスキャン中: {page_url}")
    time.sleep(REQUEST_DELAY) # リクエスト前に待機
    
    try:
        response = requests.get(page_url, timeout=REQUEST_TIMEOUT, headers={'User-Agent': 'Mozilla/5.0'})
        
        if response.status_code == 404:
            print(f"🟡 ページなし (404): {page_url}")
            return set()

        response.raise_for_status() 
        response.encoding = 'utf-8' 
        soup = BeautifulSoup(response.text, 'html.parser')

        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            
            # '..' で始まる相対パスも正しく絶対URLに変換
            abs_url = urljoin(page_url, href)
            
            parsed_url = urlparse(abs_url)
            abs_url = parsed_url._replace(fragment="").geturl()

            # --- フィルタリング (緩い設定) ---
            if not abs_url.startswith(BASE_URL_FILTER):
                continue
            
            if not parsed_url.scheme.startswith('http'):
                continue

            # PDFのみを収集
            if parsed_url.path.lower().endswith('.pdf'):
                pdf_links.add(abs_url)
                
        print(f"  -> PDF {len(pdf_links)}件 を発見")
        return pdf_links

    except requests.exceptions.RequestException as e:
        print(f"❌ ページ取得失敗: {page_url} ({e})")
        return set() 

# --- 3. PDFファイルをダウンロードする関数 ---
def download_pdf(pdf_url, save_dir, index, total_count):
    """
    単一のPDFファイルをストリームでダウンロードし、保存する。
    """
    try:
        file_name = os.path.basename(urlparse(pdf_url).path)
        if not file_name:
            file_name = f"downloaded_pdf_{index}.pdf"
        safe_filename = re.sub(r'[\\/*?:"<>|]', "_", file_name)
        
        save_path = os.path.join(save_dir, safe_filename)

        if os.path.exists(save_path):
            print(f"🟡 ({index}/{total_count}) スキップ (既存): {safe_filename}")
            return True

        print(f"⬇️ ({index}/{total_count}) ダウンロード中: {safe_filename} (from {pdf_url})")
        time.sleep(REQUEST_DELAY) 
        
        pdf_response = requests.get(pdf_url, stream=True, timeout=REQUEST_TIMEOUT, headers={'User-Agent': 'Mozilla/5.0'})
        
        if pdf_response.status_code == 404:
            print(f"❌ ({index}/{total_count}) ダウンロード失敗 (404): {file_name}")
            return False

        pdf_response.raise_for_status() 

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

# --- 4. メイン処理 ---
def main():
    # 0. 保存用フォルダの作成
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{SAVE_DIR}' を確認しました。")

    all_pdf_links = set()  
    
    # 1. 指定された一覧ページを取得
    list_pages = get_target_list_pages() # L1

    print("\n=== ステップ1: トップページ (L1) からPDFを収集 ===")
    for list_page_url in list_pages:
        # L1 (menu.html) をスキャンし、PDFリンクのみを収集
        pdf_links = get_pdf_links_from_page(list_page_url)
        all_pdf_links.update(pdf_links) 

    print(f"\n=== ステップ1完了: {len(all_pdf_links)}件のPDF (L1) を発見 ===")

    if not all_pdf_links:
        print("🎉 PDFが見つからなかったため、処理を終了します。")
        return

    # 3. 収集したすべてのPDFをダウンロード
    print(f"\n=== ステップ3: 全 {len(all_pdf_links)} 件のPDFダウンロード開始 ===")
    download_count = 0
    
    pdf_list_to_download = list(all_pdf_links)
    total_pdfs = len(pdf_list_to_download)

    for i, pdf_url in enumerate(pdf_list_to_download):
        if download_pdf(pdf_url, SAVE_DIR, i + 1, total_pdfs):
            download_count += 1
    
    print("\n🎉 === 全処理完了 ===")
    print(f"処理したHTMLページ（L1のみ）: {len(list_pages)} 件")
    print(f"発見したユニークPDF URL: {len(all_pdf_links)} 件")
    print(f"ダウンロード成功（または既存）: {download_count} 件")

# スクリプトとして実行された場合のみ、関数を呼び出す
if __name__ == "__main__":
    main()