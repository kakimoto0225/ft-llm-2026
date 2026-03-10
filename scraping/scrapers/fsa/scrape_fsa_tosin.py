import requests
import os
import time 
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse, urlunparse 

def normalize_url(url):
    """URLからクエリパラメータとフラグメントを除去し、正規化する"""
    parsed = urlparse(url)
    return urlunparse(parsed._replace(query='', fragment=''))

def download_pdf(pdf_url, save_path, session):
    """共通セッションを使用してPDFをダウンロードする"""
    try:
        print(f"   ⬇️ ダウンロード中: {os.path.basename(save_path)}")
        
        # サーバー負荷軽減のための待機 
        time.sleep(1) 
        
        # session.get を使用することで接続を再利用
        pdf_response = session.get(pdf_url, stream=True)
        pdf_response.raise_for_status()

        with open(save_path, 'wb') as f:
            for chunk in pdf_response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"   ✅ 保存完了")
        return True

    except requests.exceptions.RequestException as e:
        print(f"   ❌ ダウンロード失敗 ({pdf_url}): {e}")
        return False

def scrape_fsa_tosin():
    # 1. 基本設定
    INDEX_URL = 'https://www.fsa.go.jp/singi/singi_kinyu/base_tousin.html'
    DOWNLOAD_DIR = 'fsa_tosin_pdfs' 
    
    # 抽出対象のサブページリンクパターン
    TARGET_LINK_PATTERN = 'singi/singi_kinyu/tosin'

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{DOWNLOAD_DIR}' を確認しました。")

    # Sessionオブジェクトの作成
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    })

    # 収集用セット
    top_page_pdfs = set()     # 要求1: トップページのPDF
    sub_page_links = set()    # 要求2: サブページ(HTML)のURL

    try:
        # 2. トップページの解析
        print(f"\n--- 🌐 トップページにアクセス中: {INDEX_URL} ---")
        time.sleep(1)
        
        # session.get を使用
        response = session.get(INDEX_URL)
        response.raise_for_status() 
        response.encoding = 'utf-8' # 金融庁はUTF-8
        soup = BeautifulSoup(response.text, 'html.parser')

        # 3. トップページ内のリンクを分類
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            full_url = urljoin(INDEX_URL, href)

            # (要求1) PDFファイルの場合
            if href.lower().endswith('.pdf'):
                cleaned_url = normalize_url(full_url)
                top_page_pdfs.add(cleaned_url)
            
            # (要求2) 指定されたサブページ(HTML)の場合
            elif TARGET_LINK_PATTERN in full_url and not href.lower().endswith('.pdf'):
                sub_page_links.add(full_url)
        
        print(f"🔗 トップページのPDFを {len(top_page_pdfs)} 件発見。")
        print(f"🔗 答申（サブページ）を {len(sub_page_links)} 件発見。")

    except requests.exceptions.RequestException as e:
        print(f"❌ トップページの取得に失敗しました: {e}")
        return

    total_downloaded_count = 0

    # 4. トップページのPDFをダウンロード
    print("\n--- 処理1: トップページのPDFをダウンロードします ---")
    for pdf_url in top_page_pdfs:
        # ファイル名の重複回避 (例: index_top_shiryo.pdf)
        file_name = f"index_top_{pdf_url.split('/')[-1]}"
        save_path = os.path.join(DOWNLOAD_DIR, file_name)

        if os.path.exists(save_path):
            print(f"   🟡 スキップ (既存): {file_name}")
            continue
        
        if download_pdf(pdf_url, save_path, session):
            total_downloaded_count += 1

    # 5. サブページを巡回してPDFをダウンロード
    print("\n--- 処理2: 答申サブページ内のPDFをダウンロードします ---")
    for i, sub_page_url in enumerate(sorted(list(sub_page_links))):
        
        # サブページのURLから固有IDを生成 (例: tosin_r060621)
        try:
            path_parts = sub_page_url.rstrip('/').split('/')
            unique_id = path_parts[-1].replace('.html', '')
        except:
            unique_id = f"doc_{i:03d}"
            
        print(f"\n--- 🌐 サブページ処理中 ({i+1}/{len(sub_page_links)}) [ID: {unique_id}] ---")

        try:
            time.sleep(1) 
            # session.get を使用
            sub_response = session.get(sub_page_url)
            sub_response.raise_for_status()
            sub_response.encoding = 'utf-8'
            sub_soup = BeautifulSoup(sub_response.text, 'html.parser')
            
            # PDFリンクの抽出と正規化
            sub_pdf_links = set()
            for a_tag in sub_soup.find_all('a', href=True):
                href = a_tag['href']
                if href.lower().endswith('.pdf'):
                    full_pdf_url = urljoin(sub_page_url, href)
                    cleaned_url = normalize_url(full_pdf_url)
                    sub_pdf_links.add(cleaned_url)

            if not sub_pdf_links:
                print("   🟡 このページではPDFが見つかりませんでした。")
                continue
            
            print(f"   -> {len(sub_pdf_links)} 個のPDFをダウンロードします...")
            
            # PDFダウンロードループ
            for sub_pdf_url in sub_pdf_links:
                # ファイル名の重複回避
                file_name = f"{unique_id}_{sub_pdf_url.split('/')[-1]}"
                save_path = os.path.join(DOWNLOAD_DIR, file_name)
                
                if os.path.exists(save_path):
                    print(f"   🟡 スキップ (既存): {file_name}")
                    continue
                
                # 共通セッションを渡してダウンロード
                if download_pdf(sub_pdf_url, save_path, session):
                    total_downloaded_count += 1

        except requests.exceptions.RequestException as e:
            print(f"❌ サブページ ({sub_page_url}) の取得に失敗しました: {e}")

    print(f"\n🎉 すべての処理が完了しました。合計 {total_downloaded_count} 個のPDFをダウンロードしました。")

if __name__ == "__main__":
    scrape_fsa_tosin()