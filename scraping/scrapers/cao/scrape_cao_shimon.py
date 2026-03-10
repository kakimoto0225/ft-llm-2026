import requests
import os
import time 
from bs4 import BeautifulSoup
from urllib.parse import urljoin 

def download_pdf(pdf_url, save_path, session):
    """PDFをダウンロードする共通関数"""
    try:
        print(f"   ⬇️ ダウンロード中: {save_path.split(os.sep)[-1]}")
        # サーバー負荷軽減のため待機
        time.sleep(1) 
        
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

def scrape_cao_shimon():
    # 1. 基本設定
    INDEX_URL = 'https://www5.cao.go.jp/keizai-shimon/index.html'
    DOWNLOAD_DIR = 'cao_keizai_shimon_pdfs' 

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{DOWNLOAD_DIR}' を確認しました。")

    # 効率化のためセッションを維持
    session = requests.Session()
    
    # 収集用のセット
    top_page_pdfs = set()     # 要求1: トップページのPDF
    sub_page_links = set()    # 要求2: サブページ(HTML)のURL
    
    try:
        # 2. トップページの解析
        print(f"\n--- 🌐 トップページにアクセス中: {INDEX_URL} ---")
        time.sleep(1)
        response = session.get(INDEX_URL)
        response.raise_for_status() 
        # このサイトはShift_JIS
        response.encoding = 'Shift_JIS' 
        soup = BeautifulSoup(response.text, 'html.parser')

        # 3. トップページ内のリンクを分類
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            # 相対パスを絶対URLに変換
            full_url = urljoin(INDEX_URL, href)

            # (要求1) PDFファイルの場合
            if href.lower().endswith('.pdf'):
                top_page_pdfs.add(full_url)
            
            # (要求2) 指定された議事録ページ(HTML)の場合
            elif 'keizai-shimon/kaigi/minutes/' in full_url and not href.lower().endswith('.pdf'):
                sub_page_links.add(full_url)
        
        print(f"🔗 トップページのPDFを {len(top_page_pdfs)} 件発見。")
        print(f"🔗 議事録ページ（サブページ）を {len(sub_page_links)} 件発見。")

    except requests.exceptions.RequestException as e:
        print(f"❌ トップページの取得に失敗しました: {e}")
        return
    except Exception as e:
        print(f"❌ 予期せぬエラーが発生しました: {e}")
        return

    total_downloaded_count = 0

    # 4. (要求1) トップページのPDFをダウンロード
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

    # 5. (要求2) サブページ(議事録ページ)を巡回してPDFをダウンロード
    print("\n--- 処理2: 議事録サブページ内のPDFをダウンロードします ---")
    for i, sub_page_url in enumerate(sorted(list(sub_page_links))):
        
        # サブページのURLから固有IDを生成 (例: kaigi_minutes_2024_01)
        try:
            path_segment = sub_page_url.split('keizai-shimon/')[-1]
            unique_id = path_segment.strip('/').replace('.html', '').replace('/', '_')
        except:
            unique_id = f"sub_page_{i:03d}" # 代替ID
            
        print(f"\n--- 🌐 サブページ処理中 ({i+1}/{len(sub_page_links)}) [ID: {unique_id}] ---")

        try:
            time.sleep(1) # ページアクセス前に待機
            sub_response = session.get(sub_page_url)
            sub_response.raise_for_status()
            sub_response.encoding = 'Shift_JIS'
            sub_soup = BeautifulSoup(sub_response.text, 'html.parser')
            
            sub_pdf_links = set()
            for a_tag in sub_soup.find_all('a', href=True):
                href = a_tag['href']
                if href.lower().endswith('.pdf'):
                    sub_pdf_links.add(urljoin(sub_page_url, href))

            if not sub_pdf_links:
                print("   🟡 このサブページではPDFが見つかりませんでした。")
                continue
            
            print(f"   -> {len(sub_pdf_links)} 個のPDFをダウンロードします...")
            
            # サブページ内のPDFをダウンロード
            for sub_pdf_url in sub_pdf_links:
                # ファイル名の重複回避 
                file_name = f"{unique_id}_{sub_pdf_url.split('/')[-1]}"
                save_path = os.path.join(DOWNLOAD_DIR, file_name)
                
                if os.path.exists(save_path):
                    print(f"   🟡 スキップ (既存): {file_name}")
                    continue
                
                if download_pdf(sub_pdf_url, save_path, session):
                    total_downloaded_count += 1

        except requests.exceptions.RequestException as e:
            print(f"❌ サブページ ({sub_page_url}) の取得に失敗しました: {e}")
        except Exception as e:
            print(f"❌ 予期せぬエラーが発生しました: {e}")

    print(f"\n🎉 すべての処理が完了しました。合計 {total_downloaded_count} 個のPDFをダウンロードしました。")

if __name__ == "__main__":
    scrape_cao_shimon()