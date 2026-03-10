import requests
import os
import time 
from bs4 import BeautifulSoup
from urllib.parse import urljoin 
import re 

def scrape_cao_watcher_unique_save():
    # 1. 基本設定
    INDEX_URL = 'https://www5.cao.go.jp/keizai3/watcher_index.html'
    DOWNLOAD_DIR = 'cao_watcher_menu_pdfs_unique' 

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{DOWNLOAD_DIR}' を確認しました。")


    sub_page_links = set()
    try:
        print(f"\n--- 🌐 トップページにアクセス中: {INDEX_URL} ---")
        time.sleep(1) 
        response = requests.get(INDEX_URL)
        response.raise_for_status() 
        response.encoding = 'Shift_JIS' 
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # 'watcher/menu' フィルターでリンクを抽出
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            if not href.lower().endswith('.pdf') and 'watcher/menu' in href:
                full_url = urljoin(INDEX_URL, href)
                sub_page_links.add(full_url)

        if not sub_page_links:
            print("❌ レポート詳細ページへのリンク（'watcher/menu' リンク）が見つかりませんでした。処理を終了します。")
            return
        print(f"🔗 {len(sub_page_links)} 件のレポート詳細リンクを抽出しました。")

    except requests.exceptions.RequestException as e:
        print(f"❌ トップページの取得に失敗しました: {e}")
        return
    except Exception as e:
        print(f"❌ 予期せぬエラーが発生しました: {e}")
        return

    total_downloaded_count = 0
    # 2. 抽出したサブページリンクを順に処理し、PDFをダウンロード 
    for i, sub_page_url in enumerate(sorted(list(sub_page_links))):

        try:
            path_segment = sub_page_url.split('/keizai3/')[-1]
            unique_id = path_segment.strip('/').replace('.html', '').replace('/', '_').replace('.', '_')
        except:
            unique_id = f"report_{i:03d}" # 失敗時の代替ID
            
        print(f"\n--- 🌐 サブページ処理中 ({i+1}/{len(sub_page_links)}) [ID: {unique_id}] ---")
        
        time.sleep(1) 
        
        try:
            sub_response = requests.get(sub_page_url)
            sub_response.raise_for_status()
            sub_response.encoding = 'Shift_JIS' 
            
            sub_soup = BeautifulSoup(sub_response.text, 'html.parser')

            pdf_links = set()
            for a_tag in sub_soup.find_all('a', href=True):
                href = a_tag['href']
                if href.lower().endswith('.pdf'):
                    full_pdf_url = urljoin(sub_page_url, href)
                    pdf_links.add(full_pdf_url)

            if not pdf_links:
                print("   🟡 このサブページではPDFが見つかりませんでした。")
                continue

            print(f"   -> {len(pdf_links)} 個のPDFをダウンロードします...")

            # 3. PDFファイルのダウンロード
            for j, pdf_url in enumerate(pdf_links):
                
                time.sleep(1) 

                file_name_original = pdf_url.split('/')[-1].split('?')[0] 
                new_file_name = f"{unique_id}_{file_name_original}" 
                save_path = os.path.join(DOWNLOAD_DIR, new_file_name)

                if os.path.exists(save_path):
                    print(f"   🟡 ({j+1}/{len(pdf_links)}) スキップ (既存): {new_file_name}")
                    continue

                try:
                    print(f"   ⬇️ ({j+1}/{len(pdf_links)}) ダウンロード中: {new_file_name}")
                    pdf_response = requests.get(pdf_url, stream=True)
                    pdf_response.raise_for_status()

                    with open(save_path, 'wb') as f:
                        for chunk in pdf_response.iter_content(chunk_size=8192):
                            f.write(chunk)
                    
                    print(f"   ✅ 保存完了")
                    total_downloaded_count += 1

                except requests.exceptions.RequestException as e:
                    print(f"   ❌ ダウンロード失敗 ({new_file_name}): {e}")

        except requests.exceptions.RequestException as e:
            print(f"❌ サブページ ({sub_page_url}) の取得に失敗しました: {e}")

    print(f"\n🎉 すべての処理が完了しました。合計 {total_downloaded_count} 個のPDFをダウンロードしました。")

if __name__ == "__main__":
    scrape_cao_watcher_unique_save()