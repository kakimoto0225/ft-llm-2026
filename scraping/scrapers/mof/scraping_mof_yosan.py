import requests
import os
import time 
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse, urlunparse 

# --- URL正規化のための関数 ---
def normalize_url(url):
    """URLからクエリパラメータとフラグメントを除去し、正規化する"""
    parsed = urlparse(url)
    return urlunparse(parsed._replace(query='', fragment=''))
# ------------------------------

def generate_archive_urls():
    """昭和39年〜令和7年までの全アーカイブURLを生成する"""
    BASE_URL = 'https://www.bb.mof.go.jp/archive/'
    archive_paths = []

    # 1. 昭和 (S39年〜S64年) 
    for y in range(39, 65): 
        archive_paths.append(f"showa{y}")

    # 2. 平成 (H1年〜H31年)
    for y in range(1, 32): 
        archive_paths.append(f"heisei{y}") # 例: heisei1, heisei10

    # 3. 令和 (R1年〜R7年) 
    for y in range(1, 8): 
        archive_paths.append(f"reiwa{y}") # 例: reiwa1, reiwa7
        
    # URLリストの生成 
    target_urls = [f"{BASE_URL}{path}.html" for path in archive_paths]
    return target_urls

def scrape_mof_archive():
    
    # 1. ターゲットURLリストの生成
    TARGET_URLS = generate_archive_urls()
    DOWNLOAD_DIR = 'mof_archive_pdfs_v2' 

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{DOWNLOAD_DIR}' を確認しました。")

    session = requests.Session()
    total_downloaded_count = 0
    
    # 2. URLリストを一つずつ処理するループ
    for i, page_url in enumerate(TARGET_URLS):
        
        # 固有IDの生成 
        try:
            # unique_idとして 'showa39', 'heisei1' などを利用
            unique_id = page_url.split('/')[-1].replace('.html', '')
        except:
            unique_id = f"report_{i:03d}"

        print(f"\n--- 🌐 処理中 ({i+1}/{len(TARGET_URLS)}) [年次ID: {unique_id}] ---")
        
        # サーバー負荷軽減のため、ページアクセス前に待機
        time.sleep(1) 
        
        try:
            # 3. WebページのHTMLを取得
            response = session.get(page_url)
            
            if response.status_code == 404:
                print(f"❌ ページが見つかりませんでした (404 Not Found)。スキップします。")
                continue
                
            response.raise_for_status() 
            response.encoding = 'Shift_JIS' 

            # 4. HTMLの解析
            soup = BeautifulSoup(response.text, 'html.parser')

            # 5. PDFリンクの抽出 (単一階層)
            pdf_links = set() 
            
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                
                if href.lower().endswith('.pdf'):
                    full_url = urljoin(page_url, href)
                    pdf_links.add(full_url)
            
            # PDFリンクを正規化して重複を排除
            cleaned_pdf_links = {normalize_url(link) for link in pdf_links}

            if not cleaned_pdf_links:
                print("   🟡 このページではPDFリンクが見つかりませんでした。")
                continue

            print(f"   -> {len(cleaned_pdf_links)} 個のPDFをダウンロードします...")

            # 6. PDFファイルのダウンロード
            for j, pdf_url in enumerate(cleaned_pdf_links):
                
                # サーバー負荷軽減のため、ダウンロードごとに待機
                time.sleep(1) 
                
                # ファイル名のユニーク化 
                file_name_original = pdf_url.split('/')[-1]
                new_file_name = f"{unique_id}_{file_name_original}" 
                save_path = os.path.join(DOWNLOAD_DIR, new_file_name)
                
                if os.path.exists(save_path):
                    print(f"   🟡 スキップ (既存): {new_file_name}")
                    continue

                # ダウンロード実行
                try:
                    print(f"   ⬇️ ({j+1}/{len(cleaned_pdf_links)}) ダウンロード中: {new_file_name}")
                    pdf_response = session.get(pdf_url, stream=True)
                    pdf_response.raise_for_status()

                    with open(save_path, 'wb') as f:
                        for chunk in pdf_response.iter_content(chunk_size=8192):
                            f.write(chunk)
                    
                    print(f"   ✅ 保存完了")
                    total_downloaded_count += 1

                except requests.exceptions.RequestException as e:
                    print(f"   ❌ ダウンロード失敗 ({new_file_name}): {e}")

        except requests.exceptions.RequestException as e:
            # ページ自体へのアクセスエラー
            print(f"❌ ページの取得に失敗しました: {e}")
        except Exception as e:
            print(f"❌ 予期せぬエラーが発生しました: {e}")

    print(f"\n🎉 すべての処理が完了しました。合計 {total_downloaded_count} 個のPDFをダウンロードしました。")

if __name__ == "__main__":
    scrape_mof_archive()