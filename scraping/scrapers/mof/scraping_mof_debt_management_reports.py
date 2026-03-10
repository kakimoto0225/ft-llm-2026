import requests
import os
import time # 待機時間を入れるためにインポート
from bs4 import BeautifulSoup
from urllib.parse import urljoin 

def scrape_mof_debt_reports():
    
    # 1. 処理対象とするURLのリストを定義
    TARGET_URLS = [
        'https://www.mof.go.jp/jgbs/publication/debt_management_report/2025/index.html',
        'https://www.mof.go.jp/jgbs/publication/debt_management_report/2024/index.html',
        'https://www.mof.go.jp/jgbs/publication/debt_management_report/2023/index.html',
        'https://www.mof.go.jp/jgbs/publication/debt_management_report/2022/index.html',
        'https://www.mof.go.jp/jgbs/publication/debt_management_report/2021/index.html',
        'https://www.mof.go.jp/jgbs/publication/debt_management_report/2020/index.html'
    ]
    
    # 2. 基本設定 (保存先フォルダ)
    DOWNLOAD_DIR = 'mof_debt_management_reports' 

    # 3. 保存用フォルダの作成
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{DOWNLOAD_DIR}' を確認しました。")

    # 4. URLリストを一つずつ処理するループ
    for page_url in TARGET_URLS:
        print(f"\n--- 🌐 ページの処理を開始します: {page_url} ---")
        
        try:
            # 5. WebページのHTMLを取得
            response = requests.get(page_url)
            response.raise_for_status() 
            response.encoding = 'utf-8' 

            # 6. HTMLの解析
            soup = BeautifulSoup(response.text, 'html.parser')

            # 7. PDFリンクの抽出
            pdf_links = set() 
            
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                
                if href.lower().endswith('.pdf'):
                    # ページ自身のURL(page_url)を基準に絶対URLへ変換
                    full_url = urljoin(page_url, href)
                    pdf_links.add(full_url)

            if not pdf_links:
                print("❌ このページではPDFリンクが見つかりませんでした。")
                continue # 次のURLの処理へ移る

            print(f"🔗 {len(pdf_links)} 個のPDFを発見。ダウンロードを開始します...")

            # 8. PDFファイルのダウンロード (内側ループ)
            for i, pdf_url in enumerate(pdf_links):
                
                # --- サーバー負荷軽減のための待機 ---
                print("... 1秒待機 (サーバー負荷軽減のため)")
                time.sleep(1) 
                # ------------------------------------

                file_name = pdf_url.split('/')[-1]
                save_path = os.path.join(DOWNLOAD_DIR, file_name)

                if os.path.exists(save_path):
                    print(f"🟡 ({i+1}/{len(pdf_links)}) スキップ (既存): {file_name}")
                    continue

                try:
                    print(f"⬇️ ({i+1}/{len(pdf_links)}) ダウンロード中: {file_name}")
                    pdf_response = requests.get(pdf_url, stream=True)
                    pdf_response.raise_for_status()

                    with open(save_path, 'wb') as f:
                        for chunk in pdf_response.iter_content(chunk_size=8192):
                            f.write(chunk)
                    
                    print(f"✅ 保存完了: {save_path}")

                except requests.exceptions.RequestException as e:
                    print(f"❌ ダウンロード失敗 ({file_name}): {e}")

        except requests.exceptions.RequestException as e:
            print(f"❌ ページ自体の取得に失敗しました: {e}")
        except Exception as e:
            print(f"❌ 予期せぬエラーが発生しました: {e}")

    print("\n🎉 すべてのURLの処理が完了しました。")

# スクリプトとして実行された場合のみ、関数を呼び出す
if __name__ == "__main__":
    scrape_mof_debt_reports()