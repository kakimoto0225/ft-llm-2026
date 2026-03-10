import requests
import os
import time # 待機時間を入れるためにインポート
from bs4 import BeautifulSoup
from urllib.parse import urljoin 

def scrape_cao_getsurei():
    # 1. 基本設定
    # ターゲットURL
    TARGET_URL = 'https://www5.cao.go.jp/keizai3/getsurei/kako_getsurei.html'
    
    # 保存先フォルダ名
    DOWNLOAD_DIR = 'cao_getsurei_backnumbers' 

    # 2. 保存用フォルダの作成
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{DOWNLOAD_DIR}' を確認しました。")

    try:
        # 3. WebページのHTMLを取得
        print(f"🌐 ターゲットURLにアクセス中: {TARGET_URL}")
        response = requests.get(TARGET_URL)
        response.raise_for_status() 
        
        # 文字化け対策
        response.encoding = 'Shift_JIS'

        # 4. HTMLの解析
        soup = BeautifulSoup(response.text, 'html.parser')

        # 5. PDFリンクの抽出
        pdf_links = set() 
        
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            
            if href.lower().endswith('.pdf'):
                # 相対URLを絶対URLに変換
                full_url = urljoin(TARGET_URL, href)
                pdf_links.add(full_url)

        if not pdf_links:
            print("❌ PDFリンクが見つかりませんでした。")
            return

        print(f"🔗 {len(pdf_links)} 個のユニークなPDFリンクを発見しました。ダウンロードを開始します...")

        # 6. PDFファイルのダウンロード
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
                print(f"❌ ダウンロード失敗: {file_name} ({e})")

        print("🎉 すべてのダウンロードが完了しました。")

    except requests.exceptions.RequestException as e:
        print(f"❌ ページの取得に失敗しました: {e}")
    except Exception as e:
        print(f"❌ 予期せぬエラーが発生しました: {e}")

# スクリプトとして実行された場合のみ、関数を呼び出す
if __name__ == "__main__":
    scrape_cao_getsurei()