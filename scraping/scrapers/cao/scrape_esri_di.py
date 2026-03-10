import requests
import os
import time 
from bs4 import BeautifulSoup
from urllib.parse import urljoin 

def scrape_esri_di():
    # 1. 基本設定
    TARGET_URL = 'https://www.esri.cao.go.jp/jp/stat/di/di.html'
    DOWNLOAD_DIR = 'esri_di_pdfs' 

    # 2. 保存用フォルダの作成
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{DOWNLOAD_DIR}' を確認しました。")

    try:
        # 3. WebページのHTMLを取得
        print(f"🌐 ターゲットURLにアクセス中: {TARGET_URL}")
        
        # サーバー負荷軽減のため待機
        time.sleep(1) 
        
        response = requests.get(TARGET_URL)
        response.raise_for_status() 
        # このサイトはUTF-8でエンコードされている
        response.encoding = 'utf-8' 

        # 4. HTMLの解析
        soup = BeautifulSoup(response.text, 'html.parser')

        # 5. PDFリンクの抽出 (単一階層)
        pdf_links = set() 
        
        # ページ内の全ての <a> タグの中から、hrefが'.pdf'で終わるものを探す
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
            
            # ダウンロードごとに1秒待機
            time.sleep(1) 
            
            file_name = pdf_url.split('/')[-1]
            save_path = os.path.join(DOWNLOAD_DIR, file_name)

            if os.path.exists(save_path):
                print(f"🟡 ({i+1}/{len(pdf_links)}) スキップ (既存): {file_name}")
                continue

            try:
                print(f"⬇️ ({i+1}/{len(pdf_links)}) ダウンロード中: {file_name}")
                pdf_response = requests.get(pdf_url, stream=True)
                pdf_response.raise_for_status()

                # 'wb' (write binary) モードで保存
                with open(save_path, 'wb') as f:
                    for chunk in pdf_response.iter_content(chunk_size=8192):
                        f.write(chunk)
                
                print(f"✅ 保存完了")

            except requests.exceptions.RequestException as e:
                print(f"❌ ダウンロード失敗 ({file_name}): {e}")

        print("\n🎉 すべての処理が完了しました。")

    except requests.exceptions.RequestException as e:
        print(f"❌ ページの取得に失敗しました: {e}")
    except Exception as e:
        print(f"❌ 予期せぬエラーが発生しました: {e}")

if __name__ == "__main__":
    scrape_esri_di()