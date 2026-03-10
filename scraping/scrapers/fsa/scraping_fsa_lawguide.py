import requests
import os
from bs4 import BeautifulSoup
from urllib.parse import urljoin # URLを結合するために使用

def scrape_fsa_pdfs():
    # 1. 基本設定
    TARGET_URL = 'https://www.fsa.go.jp/common/law/guide.html'
    DOWNLOAD_DIR = 'fsa_pdfs' # PDFを保存するフォルダ名

    # 2. 保存用フォルダの作成
    # exist_ok=True は、フォルダが既に存在してもエラーにしないオプション
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{DOWNLOAD_DIR}' を確認しました。")

    try:
        # 3. WebページのHTMLを取得
        print(f"🌐 ターゲットURLにアクセス中: {TARGET_URL}")
        response = requests.get(TARGET_URL)
        # HTTPエラー（404, 500など）があれば、ここで例外を発生させる
        response.raise_for_status() 
        # 文字化け防止（金融庁サイトはUTF-8でエンコードされている）
        response.encoding = 'utf-8' 

        # 4. HTMLの解析
        soup = BeautifulSoup(response.text, 'html.parser')

        # 5. PDFリンクの抽出
        pdf_links = set() # 重複を避けるためにset（集合）を使用
        
        # ページ内の全ての <a> タグ（リンク）を探す
        # href=True は、href属性を持つタグのみを対象にする
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            
            # リンクのhref属性が '.pdf' で終わるものを探す
            if href.lower().endswith('.pdf'):
                # 相対URL (例: /common/law/file.pdf) を
                # 絶対URL (例: https://...) に変換
                full_url = urljoin(TARGET_URL, href)
                pdf_links.add(full_url)

        if not pdf_links:
            print("❌ PDFリンクが見つかりませんでした。")
            return

        print(f"🔗 {len(pdf_links)} 個のユニークなPDFリンクを発見しました。ダウンロードを開始します...")

        # 6. PDFファイルのダウンロード
        for i, pdf_url in enumerate(pdf_links):
            # URLからファイル名を取得 (例: .../all.pdf -> all.pdf)
            file_name = pdf_url.split('/')[-1]
            # 保存パスを決定 (例: fsa_pdfs/all.pdf)
            save_path = os.path.join(DOWNLOAD_DIR, file_name)

            # ファイルが既に存在する場合はスキップ
            if os.path.exists(save_path):
                print(f"🟡 ({i+1}/{len(pdf_links)}) スキップ (既存): {file_name}")
                continue

            try:
                #  PDFファイル本体をダウンロード
                print(f"⬇️ ({i+1}/{len(pdf_links)}) ダウンロード中: {file_name}")
                pdf_response = requests.get(pdf_url, stream=True)
                pdf_response.raise_for_status()

                # 'wb' (write binary) モードでファイルに書き込む
                # PDFはテキストではなくバイナリファイルのため 'wb' が必須
                with open(save_path, 'wb') as f:
                    # iter_contentを使うと、大きなファイルでもメモリを圧迫せずに
                    # 少しずつダウンロードして書き込める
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
    scrape_fsa_pdfs()