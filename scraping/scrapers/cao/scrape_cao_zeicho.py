import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import os
import time
import re

# --- 設定 ---
BASE_URL_FILTER = "https://www.cao.go.jp/zei-cho" 
SAVE_DIR = "cao_zeicho_pdfs" 
REQUEST_DELAY = 0.5   # サーバー負荷軽減のため、リクエスト間に0.5秒待機
REQUEST_TIMEOUT = 10  # タイムアウト（秒）

# --- 1. 対象となる一覧ページのURLリストを生成 ---
def get_target_list_pages():
    """
    対象となるすべての「一覧ページ(index.html)」のURLリストを生成する
    """
    urls = []
    base_template = "https://www.cao.go.jp/zei-cho/gijiroku/{dir_name}/{year}/index.html"
    
    rules = [
        (1, "zeicho", 2013, 2025),
        (2, "ebpm", 2024, 2025),
        (3, "life", 2024, 2025),
        (5, "digital-noukan", 2024, 2025),
        (6, "noukan", 2018, 2022),
        (7, "sozoku-zoyo", 2022, 2022),
        (8, "rougo", 2019, 2019),
        (9, "renketsu", 2018, 2019),
        (10, "koku-han", 2016, 2016),
        (11, "kiso", 2014, 2014),
        (12, "discussion1", 2013, 2016),
        (13, "discussion2", 2013, 2014),
        (14, "discussion3", 2013, 2014),
    ]

    for rule_num, dir_name, start_year, end_year in rules:
        for year in range(start_year, end_year + 1):
            url = base_template.format(dir_name=dir_name, year=year)
            urls.append(url)
            
    print(f"🔍 {len(rules)}個のルールに基づき、合計 {len(urls)} 件の一覧ページをスキャン対象とします。")
    return urls

# --- 2. ページからリンクを抽出する関数 ---
# (v2から変更なし)
def get_links_from_page(page_url):
    """
    単一のHTMLページから、PDFリンクと内部HTMLリンクを抽出する。
    フィルタは 'https://www.cao.go.jp/zei-cho' で始まるもののみ。
    """
    pdf_links = set()
    html_links = set()
    
    print(f"\n🌐 ページスキャン中: {page_url}")
    time.sleep(REQUEST_DELAY) 
    
    try:
        response = requests.get(page_url, timeout=REQUEST_TIMEOUT, headers={'User-Agent': 'Mozilla/5.0'})
        
        if response.status_code == 404:
            print(f"🟡 ページなし (404): {page_url}")
            return set(), set() 

        response.raise_for_status() 
        response.encoding = response.apparent_encoding 
        soup = BeautifulSoup(response.text, 'html.parser')

        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            abs_url = urljoin(page_url, href)
            parsed_url = urlparse(abs_url)
            abs_url = parsed_url._replace(fragment="").geturl()

            # フィルタ: 'https://www.cao.go.jp/zei-cho' で始まるか
            if not abs_url.startswith(BASE_URL_FILTER):
                continue
            
            if not parsed_url.scheme.startswith('http'):
                continue

            # 分類
            if parsed_url.path.lower().endswith('.pdf'):
                pdf_links.add(abs_url)
            elif parsed_url.path.lower().endswith(('.html', '.htm')):
                html_links.add(abs_url)
                
        print(f"  -> PDF {len(pdf_links)}件, 詳細HTML {len(html_links)}件 を発見")
        return pdf_links, html_links

    except requests.exceptions.RequestException as e:
        print(f"❌ ページ取得失敗: {page_url} ({e})")
        return set(), set() 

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
# (*** ここが重要な変更点 ***)
def main():
    # 0. 保存用フォルダの作成 (v3)
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"📁 保存先フォルダ '{SAVE_DIR}' を確認しました。")

    all_pdf_links = set()  
    processed_pages = set() 
    detail_pages_to_scan = set() # L2 (kaiページ) のスキャン対象

    # 1. 指定された一覧ページを取得
    list_pages = get_target_list_pages()
    processed_pages.update(list_pages) 

    print("\n=== ステップ1: 一覧ページ (L1) からPDFと「kai」リンク (L2) を収集 ===")
    for list_page_url in list_pages:
        # L1ページをスキャン
        pdf_links, html_links = get_links_from_page(list_page_url)
        
        # (ルール1) L1で見つかったPDFはすべて追加
        all_pdf_links.update(pdf_links) 
        
        # (ルール2) L1で見つかったHTMLをフィルタリング
        for html_url in html_links:
            # URLに 'kai' が含まれているものだけを L2スキャン対象 にする
            if "kai" in html_url:
                detail_pages_to_scan.add(html_url)

    print(f"\n=== ステップ1完了: {len(all_pdf_links)}件のPDF (L1), {len(detail_pages_to_scan)}件の「kai」詳細ページ (L2) を発見 ===")

    # 2. 詳細ページ（L2 = 'kai'ページ）を探索してPDFを収集
    print("\n=== ステップ2: 「kai」詳細ページ (L2) 内のPDFをスキャン ===")
    
    for detail_page_url in list(detail_pages_to_scan):
        if detail_page_url in processed_pages: 
            continue
            
        # (ルール3) L2 ('kai'ページ) の中にあるPDFを収集
        pdf_links, _ = get_links_from_page(detail_page_url)
        processed_pages.add(detail_page_url) 
        
        all_pdf_links.update(pdf_links)

    print(f"\n=== ステップ2完了: PDF合計 (L1+L2) {len(all_pdf_links)}件 ===")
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
    print(f"処理したHTMLページ（一覧L1＋詳細L2）: {len(processed_pages)} 件")
    print(f"発見したユニークPDF URL: {len(all_pdf_links)} 件")
    print(f"ダウンロード成功（または既存）: {download_count} 件")

# スクリプトとして実行された場合のみ、関数を呼び出す
if __name__ == "__main__":
    main()