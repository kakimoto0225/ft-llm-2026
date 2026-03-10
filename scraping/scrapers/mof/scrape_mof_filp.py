import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import time

def scrape_mof_filp():
    base_url = "https://www.mof.go.jp/filp/publication/filp_report/index.html"
    # Save to 'pdfs/filp' relative to the script location
    save_dir = os.path.join(os.path.dirname(__file__), "pdfs", "filp")
    os.makedirs(save_dir, exist_ok=True)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    print(f"Scraping {base_url}...")
    try:
        response = requests.get(base_url, headers=headers)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        # Find all links to PDFs
        pdf_links = []
        for a in soup.find_all("a", href=True):
            href = a.get("href")
            text = a.get_text(strip=True)
            if href.lower().endswith(".pdf") and ("リポート" in text or "report" in text.lower()):
                pdf_links.append((urljoin(base_url, href), text))

        print(f"Found {len(pdf_links)} PDF links.")

        for url, text in pdf_links:
            filename = os.path.basename(url)
            filepath = os.path.join(save_dir, filename)
            
            if os.path.exists(filepath):
                print(f"Skipping existing file: {filename}")
                continue

            print(f"Downloading {filename}...")
            try:
                pdf_response = requests.get(url)
                pdf_response.raise_for_status()
                with open(filepath, "wb") as f:
                    f.write(pdf_response.content)
                time.sleep(1) # Be polite
            except Exception as e:
                print(f"Failed to download {url}: {e}")

    except Exception as e:
        print(f"Error scraping {base_url}: {e}")

if __name__ == "__main__":
    scrape_mof_filp()
