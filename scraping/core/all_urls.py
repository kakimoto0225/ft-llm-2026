"""
Complete URL definitions for all CAO, FSA, and MOF scrapers.

This module consolidates all target URLs from the 24 scraper programs
into a unified structure for the high-performance downloader.
"""

from typing import List, Dict
from dataclasses import dataclass, field


@dataclass
class ScraperConfig:
    """Configuration for a single scraper."""
    name: str
    description: str
    seed_urls: List[str]
    domain_filter: str
    save_dir: str
    crawl_depth: int = 2  # 1 = single page, 2 = follow links


# ============================================================================
# CAO (Cabinet Office / 内閣府) - 13 Scrapers
# ============================================================================

CAO_SCRAPERS = {
    "cao_esri": ScraperConfig(
        name="ESRI Working Papers",
        description="経済社会総合研究所 ワーキングペーパー",
        seed_urls=["https://www.esri.cao.go.jp/jp/esri/archive/new_wp/menu.html"],
        domain_filter="esri.cao.go.jp",
        save_dir="cao_esri_wp_pdfs",
        crawl_depth=1,
    ),
    "cao_esri_bun": ScraperConfig(
        name="ESRI Economic Analysis",
        description="経済分析",
        seed_urls=["https://www.esri.cao.go.jp/jp/esri/archive/bun/bun_all.html"],
        domain_filter="esri.cao.go.jp",
        save_dir="cao_esri_bun_pdfs",
        crawl_depth=2,
    ),
    "cao_esri_discus": ScraperConfig(
        name="ESRI Discussion Papers",
        description="ESRIディスカッションペーパー",
        seed_urls=["https://www.esri.cao.go.jp/jp/esri/archive/e_dis/e_discus.html"],
        domain_filter="esri.cao.go.jp",
        save_dir="cao_esri_e_dis_pdfs",
        crawl_depth=2,
    ),
    "cao_esri_rnote": ScraperConfig(
        name="ESRI Research Notes",
        description="ESRIリサーチノート",
        seed_urls=["https://www.esri.cao.go.jp/jp/esri/archive/e_rnote/menu.html"],
        domain_filter="esri.cao.go.jp",
        save_dir="cao_esri_e_rnote_pdfs",
        crawl_depth=1,
    ),
    "cao_getsurei": ScraperConfig(
        name="Monthly Economic Report",
        description="月例経済報告（過去）",
        seed_urls=["https://www5.cao.go.jp/keizai3/getsurei/kako_getsurei.html"],
        domain_filter="cao.go.jp",
        save_dir="cao_getsurei_backnumbers",
        crawl_depth=1,
    ),
    "cao_hotline": ScraperConfig(
        name="Regulatory Reform Hotline",
        description="規制改革ホットライン",
        seed_urls=["https://www8.cao.go.jp/kisei-kaikaku/suishin/hotline/h_index.html"],
        domain_filter="cao.go.jp",
        save_dir="cao_hotline_pdfs",
        crawl_depth=1,
    ),
    "cao_kisei": ScraperConfig(
        name="Regulatory Reform Council",
        description="規制改革推進会議",
        seed_urls=["https://www8.cao.go.jp/kisei-kaikaku/kisei/meeting/meeting.html"],
        domain_filter="cao.go.jp",
        save_dir="cao_kisei_kaikaku_pdfs",
        crawl_depth=2,
    ),
    "cao_pfi": ScraperConfig(
        name="PFI Case Studies",
        description="PFI事例集（地域別）",
        seed_urls=[
            "https://www8.cao.go.jp/pfi/pfi_jouhou/jireishuu/hokkaido.html",
            "https://www8.cao.go.jp/pfi/pfi_jouhou/jireishuu/tohoku.html",
            "https://www8.cao.go.jp/pfi/pfi_jouhou/jireishuu/kanto.html",
            "https://www8.cao.go.jp/pfi/pfi_jouhou/jireishuu/chubu.html",
            "https://www8.cao.go.jp/pfi/pfi_jouhou/jireishuu/kinki.html",
            "https://www8.cao.go.jp/pfi/pfi_jouhou/jireishuu/chugoku.html",
            "https://www8.cao.go.jp/pfi/pfi_jouhou/jireishuu/kyushu.html",
        ],
        domain_filter="cao.go.jp",
        save_dir="cao_pfi_pdfs",
        crawl_depth=1,
    ),
    "cao_shimon": ScraperConfig(
        name="Economic & Fiscal Policy Council",
        description="経済財政諮問会議",
        seed_urls=["https://www5.cao.go.jp/keizai-shimon/index.html"],
        domain_filter="cao.go.jp",
        save_dir="cao_keizai_shimon_pdfs",
        crawl_depth=2,
    ),
    "cao_watcher": ScraperConfig(
        name="Economy Watchers Survey",
        description="景気ウォッチャー調査",
        seed_urls=["https://www5.cao.go.jp/keizai3/watcher_index.html"],
        domain_filter="cao.go.jp",
        save_dir="cao_watcher_menu_pdfs_unique",
        crawl_depth=2,
    ),
    "cao_whitepaper": ScraperConfig(
        name="Economic & Fiscal White Paper",
        description="経済財政白書",
        seed_urls=["https://www5.cao.go.jp/keizai3/whitepaper2.html"],
        domain_filter="cao.go.jp",
        save_dir="cao_whitepaper",
        crawl_depth=1,
    ),
    "cao_zeicho": ScraperConfig(
        name="Tax Commission",
        description="税制調査会 議事録",
        seed_urls=[
            f"https://www.cao.go.jp/zei-cho/gijiroku/zeicho{year}/index.html"
            for year in ["", "21", "22", "23", "24", "25", "26"]
        ],
        domain_filter="cao.go.jp/zei-cho",
        save_dir="cao_zeicho_pdfs",
        crawl_depth=2,
    ),
    "esri_di": ScraperConfig(
        name="ESRI Diffusion Index",
        description="景気動向指数",
        seed_urls=["https://www.esri.cao.go.jp/jp/stat/di/di.html"],
        domain_filter="esri.cao.go.jp",
        save_dir="esri_di_pdfs",
        crawl_depth=1,
    ),
}


# ============================================================================
# FSA (Financial Services Agency / 金融庁) - 7 Scrapers
# ============================================================================

def _generate_fsa_news_urls() -> List[str]:
    """Generate FSA news index URLs (H12-H30, R1-R6)."""
    urls = ["https://www.fsa.go.jp/news/index.html"]
    # Heisei 12-30
    for i in range(12, 31):
        urls.append(f"https://www.fsa.go.jp/news/{i}_news_menu.html")
    # Reiwa 1-6
    for i in range(1, 7):
        urls.append(f"https://www.fsa.go.jp/news/r{i}_news_menu.html")
    return urls


def _generate_fsa_sesc_urls() -> List[str]:
    """Generate FSA SESC press release URLs."""
    urls = []
    for year in range(2015, 2026):
        urls.append(f"https://www.fsa.go.jp/sesc/news/c_{year}/c_{year}.html")
    return urls


FSA_SCRAPERS = {
    "fsa_gijiroku": ScraperConfig(
        name="FSA Council Minutes",
        description="金融審議会 議事録・資料",
        seed_urls=["https://www.fsa.go.jp/singi/singi_kinyu/base_gijiroku.html"],
        domain_filter="fsa.go.jp",
        save_dir="fsa_soukai_pdfs",
        crawl_depth=2,
    ),
    "fsa_kyousou": ScraperConfig(
        name="FSA Competitiveness",
        description="金融競争力強化",
        seed_urls=["https://www.fsa.go.jp/policy/kyousouryokukyouka/index.html"],
        domain_filter="fsa.go.jp",
        save_dir="fsa_kyousouryoku",
        crawl_depth=1,
    ),
    "fsa_news": ScraperConfig(
        name="FSA News",
        description="金融庁 新着情報（H12～R6）",
        seed_urls=_generate_fsa_news_urls(),
        domain_filter="fsa.go.jp",
        save_dir="fsa_news_pdfs",
        crawl_depth=2,
    ),
    "fsa_sesc": ScraperConfig(
        name="SESC Press Releases",
        description="SESC報道発表",
        seed_urls=_generate_fsa_sesc_urls(),
        domain_filter="fsa.go.jp",
        save_dir="fsa_sesc_pdfs",
        crawl_depth=2,
    ),
    "fsa_tosin": ScraperConfig(
        name="FSA Council Reports",
        description="金融審議会 答申",
        seed_urls=["https://www.fsa.go.jp/singi/singi_kinyu/base_tousin.html"],
        domain_filter="fsa.go.jp",
        save_dir="fsa_tosin_pdfs",
        crawl_depth=2,
    ),
    "fsa_lawguide": ScraperConfig(
        name="FSA Law Guide",
        description="法令適用事前確認手続",
        seed_urls=["https://www.fsa.go.jp/common/law/guide.html"],
        domain_filter="fsa.go.jp",
        save_dir="fsa_lawguides",
        crawl_depth=1,
    ),
    "fsa_reports": ScraperConfig(
        name="FSA Policy Summary",
        description="政策サマリー",
        seed_urls=["https://www.fsa.go.jp/policy/summary.html"],
        domain_filter="fsa.go.jp",
        save_dir="fsa_reports",
        crawl_depth=1,
    ),
}


# ============================================================================
# MOF (Ministry of Finance / 財務省) - 4 Scrapers
# ============================================================================

def _generate_mof_archive_urls() -> List[str]:
    """Generate MOF budget archive URLs (S39-R7)."""
    base = "https://www.bb.mof.go.jp/archive/"
    urls = []
    # Showa 39-64
    for y in range(39, 65):
        urls.append(f"{base}showa{y}.html")
    # Heisei 1-31
    for y in range(1, 32):
        urls.append(f"{base}heisei{y}.html")
    # Reiwa 1-7
    for y in range(1, 8):
        urls.append(f"{base}reiwa{y}.html")
    return urls


def _generate_mof_debt_urls() -> List[str]:
    """Generate MOF debt management report URLs (2020-2025)."""
    base = "https://www.mof.go.jp/jgbs/publication/debt_management_report/"
    return [f"{base}{year}/index.html" for year in range(2020, 2026)]


MOF_SCRAPERS = {
    "mof_filp": ScraperConfig(
        name="MOF FILP Report",
        description="財政投融資レポート",
        seed_urls=["https://www.mof.go.jp/filp/publication/filp_report/index.html"],
        domain_filter="mof.go.jp",
        save_dir="mof_filp_pdfs",
        crawl_depth=2,
    ),
    "mof_debt": ScraperConfig(
        name="MOF Debt Management Reports",
        description="国債管理レポート（R2～R7）",
        seed_urls=_generate_mof_debt_urls(),
        domain_filter="mof.go.jp",
        save_dir="mof_debt_management_reports",
        crawl_depth=1,
    ),
    "mof_tax": ScraperConfig(
        name="MOF Tax Reform",
        description="税制改正の概要",
        seed_urls=["https://www.mof.go.jp/tax_policy/tax_reform/outline/index.html"],
        domain_filter="mof.go.jp",
        save_dir="mof_tax_reform",
        crawl_depth=1,
    ),
    "mof_yosan": ScraperConfig(
        name="MOF Budget Archive",
        description="予算書アーカイブ（S39～R7）",
        seed_urls=_generate_mof_archive_urls(),
        domain_filter="mof.go.jp",
        save_dir="mof_archive_pdfs_v2",
        crawl_depth=1,
    ),
}


# ============================================================================
# Combined Configuration
# ============================================================================

ALL_SCRAPERS: Dict[str, ScraperConfig] = {
    **{f"CAO_{k}": v for k, v in CAO_SCRAPERS.items()},
    **{f"FSA_{k}": v for k, v in FSA_SCRAPERS.items()},
    **{f"MOF_{k}": v for k, v in MOF_SCRAPERS.items()},
}


def get_all_seed_urls() -> Dict[str, List[str]]:
    """Get all seed URLs organized by agency."""
    return {
        "CAO": [url for cfg in CAO_SCRAPERS.values() for url in cfg.seed_urls],
        "FSA": [url for cfg in FSA_SCRAPERS.values() for url in cfg.seed_urls],
        "MOF": [url for cfg in MOF_SCRAPERS.values() for url in cfg.seed_urls],
    }


def get_scrapers_by_agency(agency: str) -> Dict[str, ScraperConfig]:
    """Get all scrapers for a specific agency."""
    if agency == "CAO":
        return CAO_SCRAPERS
    elif agency == "FSA":
        return FSA_SCRAPERS
    elif agency == "MOF":
        return MOF_SCRAPERS
    else:
        return ALL_SCRAPERS


def count_seed_urls() -> Dict[str, int]:
    """Count seed URLs per agency."""
    seeds = get_all_seed_urls()
    return {k: len(v) for k, v in seeds.items()}


# Print summary when run directly
if __name__ == "__main__":
    print("=" * 60)
    print("Scraper Configuration Summary")
    print("=" * 60)

    for agency, scrapers in [("CAO", CAO_SCRAPERS), ("FSA", FSA_SCRAPERS), ("MOF", MOF_SCRAPERS)]:
        total_urls = sum(len(s.seed_urls) for s in scrapers.values())
        print(f"\n{agency}: {len(scrapers)} scrapers, {total_urls} seed URLs")
        for name, cfg in scrapers.items():
            print(f"  - {name}: {len(cfg.seed_urls)} URLs -> {cfg.save_dir}")

    counts = count_seed_urls()
    print(f"\nTotal: {sum(counts.values())} seed URLs across all agencies")
