from __future__ import annotations

import os
import json
from typing import Dict, Any

from config import (
    OUTPUT_PATH,
    FTI_SECTIONS,
    FTI_PROGRAMS,
    FTI_STAF,
    FTI_UNDUHAN,
    FTI_BERITA,
)
from utils import fetch_html, parse_page, extract_tabs, canonicalize_url

def ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)

def scrape_page(url: str, label: str = None, extract_tabs_flag: bool = False) -> Dict[str, Any]:
    """Scrape halaman - universal function untuk semua jenis halaman"""
    fr = fetch_html(url)
    if not fr:
        if label:
            return {"url": url, "label": label, "title": "", "article": "", "tabs": {}, "links": [url]}
        return {"url": url, "title": "", "text": "", "links": []}
    
    final_url = canonicalize_url(fr.url)
    title, text, _links, soup = parse_page(final_url, fr.html)
    
    # Untuk program: extract tabs dan gunakan field "article"
    if label or extract_tabs_flag:
        tabs = extract_tabs(soup) if soup else {}
        return {
            "url": final_url,
            "label": label or "",
            "title": title,
            "article": text,
            "tabs": tabs,
            "links": [final_url],
        }
    
    # Untuk halaman sederhana: gunakan field "text"
    return {"url": final_url, "title": title, "text": text, "links": []}

def main():
    ensure_dir(OUTPUT_PATH)
    out: Dict[str, Any] = {}

    # Sections (simpan langsung di root dengan key dari FTI_SECTIONS)
    # Hanya sections yang tidak ada di kategori lain
    sections_only = {k: v for k, v in FTI_SECTIONS.items() 
                     if k not in ["berita", "pimpinan", "staff pengajar"]}
    for key, url in sections_only.items():
        out[key] = scrape_page(url)

    # Programs
    out["programs"] = {}
    for label, url in FTI_PROGRAMS.items():
        out["programs"][label] = scrape_page(url, label=label, extract_tabs_flag=True)

    # Staf
    out["staf"] = {}
    for key, url in FTI_STAF.items():
        out["staf"][key] = scrape_page(url, label=key, extract_tabs_flag=True)

    # Unduhan
    out["unduhan"] = {}
    for key, url in FTI_UNDUHAN.items():
        out["unduhan"][key] = scrape_page(url, label=key, extract_tabs_flag=True)

    # Berita
    out["berita"] = {}
    for key, url in FTI_BERITA.items():
        out["berita"][key] = scrape_page(url, label=key, extract_tabs_flag=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[✓] Saved: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
