from __future__ import annotations

import time
import re
import urllib.parse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import requests
from bs4 import BeautifulSoup

from config import USER_AGENT, TIMEOUT_SEC, DELAY_SEC, RETRIES

@dataclass
class FetchResult:
    url: str
    html: str

def canonicalize_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return ""
    parts = urllib.parse.urlsplit(url)
    scheme = (parts.scheme or "https").lower()
    netloc = parts.netloc.lower()
    path = parts.path or "/"
    return urllib.parse.urlunsplit((scheme, netloc, path, parts.query, ""))

def fetch_html(url: str) -> Optional[FetchResult]:
    headers = {"User-Agent": USER_AGENT}
    for _ in range(max(1, RETRIES)):
        try:
            r = requests.get(url, headers=headers, timeout=TIMEOUT_SEC, allow_redirects=True)
            if r.status_code >= 400:
                time.sleep(DELAY_SEC)
                continue
            time.sleep(DELAY_SEC)
            return FetchResult(url=r.url, html=r.text or "")
        except Exception:
            time.sleep(DELAY_SEC)
    return None

def clean_text(text: str) -> str:
    """
    Clean text dengan menghapus noise seperti navigasi, footer, header.
    """
    t = text or ""
    t = t.replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    
    # Hapus baris yang hanya berisi navigasi menu umum
    lines = t.split("\n")
    filtered_lines = []
    
    # Pattern untuk mendeteksi navigasi/footer/header
    nav_patterns = [
        r"^Home\s+Tentang\s+FTI",
        r"^Menu\s+BERANDA",
        r"^University\s+Resources",
        r"^©\s+\d{4}",
        r"^Fakultas\s+Teknologi\s+Informasi\s+©",
        r"^Login\s+Previous\s+Next",
        r"^\+62\s+\d+\s+\+62\s+\d+",  # Nomor telepon berulang
        r"^fti@uksw\.edu\s+Sen-Jum",  # Email + jam kerja
        r"^Sen-Jum\s+\d{2}:\d{2}-\d{2}:\d{2}",  # Jam kerja
    ]
    
    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            filtered_lines.append("")
            continue
        
        # Skip jika cocok dengan pattern navigasi
        is_nav = False
        for pattern in nav_patterns:
            if re.search(pattern, line_stripped, re.IGNORECASE):
                is_nav = True
                break
        
        if not is_nav:
            filtered_lines.append(line)
    
    t = "\n".join(filtered_lines)
    
    # Hapus kontak info yang berulang (di awal, tengah, atau akhir baris)
    # Pattern: "+62 ... fti@uksw.edu Sen-Jum ..."
    # Lebih fleksibel: bisa ada di tengah teks juga
    t = re.sub(
        r"\+62\s+\d+\s+\+62\s+\d+\s+fti@uksw\.edu\s+Sen-Jum\s+\d{2}:\d{2}-\d{2}:\d{2}",
        "",
        t,
        flags=re.IGNORECASE
    )
    
    # Hapus kontak info yang terpisah (hanya nomor telepon + email + jam kerja)
    t = re.sub(
        r"\+62\s+\d+\s+\+62\s+\d+\s+fti@uksw\.edu",
        "",
        t,
        flags=re.IGNORECASE
    )
    
    # Hapus "Previous Next" yang berdiri sendiri
    t = re.sub(r"\bPrevious\s+Next\b", "", t, flags=re.IGNORECASE)
    
    # Normalisasi whitespace lagi setelah filtering
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    
    return t

def parse_page(url: str, html: str) -> Tuple[str, str, List[str], BeautifulSoup]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = (soup.title.get_text(" ", strip=True) if soup.title else "") or ""
    text = clean_text(soup.get_text("\n", strip=True))
    links: List[str] = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith("#") or href.startswith("mailto:") or href.startswith("javascript:"):
            continue
        abs_url = canonicalize_url(urllib.parse.urljoin(url, href))
        if abs_url and abs_url not in links:
            links.append(abs_url)
    return title, text, links, soup

def _slugify(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "tab"

def extract_tabs(soup: BeautifulSoup) -> Dict[str, Dict[str, str]]:
    """
    Output tabs persis seperti contoh:
    {
      "visi-misi": {"title": "...", "text": "..."},
      ...
    }
    """
    tabs: Dict[str, Dict[str, str]] = {}

    tab_links = soup.select('a[role="tab"], a[data-bs-toggle="tab"], a[data-toggle="tab"]')
    if not tab_links:
        return {}

    targets = []
    for a in tab_links:
        label = a.get_text(" ", strip=True)
        target = (a.get("data-bs-target") or a.get("href") or "").strip()
        if target.startswith("#"):
            targets.append((target[1:], label))

    for panel_id, label in targets:
        panel = soup.find(id=panel_id)
        if not panel:
            continue
        t = clean_text(panel.get_text("\n", strip=True))
        if not t:
            continue
        key = _slugify(label)
        tabs[key] = {"title": label, "text": t}

    return tabs
