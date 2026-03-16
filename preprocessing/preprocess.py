from __future__ import annotations

import re
from typing import List

def normalize_text(text: str) -> str:
    """
    Preprocess untuk RAG dengan pembersihan yang lebih baik:
    - normalisasi whitespace
    - rapihin bullet
    - hapus duplikasi paragraf (exact duplicate)
    - hapus navigasi menu, footer, header yang berulang
    - hapus kontak info yang berulang
    """
    t = (text or "").replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    
    # normalize bullets to "- "
    t = re.sub(r"\n\s*[•*]\s+", "\n- ", t)
    t = re.sub(r"\n\s*-\s*", "\n- ", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()

    # Hapus navigasi menu yang berulang
    nav_patterns = [
        r"^Home\s+Tentang\s+FTI\s+UKSW.*?Login\s*$",
        r"^Menu\s+BERANDA.*?Online\s*$",
        r"^University\s+Resources.*?Jurnal\s+AITI\s*$",
        r"^Fakultas\s+Teknologi\s+Informasi\s+Gedung.*?fti@uksw\.edu\s*$",
    ]
    
    for pattern in nav_patterns:
        t = re.sub(pattern, "", t, flags=re.MULTILINE | re.DOTALL | re.IGNORECASE)
    
    # Hapus kontak info yang berulang (di mana saja dalam teks)
    t = re.sub(
        r"\+62\s+\d+\s+\+62\s+\d+\s+fti@uksw\.edu\s+Sen-Jum\s+\d{2}:\d{2}-\d{2}:\d{2}",
        "",
        t,
        flags=re.IGNORECASE
    )
    
    # Hapus kontak info terpisah
    t = re.sub(
        r"\+62\s+\d+\s+\+62\s+\d+\s+fti@uksw\.edu",
        "",
        t,
        flags=re.IGNORECASE
    )
    
    # Hapus "Previous Next" yang berdiri sendiri
    t = re.sub(r"\bPrevious\s+Next\b", "", t, flags=re.IGNORECASE)
    
    # Hapus baris yang hanya berisi navigasi
    lines = t.split("\n")
    filtered_lines = []
    skip_patterns = [
        r"^Home\s+Tentang\s+FTI",
        r"^Menu\s+BERANDA",
        r"^University\s+Resources",
        r"^©\s+\d{4}",
        r"^Fakultas\s+Teknologi\s+Informasi\s+©",
        r"^Login\s+Previous\s+Next$",
        r"^Previous\s+Next$",
        r"^Gedung\s+Fakultas\s+Teknologi\s+Informasi\s+Kampus\s+III",
    ]
    
    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            filtered_lines.append("")
            continue
        
        # Skip jika hanya navigasi
        is_nav = False
        for pattern in skip_patterns:
            if re.match(pattern, line_stripped, re.IGNORECASE):
                is_nav = True
                break
        
        if not is_nav:
            filtered_lines.append(line)
    
    t = "\n".join(filtered_lines)
    
    # Normalisasi whitespace lagi
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()

    # Dedupe paragraph exact (dengan normalisasi case untuk deteksi yang lebih baik)
    paras = [p.strip() for p in t.split("\n\n") if p.strip()]
    seen = set()
    out: List[str] = []
    for p in paras:
        # Normalisasi untuk deduplication: lowercase, hapus extra space
        key = re.sub(r"\s+", " ", p.lower().strip())
        if key in seen:
            continue
        # Skip jika paragraf terlalu pendek dan hanya navigasi
        if len(key) < 20 and any(
            nav_word in key for nav_word in ["home", "menu", "login", "previous", "next"]
        ):
            continue
        seen.add(key)
        out.append(p)
    
    result = "\n\n".join(out).strip()
    
    # Final cleanup: hapus duplikasi yang sangat mirip (similarity > 98%)
    # Kurangi agresivitas agar tidak menghapus konten yang sedikit berbeda
    # Hanya hapus jika benar-benar identik atau hampir identik
    if len(result) > 100:
        final_paras = result.split("\n\n")
        if len(final_paras) > 1:
            unique_paras = []
            for para in final_paras:
                para_norm = re.sub(r"\s+", " ", para.lower().strip())
                is_duplicate = False
                for existing in unique_paras:
                    existing_norm = re.sub(r"\s+", " ", existing.lower().strip())
                    # Hanya hapus jika 98%+ sama (lebih konservatif)
                    if len(para_norm) > 0 and len(existing_norm) > 0:
                        shorter = min(len(para_norm), len(existing_norm))
                        longer = max(len(para_norm), len(existing_norm))
                        # Hanya hapus jika sangat mirip (98%+) DAN prefix sama
                        if shorter / longer > 0.98 and para_norm[:100] == existing_norm[:100]:
                            is_duplicate = True
                            break
                if not is_duplicate:
                    unique_paras.append(para)
            result = "\n\n".join(unique_paras).strip()
    
    return result
