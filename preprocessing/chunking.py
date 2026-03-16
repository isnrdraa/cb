from __future__ import annotations

import re
from typing import List, Literal, Optional


_BULLET_RE = re.compile(r'^\s*([\-*•]|\d+[\).\]])\s+')

# Content type presets untuk chunking yang aman
class ContentType:
    """Preset pengaturan chunking untuk berbagai jenis konten."""
    
    # PDF: Dokumen panjang, struktural, perlu konteks lebih besar
    PDF = {
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "max_chunks": 25,
    }
    
    # Website: Konten web biasanya lebih pendek per halaman, perlu chunk sedang
    # Dinaikkan sedikit agar lebih banyak konten ter-retrieve
    WEBSITE = {
        "chunk_size": 1000,
        "chunk_overlap": 180,
        "max_chunks": 25,
    }
    
    # Instagram/Media Sosial: Konten sangat pendek, banyak emoji/hashtag
    SOCIAL_MEDIA = {
        "chunk_size": 500,
        "chunk_overlap": 80,
        "max_chunks": 15,
    }
    
    # Default: Pengaturan umum (untuk konten yang tidak spesifik)
    DEFAULT = {
        "chunk_size": 700,
        "chunk_overlap": 120,
        "max_chunks": 18,
    }


def split_into_sentences_preserve_lists(text: str) -> List[str]:
    lines = [ln.rstrip() for ln in (text or "").splitlines()]

    blocks: List[str] = []
    buf: List[str] = []

    def flush_buf() -> None:
        nonlocal buf
        if buf:
            blocks.append(" ".join(buf).strip())
            buf = []

    for ln in lines:
        if not ln.strip():
            flush_buf()
            continue

        if _BULLET_RE.match(ln):
            flush_buf()
            blocks.append(ln.strip())
        else:
            buf.append(ln.strip())

    flush_buf()

    sentences: List[str] = []
    for b in blocks:
        if _BULLET_RE.match(b):
            sentences.append(b)
            continue

        start = 0
        for m in re.finditer(r'([.!?])\s+', b):
            end = m.end()
            piece = b[start:end].strip()
            if piece:
                sentences.append(piece)
            start = end

        tail = b[start:].strip()
        if tail:
            sentences.append(tail)

    return [s for s in sentences if s.strip()]


def _split_long_unit_by_words(unit: str, max_len: int) -> List[str]:
    """Split an overly-long sentence/unit by words so it fits max_len.

    Avoids splitting in the middle of a word.
    """
    unit = unit.strip()
    if len(unit) <= max_len:
        return [unit] if unit else []

    words = unit.split()
    out: List[str] = []
    buf: List[str] = []
    cur_len = 0

    for w in words:
        add_len = len(w) + (1 if buf else 0)
        if cur_len + add_len <= max_len:
            buf.append(w)
            cur_len += add_len
        else:
            if buf:
                out.append(" ".join(buf).strip())
            # If a single word is longer than max_len, hard-split it.
            if len(w) > max_len:
                for i in range(0, len(w), max_len):
                    out.append(w[i:i+max_len])
                buf = []
                cur_len = 0
            else:
                buf = [w]
                cur_len = len(w)

    if buf:
        out.append(" ".join(buf).strip())

    return [x for x in out if x.strip()]


def _preprocess_by_content_type(text: str, content_type: Optional[str] = None) -> str:
    """
    Preprocessing khusus berdasarkan jenis konten.
    
    Args:
        text: Teks yang akan diproses
        content_type: Jenis konten ('pdf', 'website', 'social_media', atau None)
    
    Returns:
        Teks yang sudah diproses
    """
    if not content_type:
        return text
    
    content_type_lower = content_type.lower()
    
    # Preprocessing untuk Instagram/Media Sosial
    if content_type_lower in ('social_media', 'instagram', 'twitter', 'facebook'):
        # Hapus URL yang terlalu panjang (biasanya tidak relevan untuk konteks)
        text = re.sub(r'https?://\S+', '', text)
        # Normalisasi whitespace berlebihan
        text = re.sub(r'\s+', ' ', text)
        # Hapus hashtag yang terlalu banyak (lebih dari 5 berturut-turut)
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            hashtag_count = len(re.findall(r'#\w+', line))
            if hashtag_count <= 5:
                cleaned_lines.append(line)
            else:
                # Hapus hashtag berlebihan, simpan hanya 3 pertama
                hashtags = re.findall(r'#\w+', line)
                line_clean = line
                for ht in hashtags[3:]:
                    line_clean = line_clean.replace(ht, '')
                cleaned_lines.append(line_clean)
        text = '\n'.join(cleaned_lines)
    
    # Preprocessing untuk Website
    elif content_type_lower in ('website', 'web', 'html'):
        # Hapus tag HTML yang mungkin masih tersisa
        text = re.sub(r'<[^>]+>', '', text)
        # Normalisasi whitespace
        text = re.sub(r'\s+', ' ', text)
        # Hapus URL yang terlalu panjang
        text = re.sub(r'https?://\S{100,}', '', text)
    
    # Preprocessing untuk PDF
    elif content_type_lower == 'pdf':
        # Normalisasi whitespace (PDF sering punya whitespace aneh)
        text = re.sub(r'\s+', ' ', text)
        # Hapus karakter kontrol yang tidak perlu
        text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f]', '', text)
    
    return text.strip()


def chunk_text_safe(
    text: str,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    max_chunks: int = 18,
    content_type: Optional[Literal['pdf', 'website', 'social_media', 'instagram']] = None
) -> List[str]:
    """
    Chunk text dengan pengaturan yang aman untuk berbagai jenis konten.
    
    Args:
        text: Teks yang akan di-chunk
        chunk_size: Ukuran chunk dalam karakter (default: 700)
        chunk_overlap: Overlap antar chunk dalam karakter (default: 120)
        max_chunks: Maksimal jumlah chunk (default: 18)
        content_type: Jenis konten untuk preset otomatis:
            - 'pdf': Untuk dokumen PDF (chunk_size=1000, overlap=200, max_chunks=25)
            - 'website': Untuk konten website (chunk_size=800, overlap=150, max_chunks=20)
            - 'social_media' atau 'instagram': Untuk media sosial (chunk_size=500, overlap=80, max_chunks=15)
            - None: Gunakan parameter manual (default)
    
    Returns:
        List of text chunks
    
    Examples:
        >>> # Chunk PDF dengan preset
        >>> chunks = chunk_text_safe(pdf_text, content_type='pdf')
        
        >>> # Chunk website dengan preset
        >>> chunks = chunk_text_safe(web_text, content_type='website')
        
        >>> # Chunk Instagram dengan preset
        >>> chunks = chunk_text_safe(ig_text, content_type='instagram')
        
        >>> # Chunk dengan pengaturan manual
        >>> chunks = chunk_text_safe(text, chunk_size=600, chunk_overlap=100, max_chunks=15)
    """
    if not text or not text.strip():
        return []

    # Preprocessing berdasarkan content_type
    text = _preprocess_by_content_type(text, content_type)
    
    if not text.strip():
        return []

    # Apply preset jika content_type ditentukan
    if content_type:
        content_type_lower = content_type.lower()
        if content_type_lower == 'pdf':
            preset = ContentType.PDF
        elif content_type_lower in ('website', 'web', 'html'):
            preset = ContentType.WEBSITE
        elif content_type_lower in ('social_media', 'instagram', 'twitter', 'facebook'):
            preset = ContentType.SOCIAL_MEDIA
        else:
            preset = ContentType.DEFAULT
        
        # Override dengan preset jika parameter tidak diubah dari default
        if chunk_size == 700:  # Default value
            chunk_size = preset["chunk_size"]
        if chunk_overlap == 120:  # Default value
            chunk_overlap = preset["chunk_overlap"]
        if max_chunks == 18:  # Default value
            max_chunks = preset["max_chunks"]

    units = split_into_sentences_preserve_lists(text)

    def pack(cs: int, ov_chars: int) -> List[str]:
        chunks: List[str] = []
        cur_units: List[str] = []
        cur_len = 0

        def push_chunk() -> None:
            nonlocal cur_units, cur_len
            if cur_units:
                chunks.append(" ".join(cur_units).strip())

        def build_overlap(prev_units: List[str]) -> List[str]:
            if ov_chars <= 0 or not prev_units:
                return []
            ov: List[str] = []
            total = 0
            for u in reversed(prev_units):
                # stop when we already have enough overlap chars
                if ov and total >= ov_chars:
                    break
                ov.append(u)
                total += len(u) + 1
            return list(reversed(ov))

        for u in units:
            # If a unit is longer than chunk size, split it first.
            if len(u) > cs:
                parts = _split_long_unit_by_words(u, cs)
            else:
                parts = [u]

            for part in parts:
                if not cur_units:
                    cur_units = [part]
                    cur_len = len(part)
                    continue

                add_len = len(part) + 1
                if cur_len + add_len <= cs:
                    cur_units.append(part)
                    cur_len += add_len
                else:
                    push_chunk()
                    ov_units = build_overlap(cur_units)
                    cur_units = (ov_units + [part]) if ov_units else [part]
                    cur_len = sum(len(x) for x in cur_units) + max(0, len(cur_units) - 1)

        if cur_units:
            chunks.append(" ".join(cur_units).strip())

        return chunks

    cs = chunk_size
    ov = max(0, min(chunk_overlap, cs // 2))

    # Keep the existing "auto-tune" behavior, but with safe overlap.
    for _ in range(10):
        chunks = pack(cs, ov)
        if len(chunks) <= max_chunks:
            return chunks
        cs = int(cs * 1.3)
        ov = max(0, min(ov, cs // 2))

    # fallback merge (rare): merge extra chunks into the last one
    chunks = pack(cs, ov)
    if len(chunks) <= max_chunks:
        return chunks

    merged = chunks[:max_chunks-1] + ["\n\n".join(chunks[max_chunks-1:])]
    return merged
