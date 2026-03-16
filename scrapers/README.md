# FTI Scraper (Output mirip fti_scraped.json)

## Install
```bash
pip install -r requirements.txt
```

## Run
```bash
python main.py
```

Output:
- data/fti_scraped.json

Catatan:
- Script ini fokus menghasilkan struktur JSON seperti contoh: profil/visi_misi/fasilitas/kemahasiswaan + programs dengan tabs.
- Hemat memori: proses per halaman, simpan ke dict final saja (jumlah halaman kecil).
