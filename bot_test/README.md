# Bot Test

Bot ini berdiri sendiri dari web app utama. Fungsinya mengirim batch pertanyaan ke chatbot yang sudah berjalan, tetapi hanya mencatat progress, metadata request, dan error.

## Perilaku utama

- Pertanyaan dibaca dari [question_bank.json](/home/ardiva/chatbot/wo-ragaas/cb/bot_test/question_bank.json)
- Request dikirim ke endpoint `POST /api/chat`
- Setiap `browser_id` sintetis default dipakai untuk 5 pertanyaan
- Setiap pertanyaan dibuat sebagai chat baru dengan `chat_id=""`
- Isi jawaban tidak disimpan ke log
- Jika jawaban assistant tidak diawali `maaf` atau `Maaf`, bot akan memberi upvote otomatis
- Secara default bot menjalankan 4 `browser_id` bersamaan
- Bot mencetak progress summary berkala selama run berjalan
- Output utama ada di folder `bot_test/logs/`

## Kebutuhan

- Python 3
- Paket `requests`

## Contoh pakai

```bash
python3 bot_test/run_bot.py --base-url https://chatbot.ardivanf.site
```

Contoh lain:

```bash
python3 bot_test/run_bot.py \
  --base-url https://chatbot.ardivanf.site \
  --limit 20 \
  --delay 2 \
  --concurrency 4 \
  --progress-every 10 \
  --seed 42
```

Filter per kategori:

```bash
python3 bot_test/run_bot.py \
  --base-url https://chatbot.ardivanf.site \
  --category admisi
```

## Output

Setiap run akan membuat dua file:

- `run_<timestamp>.jsonl`
- `run_<timestamp>.summary.json`

Field penting per event log:

- `browser_id`
- `browser_seq`
- `question_seq_in_browser`
- `question_id`
- `http_status`
- `chat_id`
- `time_ms`
- `docs_count`
- `error_type`
- `error_message`
- `upvote.status`
- `upvote.message_id`

Jika request sukses, metadata jawaban tetap dicatat tanpa menyimpan isi jawaban.
