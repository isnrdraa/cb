import json
import logging
import re
import sys
import threading
import time
from pathlib import Path

from rag import runtime

logger = logging.getLogger("fti_web.documents")


def create_document_state():
    return {
        "documents_dir": None,
        "document_chunks_json": None,
        "allowed_extensions": {'.pdf', '.docx', '.pptx', '.xlsx'},
        "ingest_status": {'running': False, 'message': 'Idle', 'progress': 0, 'last_result': None, 'last_error': '', 'docs_count': 0},
        "ingest_lock": threading.Lock(),
    }


def register_document_routes(app, request, jsonify, require_admin_api, rag, cfg, state):
    state["documents_dir"] = cfg.DOCUMENTS_DIR
    state["document_chunks_json"] = cfg.DOCUMENT_CHUNKS_JSON

    def run_ingest_background():
        prep_dir = str(Path(__file__).resolve().parents[2] / 'preprocessing')
        if prep_dir not in sys.path:
            sys.path.insert(0, prep_dir)
        with state["ingest_lock"]:
            state["ingest_status"].update({'running': True, 'progress': 5, 'message': 'Memproses dokumen...', 'last_error': ''})
        try:
            from ingest_documents import extract_pdf, extract_docx, extract_pptx, extract_xlsx, make_id
            from preprocess import normalize_text
            from chunking import chunk_text_safe

            state["documents_dir"].mkdir(parents=True, exist_ok=True)
            files = sorted(f for f in state["documents_dir"].iterdir() if f.is_file() and f.suffix.lower() in state["allowed_extensions"])
            all_chunks = []
            total = max(len(files), 1)
            with state["ingest_lock"]:
                state["ingest_status"].update({'message': f'Mengekstrak {len(files)} file...', 'progress': 10})
            for i, path in enumerate(files):
                ext = path.suffix.lower()
                try:
                    raw = extract_pdf(path) if ext == '.pdf' else extract_docx(path) if ext == '.docx' else extract_pptx(path) if ext == '.pptx' else extract_xlsx(path) if ext == '.xlsx' else ''
                    if not raw or not raw.strip():
                        continue
                    clean = normalize_text(raw)
                    chunks = chunk_text_safe(clean, chunk_size=1400, chunk_overlap=180, max_chunks=18)
                    for idx, text in enumerate(chunks):
                        all_chunks.append({'id': make_id(f'doc_{path.name}_{idx}', text), 'source': str(path), 'title': path.stem, 'chunk_index': idx, 'text': text, 'metadata': {'type': 'document', 'ext': ext, 'file': path.name}})
                except Exception as ex:
                    logger.warning("document_ingest_failed file=%s error=%s", path.name, ex)
                pct = 10 + int((i + 1) / total * 50)
                with state["ingest_lock"]:
                    state["ingest_status"].update({'progress': pct, 'message': f'Mengekstrak ({i+1}/{len(files)})...'})
            state["document_chunks_json"].parent.mkdir(parents=True, exist_ok=True)
            with open(state["document_chunks_json"], 'w', encoding='utf-8') as f:
                json.dump(all_chunks, f, ensure_ascii=False, indent=2)
            with state["ingest_lock"]:
                state["ingest_status"].update({'progress': 65, 'message': 'Membangun ulang index FAISS...'})
            rag.build_index(force_rebuild=True)
            corpus, _ = runtime.get_snapshot()
            corpus_size = len(corpus)
            logger.info("document_ingest_complete files=%s chunks=%s docs=%s", len(files), len(all_chunks), corpus_size)
            with state["ingest_lock"]:
                state["ingest_status"].update({'running': False, 'progress': 100, 'message': f'Selesai! {len(all_chunks)} chunk dari {len(files)} file diindeks.', 'last_result': 'ok', 'docs_count': corpus_size})
        except Exception as e:
            logger.error("document_ingest_error error=%s", e)
            with state["ingest_lock"]:
                state["ingest_status"].update({'running': False, 'progress': 0, 'message': f'Error: {e}', 'last_result': 'error', 'last_error': str(e)})

    @app.route('/api/documents', methods=['GET'])
    @require_admin_api
    def list_documents():
        try:
            state["documents_dir"].mkdir(parents=True, exist_ok=True)
            files = []
            for f in sorted(state["documents_dir"].iterdir()):
                if f.is_file() and f.suffix.lower() in state["allowed_extensions"]:
                    stat = f.stat()
                    files.append({'name': f.name, 'size': stat.st_size, 'size_kb': round(stat.st_size / 1024, 1), 'ext': f.suffix.lower().lstrip('.'), 'modified': time.strftime('%Y-%m-%d %H:%M', time.localtime(stat.st_mtime))})
            return jsonify({'status': 'ok', 'files': files, 'total': len(files)})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/documents/upload', methods=['POST'])
    @require_admin_api
    def upload_document():
        try:
            if 'file' not in request.files:
                return jsonify({'error': 'Tidak ada file yang dikirim'}), 400
            file = request.files['file']
            if not file.filename:
                return jsonify({'error': 'Nama file kosong'}), 400
            ext = Path(file.filename).suffix.lower()
            if ext not in state["allowed_extensions"]:
                return jsonify({'error': f'Tipe file tidak didukung. Gunakan: {", ".join(state["allowed_extensions"])}'}), 400
            safe_name = re.sub(r'[^\w\-. ]', '_', file.filename).strip()
            dest = state["documents_dir"] / safe_name
            state["documents_dir"].mkdir(parents=True, exist_ok=True)
            file.save(str(dest))
            with state["ingest_lock"]:
                already_running = state["ingest_status"]['running']
            if not already_running:
                threading.Thread(target=run_ingest_background, daemon=True).start()
            return jsonify({'status': 'ok', 'message': f'File "{safe_name}" berhasil diunggah. Proses chunking dimulai...', 'filename': safe_name})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/documents/<path:filename>', methods=['DELETE'])
    @require_admin_api
    def delete_document(filename):
        try:
            safe_name = Path(filename).name
            target = state["documents_dir"] / safe_name
            if not target.exists():
                return jsonify({'error': 'File tidak ditemukan'}), 404
            if target.suffix.lower() not in state["allowed_extensions"]:
                return jsonify({'error': 'File ini tidak dikelola oleh sistem'}), 400
            target.unlink()
            with state["ingest_lock"]:
                already_running = state["ingest_status"]['running']
            if not already_running:
                threading.Thread(target=run_ingest_background, daemon=True).start()
            return jsonify({'status': 'ok', 'message': f'File "{safe_name}" dihapus. Proses re-ingest dimulai...'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/documents/status', methods=['GET'])
    @require_admin_api
    def ingest_status():
        with state["ingest_lock"]:
            return jsonify(dict(state["ingest_status"]))
