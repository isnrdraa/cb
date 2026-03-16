import json
import logging
import os
import sys
import threading

from rag import embeddings as emb
from rag import runtime

logger = logging.getLogger("fti_web.maintenance")


def register_maintenance_routes(app, request, jsonify, require_admin_api, rag, eval_log_json, sync_labeled_from_logs):
    @app.route('/api/server/restart', methods=['POST'])
    @require_admin_api
    def restart_server():
        try:
            def delayed_restart():
                import time as t
                t.sleep(0.5)
                try:
                    os.execv(sys.executable, [sys.executable, *sys.argv])
                except Exception as ex:
                    logger.warning("restart_exec_failed error=%s", ex)
                    os._exit(0)

            threading.Thread(target=delayed_restart, daemon=True).start()
            return jsonify({'status': 'ok', 'message': 'Server sedang restart...'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/cache/rebuild', methods=['POST'])
    @require_admin_api
    def rebuild_cache():
        try:
            cache_file = emb.EMBEDDINGS_CACHE_FILE
            if cache_file and cache_file.exists():
                cache_file.unlink()
            rag.build_index(force_rebuild=True)
            corpus, _ = runtime.get_snapshot()
            corpus_size = len(corpus)
            logger.info("cache_rebuilt total_docs=%s", corpus_size)
            return jsonify({'status': 'ok', 'message': f'Cache dihapus dan index dibangun ulang ({corpus_size} dokumen)', 'total_docs': corpus_size})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/eval/update_ground_truth', methods=['POST'])
    @require_admin_api
    def update_ground_truth():
        try:
            data = request.get_json(silent=True) or {}
            query = data.get('query', '').strip()
            timestamp = data.get('timestamp', '').strip()
            ground_truth = data.get('ground_truth', [])
            if not ground_truth:
                return jsonify({'error': 'ground_truth is required'}), 400
            if not query and not timestamp:
                return jsonify({'error': 'Either query or timestamp is required'}), 400
            if not eval_log_json.exists():
                return jsonify({'error': 'Log file not found'}), 404
            with eval_log_json.open("r", encoding="utf-8") as f:
                logs = json.load(f)
            if not isinstance(logs, list):
                return jsonify({'error': 'Invalid log format'}), 500
            updated = False
            for log_entry in logs:
                match = (timestamp and log_entry.get("timestamp") == timestamp) or (query and log_entry.get("query", "").strip() == query)
                if match:
                    log_entry["ground_truth"] = ground_truth
                    updated = True
                    break
            if not updated:
                return jsonify({'error': 'Log entry not found'}), 404
            with eval_log_json.open("w", encoding="utf-8") as f:
                json.dump(logs, f, ensure_ascii=False, indent=2)
                f.flush()
            try:
                sync_labeled_from_logs(logs)
            except Exception as e:
                logger.warning("eval_ground_truth_sync_failed error=%s", e)
            return jsonify({'status': 'ok', 'message': 'Ground truth updated successfully', 'updated_entry': {'query': query or timestamp, 'ground_truth': ground_truth}})
        except Exception as e:
            return jsonify({'error': str(e)}), 500
