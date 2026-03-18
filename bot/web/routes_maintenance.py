import json
import logging
import os
import sys
import threading
from pathlib import Path

from rag import embeddings as emb
from rag import runtime

logger = logging.getLogger("fti_web.maintenance")


def _reset_eval_logs(eval_log_json: Path) -> list[str]:
    removed_files: list[str] = []
    logs_dir = eval_log_json.parent
    array_files = [
        eval_log_json,
        logs_dir / "eval_labeled.json",
        logs_dir / "eval_logs_labeled.json",
    ]
    artifact_files = [
        logs_dir / "ragas_metrics.json",
        logs_dir / "ragas_eval_rows.json",
        logs_dir / "ragas_doc_metrics.json",
        logs_dir / "ragas_doc_metrics.csv",
        logs_dir / "usage_stats.json",
        logs_dir / "ragas_metrics_bar.png",
        logs_dir / "ragas_doc_chart.png",
        logs_dir / "ragas_doc_heatmap.png",
        logs_dir / "ragas_eval_pie.png",
    ]

    for file_path in array_files:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("[]\n", encoding="utf-8")
        removed_files.append(file_path.name)

    for file_path in artifact_files:
        if file_path.exists():
            file_path.unlink()
            removed_files.append(file_path.name)

    return removed_files


def _reset_chat_database(conv) -> dict:
    conn = conv.get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) AS count FROM conversation_messages")
            message_count = int((cursor.fetchone() or {}).get("count", 0))
            cursor.execute("SELECT COUNT(*) AS count FROM conversations")
            conversation_count = int((cursor.fetchone() or {}).get("count", 0))
            cursor.execute("DELETE FROM conversation_messages")
            cursor.execute("DELETE FROM conversations")
        conn.commit()
        return {
            "messages_deleted": message_count,
            "conversations_deleted": conversation_count,
        }
    finally:
        conn.close()


def _clear_runtime_caches(rag) -> dict:
    from rag import retrieval

    cleared = {
        "query_cache_cleared": False,
        "retrieval_cache_cleared": False,
    }

    if getattr(rag, "QUERY_CACHE", None) is not None:
        rag.QUERY_CACHE.clear()
        cleared["query_cache_cleared"] = True

    if getattr(retrieval, "RETRIEVAL_CACHE", None) is not None:
        retrieval.RETRIEVAL_CACHE.clear()
        cleared["retrieval_cache_cleared"] = True

    return cleared


def register_maintenance_routes(app, request, jsonify, require_admin_api, rag, conv, eval_log_json, sync_labeled_from_logs):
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

    @app.route('/api/testing/reset_all', methods=['POST'])
    @require_admin_api
    def reset_all_testing_data():
        try:
            cache_info = _clear_runtime_caches(rag)
            db_info = _reset_chat_database(conv)
            files_reset = _reset_eval_logs(eval_log_json)
            logger.info(
                "testing_data_reset messages_deleted=%s conversations_deleted=%s files_reset=%s query_cache_cleared=%s retrieval_cache_cleared=%s",
                db_info["messages_deleted"],
                db_info["conversations_deleted"],
                len(files_reset),
                cache_info["query_cache_cleared"],
                cache_info["retrieval_cache_cleared"],
            )
            return jsonify({
                'status': 'ok',
                'message': 'Cache, logs evaluasi, dan data chat DB berhasil direset.',
                'db': db_info,
                'files_reset': files_reset,
                'cache': cache_info,
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500
