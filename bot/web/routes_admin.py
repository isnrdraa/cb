import logging

from bot.web.services.admin_service import build_settings_payload, build_stats_payload, fetch_provider_models

logger = logging.getLogger("fti_web.admin")


def register_admin_routes(app, request, jsonify, cfg, rag, conv, require_admin_api, is_admin_logged_in, apply_settings, save_persistent_settings, get_current_model, get_current_temperature, get_current_max_tokens):
    @app.route('/api/reports', methods=['GET'])
    @require_admin_api
    def get_reports():
        try:
            conversation_id = request.args.get('conversation_id', '').strip()
            conn = conv.get_connection()
            try:
                with conn.cursor() as cursor:
                    base_sql = """
                        SELECT
                            a.conversation_id,
                            COALESCE(u.content, '[No question]') AS question,
                            a.content AS answer,
                            a.vote,
                            a.id AS message_id,
                            a.created_at
                        FROM conversation_messages a
                        LEFT JOIN conversation_messages u
                          ON u.id = (
                              SELECT MAX(id) FROM conversation_messages
                              WHERE conversation_id = a.conversation_id
                                AND role = 'user'
                                AND id < a.id
                          )
                        WHERE a.role = 'assistant'
                    """
                    if conversation_id:
                        cursor.execute(base_sql + " AND a.conversation_id = %s ORDER BY a.created_at DESC", (conversation_id,))
                    else:
                        cursor.execute(base_sql + " ORDER BY a.created_at DESC")
                    rows = cursor.fetchall()
                    total_upvotes = sum(1 for r in rows if r.get('vote') == 1)
                    total_downvotes = sum(1 for r in rows if r.get('vote') == -1)
                    total_responses = len(rows)
                    if conversation_id:
                        total_conversations = 1
                    else:
                        cursor.execute("SELECT COUNT(DISTINCT id) as count FROM conversations")
                        total_conversations = cursor.fetchone()['count']
                    cursor.execute("SELECT DISTINCT id, created_at FROM conversations ORDER BY created_at DESC")
                    conversation_list = [{'id': row['id'], 'created_at': row['created_at'].isoformat()} for row in cursor.fetchall()]
                    results = [{'no': idx, 'conversation_id': row['conversation_id'], 'question': row['question'], 'answer': row['answer'], 'vote': row['vote'], 'message_id': row['message_id'], 'created_at': row['created_at'].isoformat() if row.get('created_at') else None} for idx, row in enumerate(rows, 1)]
                    return jsonify({'reports': results, 'stats': {'total_upvotes': total_upvotes, 'total_downvotes': total_downvotes, 'total_responses': total_responses, 'total_conversations': total_conversations}, 'conversations': conversation_list})
            finally:
                conn.close()
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/config', methods=['GET', 'POST'])
    def config_api():
        if request.method == 'POST':
            if not is_admin_logged_in():
                return jsonify({'error': 'Unauthorized'}), 401
            data = request.get_json(silent=True) or {}
            apply_settings(data)
            save_data = build_settings_payload(cfg, get_current_model, get_current_temperature, get_current_max_tokens)
            save_persistent_settings(save_data)
            logger.info(
                "settings_updated provider=%s model=%s ragas_provider=%s ragas_model=%s temperature=%s max_tokens=%s topk=%s/%s min_score=%s semantic_weight=%s lexical_weight=%s",
                cfg.LLM_PROVIDER,
                get_current_model(),
                cfg.RAGAS_PROVIDER,
                cfg.RAGAS_JUDGE_MODEL,
                get_current_temperature(),
                get_current_max_tokens(),
                cfg.TOPK_RETRIEVE,
                cfg.TOPK_RERANK,
                cfg.MIN_SCORE_THRESHOLD,
                cfg.SEMANTIC_WEIGHT,
                cfg.LEXICAL_WEIGHT,
            )
            return jsonify({'status': 'ok', 'settings': save_data})
        return jsonify(build_settings_payload(cfg, get_current_model, get_current_temperature, get_current_max_tokens))

    @app.route('/api/stats', methods=['GET'])
    @require_admin_api
    def get_stats():
        return jsonify(build_stats_payload(rag))

    @app.route('/api/provider-models', methods=['GET'])
    @require_admin_api
    def provider_models_api():
        provider = request.args.get('provider', '').strip().lower()
        if not provider:
            return jsonify({'error': 'provider is required'}), 400
        try:
            return jsonify(fetch_provider_models(cfg, provider))
        except Exception as exc:
            logger.warning("provider_models_failed provider=%s error=%s", provider, exc)
            return jsonify({'error': str(exc), 'provider': provider, 'models': []}), 502
