import json
import logging
import time
import uuid

from bot.web.services.chat_service import build_chat_response, ensure_time_ms, resolve_browser_id
from bot.web.services.stream_service import register_stream_route
from tools.eval_logging import log_eval_event

logger = logging.getLogger("fti_web.chat")


def register_chat_routes(app, request, jsonify, session, rag, cfg, conv, get_current_model, is_rate_limited):
    from flask import Response

    register_stream_route(app, request, jsonify, Response, rag, cfg, conv, is_rate_limited)

    @app.route('/api/sessions', methods=['GET'])
    def list_sessions():
        try:
            browser_id = request.args.get('browser_id', '').strip()
            if not browser_id:
                return jsonify({'sessions': []})
            sessions = conv.get_user_sessions("web", browser_id)
            return jsonify({'sessions': sessions})
        except Exception as e:
            return jsonify({'sessions': [], 'error': str(e)})

    @app.route('/api/sessions/new', methods=['POST'])
    def create_session():
        try:
            data = request.get_json(silent=True) or {}
            browser_id = data.get('browser_id', '').strip() or str(uuid.uuid4())
            chat_id = conv.create_new_conversation("web", browser_id)
            return jsonify({'chat_id': chat_id})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/sessions/<chat_id>/messages', methods=['GET'])
    def get_session_messages(chat_id):
        try:
            browser_id = request.args.get('browser_id', '').strip()
            if not browser_id:
                return jsonify({'error': 'browser_id is required'}), 400
            messages = conv.get_full_history_owned(chat_id, "web", browser_id)
            if messages is None:
                return jsonify({'error': 'Unauthorized'}), 403
            return jsonify({'messages': messages, 'chat_id': chat_id})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/sessions/<chat_id>/delete', methods=['POST'])
    def delete_session(chat_id):
        try:
            data = request.get_json(silent=True) or {}
            browser_id = (data.get('browser_id') or '').strip()
            if not browser_id:
                return jsonify({'error': 'browser_id is required'}), 400
            deleted = conv.delete_conversation_owned(chat_id, "web", browser_id)
            if not deleted:
                return jsonify({'error': 'Unauthorized'}), 403
            return jsonify({'status': 'ok'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/messages/<int:message_id>/vote', methods=['POST'])
    def vote_message(message_id):
        try:
            data = request.get_json(silent=True) or {}
            vote_value = data.get('vote')
            browser_id = (data.get('browser_id') or '').strip()
            if vote_value not in [1, -1]:
                return jsonify({'error': 'Vote must be 1 (upvote) or -1 (downvote)'}), 400
            if not browser_id:
                return jsonify({'error': 'browser_id is required'}), 400
            if not conv.is_message_owned_by_user(message_id, "web", browser_id):
                return jsonify({'error': 'Unauthorized'}), 403
            conn = conv.get_connection()
            try:
                with conn.cursor() as cursor:
                    cursor.execute("UPDATE conversation_messages SET vote = %s WHERE id = %s", (vote_value, message_id))
                    if vote_value == -1:
                        cursor.execute("""
                            SELECT cm_user.content
                            FROM conversation_messages cm_assistant
                            JOIN conversation_messages cm_user
                              ON cm_user.conversation_id = cm_assistant.conversation_id
                              AND cm_user.created_at < cm_assistant.created_at
                              AND cm_user.role = 'user'
                            WHERE cm_assistant.id = %s
                              AND cm_assistant.role = 'assistant'
                            ORDER BY cm_user.created_at DESC
                            LIMIT 1
                        """, (message_id,))
                        result = cursor.fetchone()
                        if result:
                            user_query = result['content']
                            print(f"[Vote] Downvote: '{user_query[:50]}...'")
                conn.commit()
            finally:
                conn.close()
            return jsonify({'status': 'ok', 'vote': vote_value})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/chat', methods=['POST'])
    def chat():
        data = request.get_json(silent=True) or {}
        query = data.get('message', '').strip()
        chat_id = data.get('chat_id', '').strip()
        browser_id = (data.get('browser_id') or '').strip()
        ground_truth = data.get('ground_truth', [])
        intent = data.get('intent', '')

        if not query:
            return jsonify({'error': 'Empty message'}), 400

        try:
            req_start = time.time()
            browser_id_resolved = resolve_browser_id(session, browser_id)
            if not chat_id:
                chat_id = conv.create_new_conversation("web", browser_id_resolved)
            elif not conv.is_conversation_owned_by_user(chat_id, "web", browser_id_resolved):
                return jsonify({'error': 'Unauthorized chat_id'}), 403
            history = conv.get_history(chat_id)
            history_for_llm = None if rag.is_role_query(query) else history
            result = rag.answer_query_with_history(query, conversation_history=history_for_llm, return_sources=True)
            result = ensure_time_ms(result, req_start)
            logger.info(
                "chat_fallback query=%r chat_id=%s docs=%s retrieval_ms=%s llm_ms=%s",
                query,
                chat_id,
                len(result.get('retrieved_docs', [])),
                result.get('retrieval_ms', 0),
                result.get('llm_ms', 0),
            )
            conv.add_message(chat_id, "user", query)
            conv.add_message(chat_id, "assistant", result.get('answer', ''))
            log_eval_event(query, result, extra={"ground_truth": ground_truth, "intent": intent, "status": "success"})
            return jsonify(build_chat_response(result, chat_id, get_current_model()))
        except Exception as e:
            print(f"[Web] Error: {e}")
            logger.error("chat_fallback error_category=%s message=%s", type(e).__name__, e)
            log_eval_event(query, {"answer": "", "retrieved_docs": [], "time_ms": int((time.time() - req_start) * 1000) if 'req_start' in locals() else 0, "retrieval_ms": 0, "llm_ms": 0}, extra={"ground_truth": ground_truth, "intent": intent, "status": "error"})
            return jsonify({'error': str(e)}), 500

    @app.route('/api/conversation/reset', methods=['POST'])
    def reset_conversation():
        try:
            data = request.get_json(silent=True) or {}
            chat_id = data.get('chat_id', '')
            browser_id = (data.get('browser_id') or '').strip()
            if chat_id:
                if not browser_id:
                    return jsonify({'error': 'browser_id is required'}), 400
                if not conv.is_conversation_owned_by_user(chat_id, "web", browser_id):
                    return jsonify({'error': 'Unauthorized'}), 403
                conv.clear_conversation(chat_id)
                return jsonify({'status': 'ok', 'message': 'Chat cleared'})
            return jsonify({'status': 'ok', 'message': 'No active chat'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500
