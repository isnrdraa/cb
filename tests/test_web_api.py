import unittest
from unittest.mock import patch

import bot.web.app as web_app_module
from bot.web.app import app


class WebApiTestCase(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_admin_login_success(self):
        response = self.client.post(
            "/api/admin/login",
            json={"username": web_app_module.ADMIN_USERNAME, "password": web_app_module.ADMIN_PASSWORD},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ok")

    @patch("bot.web.app.conv.create_new_conversation", return_value="web_test_001")
    def test_create_session_returns_chat_id(self, mock_create):
        response = self.client.post("/api/sessions/new", json={"browser_id": "b-test"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["chat_id"], "web_test_001")
        mock_create.assert_called_once_with("web", "b-test")

    @patch("bot.web.app.conv.is_conversation_owned_by_user", return_value=False)
    def test_chat_rejects_unauthorized_chat_id(self, mock_owned):
        response = self.client.post(
            "/api/chat",
            json={
                "message": "apa itu kukm",
                "chat_id": "web_other",
                "browser_id": "b-test",
            },
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.get_json()["error"], "Unauthorized chat_id")
        mock_owned.assert_called_once_with("web_other", "web", "b-test")

    @patch("bot.web.routes_chat.log_eval_event")
    @patch("bot.web.app.conv.add_message")
    @patch("bot.web.app.rag.answer_query_with_history")
    @patch("bot.web.app.conv.get_history", return_value=[])
    @patch("bot.web.app.conv.is_conversation_owned_by_user", return_value=True)
    def test_chat_success_with_browser_id_flow(
        self,
        mock_owned,
        mock_history,
        mock_answer,
        mock_add_message,
        mock_log_eval,
    ):
        mock_answer.return_value = {
            "answer": "KUKM adalah aturan kemahasiswaan UKSW.",
            "sources": "Sumber:\n1. KUKM",
            "retrieved_docs": [{"title": "KUKM"}],
            "time_ms": 123,
            "retrieval_ms": 10,
            "llm_ms": 20,
        }

        response = self.client.post(
            "/api/chat",
            json={
                "message": "apa itu kukm",
                "chat_id": "web_test_001",
                "browser_id": "b-test",
            },
        )

        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["chat_id"], "web_test_001")
        self.assertEqual(data["answer"], "KUKM adalah aturan kemahasiswaan UKSW.")
        self.assertEqual(data["docs_count"], 1)
        mock_owned.assert_called_once_with("web_test_001", "web", "b-test")
        mock_history.assert_called_once_with("web_test_001")
        mock_add_message.assert_any_call("web_test_001", "user", "apa itu kukm")
        mock_add_message.assert_any_call("web_test_001", "assistant", "KUKM adalah aturan kemahasiswaan UKSW.")
        mock_log_eval.assert_called_once()

    @patch("bot.web.app.conv.get_full_history_owned")
    def test_get_session_messages_requires_matching_browser_id(self, mock_history):
        mock_history.return_value = [
            {"id": 10, "role": "user", "content": "apa itu kukm"},
            {"id": 11, "role": "assistant", "content": "KUKM adalah ..."},
        ]

        response = self.client.get("/api/sessions/web_test_001/messages?browser_id=b-test")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["chat_id"], "web_test_001")
        self.assertEqual(len(data["messages"]), 2)
        mock_history.assert_called_once_with("web_test_001", "web", "b-test")

    @patch("bot.web.app.conv.get_connection")
    @patch("bot.web.app.conv.is_message_owned_by_user", return_value=True)
    def test_vote_message_success(self, mock_owned, mock_get_connection):
        class FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def execute(self, *_args, **_kwargs):
                return None

            def fetchone(self):
                return None

        class FakeConn:
            def cursor(self):
                return FakeCursor()

            def commit(self):
                return None

            def close(self):
                return None

        mock_get_connection.return_value = FakeConn()

        response = self.client.post(
            "/api/messages/11/vote",
            json={"vote": 1, "browser_id": "b-test"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["vote"], 1)
        mock_owned.assert_called_once_with(11, "web", "b-test")

    @patch("bot.web.app.conv.is_conversation_owned_by_user", return_value=False)
    def test_stream_rejects_unauthorized_chat_id(self, mock_owned):
        response = self.client.post(
            "/api/chat/stream",
            json={
                "message": "apa itu kukm",
                "chat_id": "web_other",
                "browser_id": "b-test",
            },
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.get_json()["error"], "Unauthorized chat_id")
        mock_owned.assert_called_once_with("web_other", "web", "b-test")

    @patch("bot.web.app.conv.add_message", side_effect=[201, 202])
    @patch("bot.web.app.conv.get_history", return_value=[])
    @patch("bot.web.app.conv.create_new_conversation", return_value="web_stream_001")
    @patch("bot.web.services.stream_service.log_eval_event")
    def test_stream_uses_query_cache_shortcut(self, mock_log_eval, mock_create, mock_history, mock_add_message):
        class FakeCache:
            def get(self, query):
                self.last_query = query
                return {
                    "answer": "KUKM adalah aturan kemahasiswaan.",
                    "sources": "Sumber:\n1. KUKM",
                    "retrieved_docs": [{"title": "KUKM"}],
                    "retrieval_ms": 12,
                    "llm_ms": 34,
                }

        with patch.object(web_app_module.rag, "QUERY_CACHE", FakeCache()):
            response = self.client.post(
                "/api/chat/stream",
                json={
                    "message": "apa itu kukm",
                    "browser_id": "b-stream",
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.data.decode("utf-8")
        self.assertIn('"type": "content"', payload)
        self.assertIn('KUKM adalah aturan kemahasiswaan.', payload)
        self.assertIn('"chat_id": "web_stream_001"', payload)
        mock_create.assert_called_once_with("web", "b-stream")
        mock_history.assert_called_once_with("web_stream_001")
        mock_add_message.assert_any_call("web_stream_001", "user", "apa itu kukm")
        mock_add_message.assert_any_call("web_stream_001", "assistant", "KUKM adalah aturan kemahasiswaan.")
        mock_log_eval.assert_called_once()
        logged_payload = mock_log_eval.call_args.args[1]
        self.assertEqual(logged_payload["retrieved_docs"], [{"title": "KUKM"}])


class WebIntegrationFlowTestCase(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    @patch("bot.web.app.conv.get_connection")
    @patch("bot.web.app.conv.is_message_owned_by_user", return_value=True)
    @patch("bot.web.app.conv.get_full_history_owned")
    @patch("bot.web.routes_chat.log_eval_event")
    @patch("bot.web.app.conv.add_message")
    @patch("bot.web.app.rag.answer_query_with_history")
    @patch("bot.web.app.conv.get_history", return_value=[])
    @patch("bot.web.app.conv.is_conversation_owned_by_user", return_value=True)
    @patch("bot.web.app.conv.create_new_conversation", return_value="web_flow_001")
    def test_session_chat_messages_vote_flow(
        self,
        mock_create_session,
        mock_owned_chat,
        mock_get_history,
        mock_answer,
        mock_add_message,
        mock_log_eval,
        mock_full_history,
        mock_owned_message,
        mock_get_connection,
    ):
        class FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def execute(self, *_args, **_kwargs):
                return None

            def fetchone(self):
                return None

        class FakeConn:
            def cursor(self):
                return FakeCursor()

            def commit(self):
                return None

            def close(self):
                return None

        mock_get_connection.return_value = FakeConn()
        mock_answer.return_value = {
            "answer": "KUKM adalah aturan kemahasiswaan.",
            "sources": "Sumber:\n1. KUKM",
            "retrieved_docs": [{"title": "KUKM"}],
            "time_ms": 45,
            "retrieval_ms": 10,
            "llm_ms": 20,
        }
        mock_full_history.return_value = [
            {"id": 100, "role": "user", "content": "apa itu kukm"},
            {"id": 101, "role": "assistant", "content": "KUKM adalah aturan kemahasiswaan."},
        ]

        create_response = self.client.post("/api/sessions/new", json={"browser_id": "b-flow"})
        self.assertEqual(create_response.status_code, 200)
        self.assertEqual(create_response.get_json()["chat_id"], "web_flow_001")

        chat_response = self.client.post(
            "/api/chat",
            json={
                "message": "apa itu kukm",
                "chat_id": "web_flow_001",
                "browser_id": "b-flow",
            },
        )
        self.assertEqual(chat_response.status_code, 200)
        self.assertEqual(chat_response.get_json()["chat_id"], "web_flow_001")

        messages_response = self.client.get("/api/sessions/web_flow_001/messages?browser_id=b-flow")
        self.assertEqual(messages_response.status_code, 200)
        self.assertEqual(len(messages_response.get_json()["messages"]), 2)

        vote_response = self.client.post(
            "/api/messages/101/vote",
            json={"vote": 1, "browser_id": "b-flow"},
        )
        self.assertEqual(vote_response.status_code, 200)
        self.assertEqual(vote_response.get_json()["status"], "ok")

        mock_create_session.assert_called_once_with("web", "b-flow")
        mock_owned_chat.assert_called_once_with("web_flow_001", "web", "b-flow")
        mock_get_history.assert_called_once_with("web_flow_001")
        mock_add_message.assert_any_call("web_flow_001", "user", "apa itu kukm")
        mock_add_message.assert_any_call("web_flow_001", "assistant", "KUKM adalah aturan kemahasiswaan.")
        mock_full_history.assert_called_once_with("web_flow_001", "web", "b-flow")
        mock_owned_message.assert_called_once_with(101, "web", "b-flow")


class EvalApiTestCase(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()
        self.client.post(
            "/api/admin/login",
            json={"username": web_app_module.ADMIN_USERNAME, "password": web_app_module.ADMIN_PASSWORD},
        )

    @patch("bot.web.routes_eval.build_eval_summary")
    def test_eval_summary_returns_admin_json(self, mock_summary):
        mock_summary.return_value = {
            "counts": {"eval_logs": 14, "eval_labeled": 3, "ragas_rows": 3, "ragas_doc_metrics": 8},
            "metrics": {"faithfulness": 0.88},
            "usage_stats": {},
            "artifacts": {},
        }
        response = self.client.get("/api/eval/summary")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["counts"]["eval_logs"], 14)
        self.assertEqual(data["metrics"]["faithfulness"], 0.88)
        mock_summary.assert_called_once()

    @patch("bot.web.routes_eval.start_eval_job", return_value=(True, "Proses evaluasi dimulai."))
    def test_run_ragas_starts_background_job(self, mock_start):
        response = self.client.post("/api/eval/run-ragas")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "ok")
        mock_start.assert_called_once()

    @patch("bot.web.routes_maintenance._reset_eval_logs", return_value=["eval_logs.json"])
    @patch("bot.web.routes_maintenance._reset_chat_database", return_value={"messages_deleted": 3, "conversations_deleted": 2})
    @patch("bot.web.routes_maintenance._clear_runtime_caches", return_value={"query_cache_cleared": True, "retrieval_cache_cleared": True})
    def test_reset_testing_data_returns_summary(self, mock_cache, mock_db, mock_logs):
        response = self.client.post("/api/testing/reset_all")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["db"]["messages_deleted"], 3)
        self.assertEqual(data["cache"]["query_cache_cleared"], True)
        self.assertEqual(data["files_reset"], ["eval_logs.json"])
        mock_cache.assert_called_once()
        mock_db.assert_called_once()
        mock_logs.assert_called_once()


if __name__ == "__main__":
    unittest.main()
