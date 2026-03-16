import unittest
from unittest.mock import patch

from rag.cache import QueryCache
from rag.context import build_context, build_sources_list
from rag import core


class QueryCacheSmokeTest(unittest.TestCase):
    def test_query_cache_roundtrip(self):
        cache = QueryCache(max_size=2, ttl_seconds=60)
        cache.set("apa itu kukm", {"answer": "KUKM adalah ..."})
        result = cache.get("apa itu kukm")
        self.assertIsNotNone(result)
        self.assertEqual(result["answer"], "KUKM adalah ...")


class ContextSmokeTest(unittest.TestCase):
    def test_build_context_and_sources(self):
        docs = [
            {
                "title": "KUKM",
                "text": "KUKM adalah Ketentuan Umum Keluarga Mahasiswa.",
                "url": "https://example.com/kukm",
                "source": "web",
                "section": "kemahasiswaan",
                "metadata": {},
            }
        ]
        context = build_context(docs, max_chars=500)
        sources = build_sources_list(docs, max_sources=3)
        self.assertIn("KUKM", context)
        self.assertIn("Sumber:", sources)
        self.assertIn("https://example.com/kukm", sources)


class AnswerQuerySmokeTest(unittest.TestCase):
    @patch("rag.core.call_llm", return_value="KUKM adalah aturan kemahasiswaan UKSW.")
    @patch("rag.core.hybrid_retrieve")
    def test_answer_query_uses_retrieval_and_llm(self, mock_retrieve, mock_llm):
        mock_retrieve.return_value = [
            {
                "title": "KUKM",
                "text": "KUKM adalah Ketentuan Umum Keluarga Mahasiswa UKSW.",
                "url": "https://example.com/kukm",
                "source": "web",
                "section": "kemahasiswaan",
                "metadata": {},
            }
        ]

        result = core.answer_query("apa itu kukm", use_cache=False)

        self.assertEqual(result["answer"], "KUKM adalah aturan kemahasiswaan UKSW.")
        self.assertTrue(result["retrieved_docs"])
        self.assertGreaterEqual(result["retrieval_ms"], 0)
        self.assertGreaterEqual(result["llm_ms"], 0)
        mock_retrieve.assert_called_once()
        mock_llm.assert_called_once()


if __name__ == "__main__":
    unittest.main()
