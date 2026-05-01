"""
RAG (Retrieval-Augmented Generation) module
Sistem retrieval dan LLM integration untuk chatbot
"""

from rag.core import (
    QUERY_CACHE,
    answer_query,
    answer_query_with_history,
    build_index,
    get_corpus_size,
    get_corpus_snapshot,
    hybrid_retrieve,
    initialize,
    select_prompt_template,
)

__all__ = [
    "QUERY_CACHE",
    "answer_query",
    "answer_query_with_history",
    "build_index",
    "get_corpus_size",
    "get_corpus_snapshot",
    "hybrid_retrieve",
    "initialize",
    "select_prompt_template",
]
