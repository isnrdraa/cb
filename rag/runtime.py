import threading
from typing import Dict, List, Optional, Tuple

import faiss

CORPUS: List[Dict] = []
INDEX: Optional[faiss.Index] = None
INDEX_LOCK = threading.RLock()


def get_snapshot() -> Tuple[List[Dict], Optional[faiss.Index]]:
    with INDEX_LOCK:
        return CORPUS, INDEX


def swap_index(corpus: List[Dict], index: faiss.Index) -> None:
    global CORPUS, INDEX
    with INDEX_LOCK:
        CORPUS = corpus
        INDEX = index
