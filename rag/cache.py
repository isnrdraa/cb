import hashlib
import threading
import time
from collections import OrderedDict
from typing import Dict, Optional


class QueryCache:
    """Thread-safe LRU cache dengan TTL."""

    def __init__(self, max_size: int = 100, ttl_seconds: int = 3600):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.ttl = ttl_seconds
        self._lock = threading.Lock()

    def _key(self, query: str) -> str:
        return hashlib.md5(query.lower().strip().encode()).hexdigest()

    def get(self, query: str) -> Optional[Dict]:
        key = self._key(query)
        with self._lock:
            if key in self.cache:
                result, timestamp = self.cache[key]
                if time.time() - timestamp < self.ttl:
                    self.cache.move_to_end(key)
                    return result
                del self.cache[key]
        return None

    def set(self, query: str, result: Dict):
        key = self._key(query)
        with self._lock:
            self.cache[key] = (result, time.time())
            if len(self.cache) > self.max_size:
                self.cache.popitem(last=False)

    def clear(self):
        with self._lock:
            self.cache.clear()
