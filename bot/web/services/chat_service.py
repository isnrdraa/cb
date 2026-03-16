import time
import uuid


def resolve_browser_id(session, browser_id: str) -> str:
    browser_id = (browser_id or "").strip()
    if browser_id:
        session["browser_id"] = browser_id
        return browser_id

    if "browser_id" not in session:
        session["browser_id"] = str(uuid.uuid4())
    return session["browser_id"]


def build_chat_response(result: dict, chat_id: str, model_used: str) -> dict:
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", ""),
        "time_ms": result.get("time_ms", 0),
        "docs_count": len(result.get("retrieved_docs", [])),
        "model_used": model_used,
        "chat_id": chat_id,
    }


def ensure_time_ms(result: dict, req_start: float) -> dict:
    if "time_ms" not in result:
        result["time_ms"] = int((time.time() - req_start) * 1000)
    return result
