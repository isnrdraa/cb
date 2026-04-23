#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import random
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "question_bank.json"
DEFAULT_LOG_DIR = ROOT / "logs"


@dataclass
class BotConfig:
    base_url: str
    input_file: Path
    log_dir: Path
    min_per_browser: int
    max_per_browser: int
    delay_seconds: float
    timeout_seconds: float
    retries: int
    retry_backoff_seconds: float
    shuffle: bool
    seed: int | None
    limit: int | None
    category: str | None
    concurrency: int
    progress_every: int


def parse_args() -> BotConfig:
    parser = argparse.ArgumentParser(
        description="Standalone batch asker for FTI chatbot.",
    )
    parser.add_argument("--base-url", required=True, help="Base URL chatbot, mis. https://chatbot.ardivanf.site")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Path ke question bank JSON")
    parser.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR), help="Folder output log")
    parser.add_argument("--min-per-browser", type=int, default=5, help="Minimum pertanyaan per browser_id")
    parser.add_argument("--max-per-browser", type=int, default=5, help="Maximum pertanyaan per browser_id")
    parser.add_argument("--delay", type=float, default=1.5, help="Delay antar request dalam detik")
    parser.add_argument("--timeout", type=float, default=90.0, help="HTTP timeout dalam detik")
    parser.add_argument("--retries", type=int, default=2, help="Jumlah retry tambahan per pertanyaan")
    parser.add_argument("--retry-backoff", type=float, default=4.0, help="Base backoff retry dalam detik")
    parser.add_argument("--no-shuffle", action="store_true", help="Jangan shuffle pertanyaan")
    parser.add_argument("--seed", type=int, default=None, help="Seed random supaya urutan reproducible")
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah pertanyaan yang dijalankan")
    parser.add_argument("--category", default=None, help="Filter category tunggal")
    parser.add_argument("--concurrency", type=int, default=4, help="Jumlah browser_id yang berjalan bersamaan")
    parser.add_argument("--progress-every", type=int, default=10, help="Cetak progress summary setiap N pertanyaan selesai")
    args = parser.parse_args()

    if args.min_per_browser <= 0 or args.max_per_browser <= 0:
        parser.error("--min-per-browser dan --max-per-browser harus > 0")
    if args.min_per_browser > args.max_per_browser:
        parser.error("--min-per-browser tidak boleh lebih besar dari --max-per-browser")
    if args.concurrency <= 0:
        parser.error("--concurrency harus > 0")
    if args.progress_every <= 0:
        parser.error("--progress-every harus > 0")

    return BotConfig(
        base_url=args.base_url.rstrip("/"),
        input_file=Path(args.input),
        log_dir=Path(args.log_dir),
        min_per_browser=args.min_per_browser,
        max_per_browser=args.max_per_browser,
        delay_seconds=args.delay,
        timeout_seconds=args.timeout,
        retries=args.retries,
        retry_backoff_seconds=args.retry_backoff,
        shuffle=not args.no_shuffle,
        seed=args.seed,
        limit=args.limit,
        category=args.category,
        concurrency=args.concurrency,
        progress_every=args.progress_every,
    )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_questions(path: Path, category: str | None, limit: int | None, shuffle: bool, rng: random.Random) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("question bank harus berupa JSON array")

    questions: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        if not question:
            continue
        if category and str(item.get("category", "")).strip() != category:
            continue
        questions.append(item)

    if shuffle:
        rng.shuffle(questions)
    if limit is not None:
        questions = questions[:limit]
    return questions


def build_group_sizes(total: int, min_size: int, max_size: int, rng: random.Random) -> list[int]:
    if total == 0:
        return []

    @lru_cache(maxsize=None)
    def can_partition(remaining: int) -> bool:
        if remaining == 0:
            return True
        for size in range(min_size, max_size + 1):
            if remaining - size >= 0 and can_partition(remaining - size):
                return True
        return False

    if not can_partition(total):
        raise ValueError(f"Total pertanyaan {total} tidak bisa dibagi ke grup {min_size}-{max_size}")

    sizes: list[int] = []
    remaining = total
    while remaining > 0:
        choices = [size for size in range(min_size, max_size + 1) if remaining - size >= 0 and can_partition(remaining - size)]
        size = rng.choice(choices)
        sizes.append(size)
        remaining -= size
    return sizes


def chunk_questions(questions: list[dict[str, Any]], min_size: int, max_size: int, rng: random.Random) -> list[list[dict[str, Any]]]:
    sizes = build_group_sizes(len(questions), min_size, max_size, rng)
    groups: list[list[dict[str, Any]]] = []
    cursor = 0
    for size in sizes:
        groups.append(questions[cursor:cursor + size])
        cursor += size
    return groups


def generate_browser_id() -> str:
    return f"b_{uuid.uuid4()}"


def build_payload(question: str, browser_id: str) -> dict[str, str]:
    return {
        "message": question,
        "chat_id": "",
        "browser_id": browser_id,
    }


def post_question(session: requests.Session, cfg: BotConfig, question: str, browser_id: str) -> tuple[dict[str, Any] | None, int | None, str | None]:
    url = f"{cfg.base_url}/api/chat"
    response = session.post(url, json=build_payload(question, browser_id), timeout=cfg.timeout_seconds)
    status_code = response.status_code

    try:
        payload = response.json()
    except ValueError:
        payload = None

    if response.ok:
        return payload if isinstance(payload, dict) else {}, status_code, None

    error_message = None
    if isinstance(payload, dict):
        error_message = str(payload.get("error", "")).strip() or None
    if not error_message:
        error_message = response.text.strip()[:500] or f"HTTP {status_code}"
    return payload if isinstance(payload, dict) else None, status_code, error_message


def get_session_messages(session: requests.Session, cfg: BotConfig, chat_id: str, browser_id: str) -> tuple[list[dict[str, Any]] | None, int | None, str | None]:
    url = f"{cfg.base_url}/api/sessions/{chat_id}/messages"
    response = session.get(
        url,
        params={"browser_id": browser_id},
        timeout=cfg.timeout_seconds,
    )
    status_code = response.status_code
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if response.ok and isinstance(payload, dict):
        messages = payload.get("messages")
        if isinstance(messages, list):
            return messages, status_code, None
        return [], status_code, None

    error_message = None
    if isinstance(payload, dict):
        error_message = str(payload.get("error", "")).strip() or None
    if not error_message:
        error_message = response.text.strip()[:500] or f"HTTP {status_code}"
    return None, status_code, error_message


def vote_message(session: requests.Session, cfg: BotConfig, message_id: int, browser_id: str, vote: int = 1) -> tuple[dict[str, Any] | None, int | None, str | None]:
    url = f"{cfg.base_url}/api/messages/{message_id}/vote"
    response = session.post(
        url,
        json={"vote": vote, "browser_id": browser_id},
        timeout=cfg.timeout_seconds,
    )
    status_code = response.status_code
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if response.ok:
        return payload if isinstance(payload, dict) else {}, status_code, None

    error_message = None
    if isinstance(payload, dict):
        error_message = str(payload.get("error", "")).strip() or None
    if not error_message:
        error_message = response.text.strip()[:500] or f"HTTP {status_code}"
    return payload if isinstance(payload, dict) else None, status_code, error_message


def find_latest_assistant_message(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    for item in reversed(messages):
        if isinstance(item, dict) and item.get("role") == "assistant":
            return item
    return None


def should_upvote(answer: str) -> bool:
    text = (answer or "").lstrip()
    return not text.startswith("maaf") and not text.startswith("Maaf")


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def preview_text(text: str, limit: int = 72) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def print_progress_summary(
    *,
    print_lock: threading.Lock,
    completed_questions: int,
    total_questions: int,
    success_count: int,
    error_count: int,
    upvote_success_count: int,
    upvote_skipped_count: int,
    upvote_error_count: int,
    completed_browsers: int,
    total_browsers: int,
    active_browsers: int,
    queued_browsers: int,
    start_time: float,
) -> None:
    elapsed = max(time.time() - start_time, 0.001)
    rate = completed_questions / elapsed
    with print_lock:
        print(
            "[progress] "
            f"questions={completed_questions}/{total_questions} "
            f"success={success_count} error={error_count} "
            f"upvote_ok={upvote_success_count} upvote_skip={upvote_skipped_count} upvote_err={upvote_error_count} "
            f"browsers_done={completed_browsers}/{total_browsers} active={active_browsers} queued={queued_browsers} "
            f"rate={rate:.2f} q/s elapsed={elapsed:.1f}s"
        )


def process_browser_group(
    cfg: BotConfig,
    run_id: str,
    jsonl_path: Path,
    browser_seq: int,
    total_groups: int,
    total_questions: int,
    group: list[dict[str, Any]],
    write_lock: threading.Lock,
    print_lock: threading.Lock,
) -> dict[str, Any]:
    browser_id = generate_browser_id()
    stats = {
        "success": 0,
        "error": 0,
        "http_error_events": 0,
        "request_error_events": 0,
        "upvote_success": 0,
        "upvote_skipped": 0,
        "upvote_error": 0,
    }
    error_types: dict[str, int] = {}
    session = requests.Session()

    with print_lock:
        print(f"[browser {browser_seq:03d}/{total_groups:03d}] browser_id={browser_id} questions={len(group)}")

    for local_index, item in enumerate(group, start=1):
        global_index = int(item["_global_index"])
        question_id = str(item.get("id", f"q{global_index:03d}"))
        category = str(item.get("category", "")).strip()
        question = str(item.get("question", "")).strip()
        attempt = 0

        while attempt <= cfg.retries:
            attempt += 1
            started_at = utc_now_iso()
            req_started = time.time()

            try:
                payload, http_status, error_message = post_question(session, cfg, question, browser_id)
                elapsed_ms = int((time.time() - req_started) * 1000)

                if error_message is None:
                    final_record: dict[str, Any] = {
                        "timestamp": started_at,
                        "run_id": run_id,
                        "status": "success",
                        "question_index": global_index,
                        "question_id": question_id,
                        "question_preview": preview_text(question),
                        "category": category,
                        "browser_seq": browser_seq,
                        "browser_id": browser_id,
                        "question_seq_in_browser": local_index,
                        "attempt": attempt,
                        "http_status": http_status,
                        "chat_id": (payload or {}).get("chat_id"),
                        "time_ms": (payload or {}).get("time_ms"),
                        "docs_count": (payload or {}).get("docs_count"),
                        "elapsed_http_ms": elapsed_ms,
                        "upvote": {
                            "eligible": None,
                            "attempted": False,
                            "status": "not_checked",
                            "message_id": None,
                            "http_status": None,
                            "error_message": None,
                        },
                    }

                    chat_id = final_record["chat_id"]
                    if chat_id:
                        messages, msg_http_status, msg_error = get_session_messages(session, cfg, str(chat_id), browser_id)
                        if msg_error is None and messages is not None:
                            assistant_message = find_latest_assistant_message(messages)
                            if assistant_message is not None:
                                answer_text = str(assistant_message.get("content", ""))
                                message_id = assistant_message.get("id")
                                eligible = should_upvote(answer_text)
                                final_record["upvote"]["eligible"] = eligible
                                final_record["upvote"]["message_id"] = message_id
                                if eligible and isinstance(message_id, int):
                                    _vote_payload, vote_http_status, vote_error = vote_message(
                                        session,
                                        cfg,
                                        message_id,
                                        browser_id,
                                        vote=1,
                                    )
                                    final_record["upvote"]["attempted"] = True
                                    final_record["upvote"]["http_status"] = vote_http_status
                                    if vote_error is None:
                                        final_record["upvote"]["status"] = "success"
                                        stats["upvote_success"] += 1
                                    else:
                                        final_record["upvote"]["status"] = "error"
                                        final_record["upvote"]["error_message"] = vote_error
                                        stats["upvote_error"] += 1
                                else:
                                    final_record["upvote"]["status"] = "skipped"
                                    stats["upvote_skipped"] += 1
                            else:
                                final_record["upvote"]["status"] = "assistant_message_not_found"
                                final_record["upvote"]["http_status"] = msg_http_status
                                stats["upvote_error"] += 1
                        else:
                            final_record["upvote"]["status"] = "session_messages_error"
                            final_record["upvote"]["http_status"] = msg_http_status
                            final_record["upvote"]["error_message"] = msg_error
                            stats["upvote_error"] += 1
                    else:
                        final_record["upvote"]["status"] = "chat_id_missing"
                        stats["upvote_error"] += 1

                    stats["success"] += 1
                    with print_lock:
                        print(
                            f"  [{global_index:03d}/{total_questions:03d}] ok "
                            f"browser={browser_seq:03d} q={question_id} part={local_index}/{len(group)} "
                            f"chat_id={final_record['chat_id']} time_ms={final_record['time_ms']} docs={final_record['docs_count']} "
                            f"upvote={final_record['upvote']['status']}"
                        )
                    with write_lock:
                        append_jsonl(jsonl_path, final_record)
                    break

                error_type = "http_error"
                stats["http_error_events"] += 1
                error_types[error_type] = error_types.get(error_type, 0) + 1
                final_record = {
                    "timestamp": started_at,
                    "run_id": run_id,
                    "status": "error",
                    "question_index": global_index,
                    "question_id": question_id,
                    "question_preview": preview_text(question),
                    "category": category,
                    "browser_seq": browser_seq,
                    "browser_id": browser_id,
                    "question_seq_in_browser": local_index,
                    "attempt": attempt,
                    "http_status": http_status,
                    "chat_id": (payload or {}).get("chat_id") if isinstance(payload, dict) else None,
                    "time_ms": (payload or {}).get("time_ms") if isinstance(payload, dict) else None,
                    "docs_count": (payload or {}).get("docs_count") if isinstance(payload, dict) else None,
                    "elapsed_http_ms": elapsed_ms,
                    "error_type": error_type,
                    "error_message": error_message,
                }

                should_retry_http = attempt <= cfg.retries and http_status in {429, 500, 502, 503, 504}
                with print_lock:
                    print(
                        f"  [{global_index:03d}/{total_questions:03d}] err "
                        f"browser={browser_seq:03d} q={question_id} part={local_index}/{len(group)} "
                        f"http={http_status} attempt={attempt}/{cfg.retries + 1} msg={preview_text(error_message, 96)}"
                    )
                with write_lock:
                    append_jsonl(jsonl_path, final_record)
                if should_retry_http:
                    time.sleep(cfg.retry_backoff_seconds * attempt)
                    continue
                stats["error"] += 1
                break

            except requests.RequestException as exc:
                elapsed_ms = int((time.time() - req_started) * 1000)
                error_type = exc.__class__.__name__
                stats["request_error_events"] += 1
                error_types[error_type] = error_types.get(error_type, 0) + 1
                final_record = {
                    "timestamp": started_at,
                    "run_id": run_id,
                    "status": "error",
                    "question_index": global_index,
                    "question_id": question_id,
                    "question_preview": preview_text(question),
                    "category": category,
                    "browser_seq": browser_seq,
                    "browser_id": browser_id,
                    "question_seq_in_browser": local_index,
                    "attempt": attempt,
                    "http_status": None,
                    "chat_id": None,
                    "time_ms": None,
                    "docs_count": None,
                    "elapsed_http_ms": elapsed_ms,
                    "error_type": error_type,
                    "error_message": str(exc),
                }
                with print_lock:
                    print(
                        f"  [{global_index:03d}/{total_questions:03d}] err "
                        f"browser={browser_seq:03d} q={question_id} part={local_index}/{len(group)} "
                        f"net={error_type} attempt={attempt}/{cfg.retries + 1} msg={preview_text(str(exc), 96)}"
                    )
                with write_lock:
                    append_jsonl(jsonl_path, final_record)
                if attempt <= cfg.retries:
                    time.sleep(cfg.retry_backoff_seconds * attempt)
                    continue
                stats["error"] += 1
                break

        if cfg.delay_seconds > 0 and local_index < len(group):
            time.sleep(cfg.delay_seconds)

    return {
        "browser_id": browser_id,
        "stats": stats,
        "error_types": error_types,
    }


def main() -> int:
    cfg = parse_args()
    rng = random.Random(cfg.seed)

    if not cfg.input_file.exists():
        print(f"Input file tidak ditemukan: {cfg.input_file}", file=sys.stderr)
        return 1

    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jsonl_path = cfg.log_dir / f"run_{run_id}.jsonl"
    summary_path = cfg.log_dir / f"run_{run_id}.summary.json"

    questions = load_questions(cfg.input_file, cfg.category, cfg.limit, cfg.shuffle, rng)
    if not questions:
        print("Tidak ada pertanyaan yang cocok untuk dijalankan.", file=sys.stderr)
        return 1

    groups = chunk_questions(questions, cfg.min_per_browser, cfg.max_per_browser, rng)
    total_questions = len(questions)

    run_meta = {
        "run_id": run_id,
        "started_at": utc_now_iso(),
        "base_url": cfg.base_url,
        "input_file": str(cfg.input_file),
        "question_count": total_questions,
        "browser_group_count": len(groups),
        "min_per_browser": cfg.min_per_browser,
        "max_per_browser": cfg.max_per_browser,
        "delay_seconds": cfg.delay_seconds,
        "timeout_seconds": cfg.timeout_seconds,
        "retries": cfg.retries,
        "concurrency": cfg.concurrency,
        "shuffle": cfg.shuffle,
        "seed": cfg.seed,
        "category": cfg.category,
        "progress_every": cfg.progress_every,
    }
    write_json(summary_path, {"meta": run_meta, "status": "running"})

    print(f"Run ID         : {run_id}")
    print(f"Base URL       : {cfg.base_url}")
    print(f"Question count : {total_questions}")
    print(f"Browser groups : {len(groups)}")
    print(f"Concurrency    : {min(cfg.concurrency, len(groups))}")
    print(f"Log JSONL      : {jsonl_path}")
    print(f"Summary JSON   : {summary_path}")
    print("-" * 72)

    success_count = 0
    error_count = 0
    http_error_count = 0
    request_error_count = 0
    upvote_success_count = 0
    upvote_skipped_count = 0
    upvote_error_count = 0
    used_browser_ids: list[str] = []
    error_types: dict[str, int] = {}
    write_lock = threading.Lock()
    print_lock = threading.Lock()
    progress_lock = threading.Lock()

    start_time = time.time()
    indexed_groups: list[tuple[int, list[dict[str, Any]]]] = []
    global_index = 0
    for browser_seq, group in enumerate(groups, start=1):
        indexed_group: list[dict[str, Any]] = []
        for item in group:
            global_index += 1
            enriched = dict(item)
            enriched["_global_index"] = global_index
            indexed_group.append(enriched)
        indexed_groups.append((browser_seq, indexed_group))

    max_workers = min(cfg.concurrency, len(indexed_groups))
    completed_questions = 0
    completed_browsers = 0
    active_browsers = max_workers

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                process_browser_group,
                cfg,
                run_id,
                jsonl_path,
                browser_seq,
                len(indexed_groups),
                total_questions,
                group,
                write_lock,
                print_lock,
            )
            for browser_seq, group in indexed_groups
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            used_browser_ids.append(result["browser_id"])
            stats = result["stats"]
            success_count += stats["success"]
            error_count += stats["error"]
            http_error_count += stats["http_error_events"]
            request_error_count += stats["request_error_events"]
            upvote_success_count += stats["upvote_success"]
            upvote_skipped_count += stats["upvote_skipped"]
            upvote_error_count += stats["upvote_error"]
            for key, value in result["error_types"].items():
                error_types[key] = error_types.get(key, 0) + value
            with progress_lock:
                completed_questions += stats["success"] + stats["error"]
                completed_browsers += 1
                remaining_groups = len(indexed_groups) - completed_browsers
                active_browsers = min(max_workers, remaining_groups)
                queued_browsers = max(len(indexed_groups) - completed_browsers - active_browsers, 0)
                should_print = (
                    completed_questions == total_questions
                    or completed_questions % cfg.progress_every == 0
                    or completed_browsers == len(indexed_groups)
                )
            if should_print:
                print_progress_summary(
                    print_lock=print_lock,
                    completed_questions=completed_questions,
                    total_questions=total_questions,
                    success_count=success_count,
                    error_count=error_count,
                    upvote_success_count=upvote_success_count,
                    upvote_skipped_count=upvote_skipped_count,
                    upvote_error_count=upvote_error_count,
                    completed_browsers=completed_browsers,
                    total_browsers=len(indexed_groups),
                    active_browsers=active_browsers,
                    queued_browsers=queued_browsers,
                    start_time=start_time,
                )

    duration_seconds = round(time.time() - start_time, 3)
    summary = {
        "meta": run_meta,
        "status": "completed",
        "finished_at": utc_now_iso(),
        "duration_seconds": duration_seconds,
        "totals": {
            "questions": total_questions,
            "success": success_count,
            "error": error_count,
            "http_error_events": http_error_count,
            "request_error_events": request_error_count,
            "browser_groups": len(groups),
            "upvote_success": upvote_success_count,
            "upvote_skipped": upvote_skipped_count,
            "upvote_error": upvote_error_count,
        },
        "browser_ids": used_browser_ids,
        "error_types": error_types,
        "log_jsonl": str(jsonl_path),
    }
    write_json(summary_path, summary)

    print("-" * 72)
    print(
        f"Selesai. success={success_count} error={error_count} "
        f"browser_groups={len(groups)} upvote_success={upvote_success_count} "
        f"upvote_skipped={upvote_skipped_count} upvote_error={upvote_error_count} duration={duration_seconds}s"
    )
    print(f"Summary : {summary_path}")
    print(f"Log     : {jsonl_path}")
    return 0 if error_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
