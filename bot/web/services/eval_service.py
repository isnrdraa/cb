import json
import subprocess
import sys
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOGS_DIR = PROJECT_ROOT / "logs"
TOOLS_DIR = PROJECT_ROOT / "tools"

KNOWN_ARTIFACTS = {
    "eval_logs_json": LOGS_DIR / "eval_logs.json",
    "eval_labeled_json": LOGS_DIR / "eval_labeled.json",
    "eval_logs_labeled_json": LOGS_DIR / "eval_logs_labeled.json",
    "ragas_metrics_json": LOGS_DIR / "ragas_metrics.json",
    "ragas_eval_rows_json": LOGS_DIR / "ragas_eval_rows.json",
    "ragas_doc_metrics_json": LOGS_DIR / "ragas_doc_metrics.json",
    "ragas_doc_metrics_csv": LOGS_DIR / "ragas_doc_metrics.csv",
    "usage_stats_json": LOGS_DIR / "usage_stats.json",
    "ragas_metrics_bar_png": LOGS_DIR / "ragas_metrics_bar.png",
    "ragas_doc_chart_png": LOGS_DIR / "ragas_doc_chart.png",
    "ragas_doc_heatmap_png": LOGS_DIR / "ragas_doc_heatmap.png",
    "ragas_eval_pie_png": LOGS_DIR / "ragas_eval_pie.png",
}


def create_eval_state():
    return {
        "status": {
            "running": False,
            "progress": 0,
            "message": "Idle",
            "current_action": "",
            "last_result": None,
            "last_error": "",
            "exit_code": None,
            "last_started_at": "",
            "last_finished_at": "",
            "output_tail": [],
        },
        "lock": threading.Lock(),
    }


def _now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat()


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _count_json_list(path: Path) -> int:
    data = _read_json(path)
    return len(data) if isinstance(data, list) else 0


def build_eval_summary():
    metrics = _read_json(KNOWN_ARTIFACTS["ragas_metrics_json"])
    usage_stats = _read_json(KNOWN_ARTIFACTS["usage_stats_json"])

    artifacts = {}
    for key, path in KNOWN_ARTIFACTS.items():
        artifacts[key] = {
            "path": str(path),
            "exists": path.exists(),
            "size": path.stat().st_size if path.exists() else 0,
            "modified_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).astimezone().isoformat() if path.exists() else "",
            "name": path.name,
        }

    return {
        "counts": {
            "eval_logs": _count_json_list(KNOWN_ARTIFACTS["eval_logs_json"]),
            "eval_labeled": _count_json_list(KNOWN_ARTIFACTS["eval_labeled_json"]),
            "ragas_rows": _count_json_list(KNOWN_ARTIFACTS["ragas_eval_rows_json"]),
            "ragas_doc_metrics": _count_json_list(KNOWN_ARTIFACTS["ragas_doc_metrics_json"]),
        },
        "metrics": metrics if isinstance(metrics, dict) else {},
        "usage_stats": usage_stats if isinstance(usage_stats, dict) else {},
        "artifacts": artifacts,
    }


def get_artifact_path(name: str) -> Path | None:
    artifact = KNOWN_ARTIFACTS.get(name)
    if artifact and artifact.exists():
        return artifact
    return None


def _set_status(state, **updates):
    with state["lock"]:
        state["status"].update(updates)


def _append_output_line(state, line: str):
    with state["lock"]:
        tail = deque(state["status"].get("output_tail", []), maxlen=120)
        tail.append(line.rstrip())
        state["status"]["output_tail"] = list(tail)


def _estimate_progress(action: str, line: str, current_progress: int) -> int:
    line = line.strip()
    progress = current_progress
    if action == "run_ragas":
        markers = [
            ("Load logs", 10),
            ("Load corpus chunks", 20),
            ("Bangun dataset", 35),
            ("Jalankan evaluasi Ragas", 55),
            ("Hasil metrik Ragas", 80),
            ("Hasil per-sample", 90),
            ("per-document_chunk", 96),
        ]
    elif action == "run_all":
        markers = [
            ("[STEP] Hitung metrik RAG", 15),
            ("[OK] Step selesai: Hitung metrik RAG", 55),
            ("[STEP] Usage analytics", 70),
            ("[OK] Step selesai: Usage analytics", 95),
        ]
    elif action.startswith("visualize"):
        markers = [
            ("Membaca metrics", 25),
            ("Membuat visualisasi", 70),
            ("Visualisasi berhasil disimpan", 95),
        ]
    else:
        markers = []

    for marker, marker_progress in markers:
        if marker in line:
            progress = max(progress, marker_progress)
    return progress


def _run_command_sequence(state, action: str, commands: list[list[str]], cwd: Path):
    _set_status(
        state,
        running=True,
        progress=5,
        message="Memulai proses evaluasi...",
        current_action=action,
        last_result=None,
        last_error="",
        exit_code=None,
        last_started_at=_now_iso(),
        output_tail=[],
    )
    exit_code = 0
    try:
        total = len(commands)
        for idx, command in enumerate(commands, 1):
            _set_status(
                state,
                message=f"Menjalankan langkah {idx}/{total}: {' '.join(command[1:])}",
                progress=max(5, int(((idx - 1) / total) * 100)),
            )
            process = subprocess.Popen(
                command,
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                _append_output_line(state, line)
                with state["lock"]:
                    progress = _estimate_progress(action, line, state["status"]["progress"])
                _set_status(state, progress=progress, message=line.strip() or state["status"]["message"])
            process.wait()
            exit_code = process.returncode
            if exit_code != 0:
                raise RuntimeError(f"Command gagal (exit {exit_code}): {' '.join(command)}")
        _set_status(
            state,
            running=False,
            progress=100,
            message="Selesai",
            current_action=action,
            last_result="ok",
            last_error="",
            exit_code=0,
            last_finished_at=_now_iso(),
        )
    except Exception as exc:
        _append_output_line(state, str(exc))
        _set_status(
            state,
            running=False,
            last_result="error",
            last_error=str(exc),
            exit_code=exit_code if exit_code else 1,
            message=f"Error: {exc}",
            last_finished_at=_now_iso(),
        )


def start_eval_job(state, action: str):
    with state["lock"]:
        if state["status"]["running"]:
            return False, "Proses evaluasi lain masih berjalan."

    python_exec = sys.executable
    commands: list[list[str]]
    if action == "run_ragas":
        commands = [[python_exec, str(TOOLS_DIR / "eval_with_ragas.py"), "--input", str(LOGS_DIR / "eval_logs.json")]]
    elif action == "run_all":
        commands = [[python_exec, str(TOOLS_DIR / "run_eval_all.py")]]
    elif action == "visualize_all":
        commands = [
            [
                python_exec,
                str(TOOLS_DIR / "visualize_metrics.py"),
                "--input",
                str(LOGS_DIR / "ragas_metrics.json"),
                "--type",
                "bar",
                "--output",
                str(LOGS_DIR / "ragas_metrics_bar.png"),
            ],
            [
                python_exec,
                str(TOOLS_DIR / "visualize_metrics.py"),
                "--input",
                str(LOGS_DIR / "ragas_doc_metrics.json"),
                "--type",
                "ragas-doc",
                "--output",
                str(LOGS_DIR / "ragas_doc_chart.png"),
            ],
            [
                python_exec,
                str(TOOLS_DIR / "visualize_metrics.py"),
                "--input",
                str(LOGS_DIR / "ragas_doc_metrics.json"),
                "--type",
                "ragas-doc-heat",
                "--output",
                str(LOGS_DIR / "ragas_doc_heatmap.png"),
            ],
            [
                python_exec,
                str(TOOLS_DIR / "visualize_metrics.py"),
                "--input",
                str(LOGS_DIR / "ragas_metrics.json"),
                "--type",
                "ragas-eval-pie",
                "--output",
                str(LOGS_DIR / "ragas_eval_pie.png"),
            ],
        ]
    else:
        return False, "Aksi evaluasi tidak dikenali."

    thread = threading.Thread(
        target=_run_command_sequence,
        args=(state, action, commands, PROJECT_ROOT),
        daemon=True,
    )
    thread.start()
    return True, "Proses evaluasi dimulai."
