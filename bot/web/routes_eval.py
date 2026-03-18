import mimetypes

from bot.web.services.eval_service import (
    build_eval_summary,
    create_eval_state,
    get_artifact_path,
    start_eval_job,
)


def register_eval_routes(app, request, jsonify, send_file, require_admin_api, state):
    @app.route("/api/eval/status", methods=["GET"])
    @require_admin_api
    def eval_status():
        with state["lock"]:
            return jsonify(dict(state["status"]))

    @app.route("/api/eval/summary", methods=["GET"])
    @require_admin_api
    def eval_summary():
        return jsonify(build_eval_summary())

    @app.route("/api/eval/run-ragas", methods=["POST"])
    @require_admin_api
    def run_ragas():
        ok, message = start_eval_job(state, "run_ragas")
        status_code = 200 if ok else 409
        return jsonify({"status": "ok" if ok else "error", "message": message}), status_code

    @app.route("/api/eval/run-all", methods=["POST"])
    @require_admin_api
    def run_all():
        ok, message = start_eval_job(state, "run_all")
        status_code = 200 if ok else 409
        return jsonify({"status": "ok" if ok else "error", "message": message}), status_code

    @app.route("/api/eval/visualize", methods=["POST"])
    @require_admin_api
    def visualize():
        data = request.get_json(silent=True) or {}
        visualize_type = (data.get("type") or "all").strip().lower()
        if visualize_type != "all":
            return jsonify({"error": "Saat ini web hanya mendukung visualize type=all"}), 400
        ok, message = start_eval_job(state, "visualize_all")
        status_code = 200 if ok else 409
        return jsonify({"status": "ok" if ok else "error", "message": message}), status_code

    @app.route("/api/eval/artifacts/<artifact_name>", methods=["GET"])
    @require_admin_api
    def serve_eval_artifact(artifact_name):
        path = get_artifact_path(artifact_name)
        if path is None:
            return jsonify({"error": "Artifact tidak ditemukan"}), 404
        mimetype, _ = mimetypes.guess_type(path.name)
        return send_file(path, mimetype=mimetype or "application/octet-stream")


def create_eval_state_for_app():
    return create_eval_state()
