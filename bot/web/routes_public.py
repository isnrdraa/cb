def register_public_routes(
    app,
    render_template,
    request,
    jsonify,
    session,
    redirect,
    url_for,
    hmac,
    is_admin_logged_in,
    admin_username,
    admin_password,
    require_admin_page,
):
    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/docs")
    @require_admin_page
    def docs_page():
        return render_template("docs.html")

    @app.route("/faq")
    def faq_page():
        return render_template("faq.html")

    @app.route("/admin/login")
    def admin_login_page():
        if is_admin_logged_in():
            return redirect(url_for("settings_page"))
        return render_template("admin_login.html")

    @app.route("/api/admin/login", methods=["POST"])
    def admin_login_api():
        data = request.get_json(silent=True) or {}
        username = (data.get("username") or "").strip()
        password = (data.get("password") or "").strip()
        if not username or not password:
            return jsonify({"error": "Username dan password wajib diisi."}), 400

        if hmac.compare_digest(username, admin_username) and hmac.compare_digest(password, admin_password):
            session["is_admin"] = True
            return jsonify({"status": "ok"})
        return jsonify({"error": "Kredensial admin tidak valid."}), 401

    @app.route("/api/admin/logout", methods=["POST"])
    def admin_logout_api():
        session.pop("is_admin", None)
        return jsonify({"status": "ok"})

    @app.route("/settings")
    @require_admin_page
    def settings_page():
        return render_template("settings.html")

    @app.route("/reports")
    @require_admin_page
    def reports_page():
        return render_template("reports.html")

    @app.route("/documents")
    @require_admin_page
    def documents_page():
        return render_template("documents.html")
