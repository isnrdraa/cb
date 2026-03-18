let evalPollTimer = null;

const artifactLabels = {
    eval_logs_json: "Raw Eval Logs",
    eval_labeled_json: "Eval Labeled",
    eval_logs_labeled_json: "Eval Logs Labeled",
    ragas_metrics_json: "Ragas Metrics",
    ragas_eval_rows_json: "Ragas Eval Rows",
    ragas_doc_metrics_json: "Ragas Doc Metrics",
    ragas_doc_metrics_csv: "Ragas Doc Metrics CSV",
    usage_stats_json: "Usage Stats",
    ragas_metrics_bar_png: "Metrics Bar",
    ragas_doc_chart_png: "Doc Chart",
    ragas_doc_heatmap_png: "Doc Heatmap",
    ragas_eval_pie_png: "Eval Pie",
};

const previewArtifacts = [
    "ragas_metrics_bar_png",
    "ragas_doc_chart_png",
    "ragas_doc_heatmap_png",
    "ragas_eval_pie_png",
];

document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("btn-run-ragas").addEventListener("click", () => startEval("/api/eval/run-ragas"));
    document.getElementById("btn-run-all").addEventListener("click", () => startEval("/api/eval/run-all"));
    document.getElementById("btn-visualize").addEventListener("click", () => startEval("/api/eval/visualize", { type: "all" }));
    document.getElementById("btn-refresh-summary").addEventListener("click", loadEvalSummary);
    document.getElementById("btn-refresh-reports").addEventListener("click", () => loadReports(document.getElementById("filter-conversation").value));
    document.getElementById("filter-conversation").addEventListener("change", (e) => loadReports(e.target.value));

    loadEvalSummary();
    loadEvalStatus();
    loadReports();
});

async function startEval(url, payload = null) {
    try {
        setEvalButtonsDisabled(true);
        const res = await fetch(url, {
            method: "POST",
            headers: payload ? { "Content-Type": "application/json" } : {},
            body: payload ? JSON.stringify(payload) : null,
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || data.message || "Gagal memulai proses");
        showToast(data.message || "Proses dimulai", "success");
        await loadEvalStatus();
        startEvalPolling();
    } catch (error) {
        showToast(error.message, "error");
        setEvalButtonsDisabled(false);
    }
}

function setEvalButtonsDisabled(disabled) {
    document.getElementById("btn-run-ragas").disabled = disabled;
    document.getElementById("btn-run-all").disabled = disabled;
    document.getElementById("btn-visualize").disabled = disabled;
}

function startEvalPolling() {
    if (evalPollTimer) return;
    evalPollTimer = setInterval(async () => {
        await loadEvalStatus();
    }, 1500);
}

function stopEvalPolling() {
    if (!evalPollTimer) return;
    clearInterval(evalPollTimer);
    evalPollTimer = null;
}

async function loadEvalStatus() {
    try {
        const res = await fetch("/api/eval/status");
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Gagal memuat status evaluasi");
        renderEvalStatus(data);
        if (data.running) {
            startEvalPolling();
        } else {
            stopEvalPolling();
            setEvalButtonsDisabled(false);
            if (data.last_result === "ok") {
                loadEvalSummary();
            }
        }
    } catch (error) {
        stopEvalPolling();
        setEvalButtonsDisabled(false);
        console.error(error);
    }
}

function renderEvalStatus(status) {
    const badge = document.getElementById("eval-status-badge");
    const message = document.getElementById("eval-status-message");
    const progressFill = document.getElementById("eval-progress-fill");
    const outputLog = document.getElementById("eval-output-log");

    badge.className = "status-badge";
    if (status.running) {
        badge.classList.add("running");
        badge.textContent = `Running - ${status.current_action || "eval"}`;
    } else if (status.last_result === "ok") {
        badge.classList.add("success");
        badge.textContent = "Success";
    } else if (status.last_result === "error") {
        badge.classList.add("error");
        badge.textContent = "Error";
    } else {
        badge.textContent = "Idle";
    }

    message.textContent = status.message || "Belum ada proses aktif.";
    progressFill.style.width = `${status.progress || 0}%`;
    outputLog.textContent = (status.output_tail || []).join("\n") || "Belum ada output.";
}

async function loadEvalSummary() {
    try {
        const res = await fetch("/api/eval/summary");
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Gagal memuat summary evaluasi");
        renderEvalSummary(data);
    } catch (error) {
        console.error(error);
        showToast(error.message, "error");
    }
}

function renderEvalSummary(data) {
    const counts = data.counts || {};
    const metrics = data.metrics || {};
    const usageStats = data.usage_stats || {};
    const artifacts = data.artifacts || {};

    document.getElementById("count-eval-logs").textContent = counts.eval_logs || 0;
    document.getElementById("count-eval-labeled").textContent = counts.eval_labeled || 0;
    document.getElementById("count-ragas-rows").textContent = counts.ragas_rows || 0;
    document.getElementById("count-doc-metrics").textContent = counts.ragas_doc_metrics || 0;

    document.getElementById("metric-faithfulness").textContent = formatMetric(metrics.faithfulness);
    document.getElementById("metric-answer-relevancy").textContent = formatMetric(metrics.answer_relevancy);
    document.getElementById("metric-context-precision").textContent = formatMetric(metrics.context_precision);
    document.getElementById("metric-context-recall").textContent = formatMetric(metrics.context_recall);

    renderUsageStats(usageStats);
    renderArtifactGrid(artifacts);
    renderPreviewGrid(artifacts);
}

function renderUsageStats(stats) {
    document.getElementById("usage-total-queries").textContent = stats.total_queries ?? "-";
    document.getElementById("usage-success-rate").textContent = formatPercent(stats.success_rate);
    document.getElementById("usage-error-rate").textContent = formatPercent(stats.error_rate);
    document.getElementById("usage-avg-latency").textContent = formatMs(stats.avg_latency_ms);
    document.getElementById("usage-avg-retrieval").textContent = formatMs(stats.avg_retrieval_ms);
    document.getElementById("usage-avg-llm").textContent = formatMs(stats.avg_llm_ms);
}

function renderArtifactGrid(artifacts) {
    const grid = document.getElementById("artifact-grid");
    const keys = Object.keys(artifacts);
    if (!keys.length) {
        grid.innerHTML = '<div class="empty-state">Belum ada artifact evaluasi.</div>';
        return;
    }

    grid.innerHTML = keys.map((key) => {
        const item = artifacts[key];
        const viewButton = item.exists
            ? `<a class="btn-secondary" href="/api/eval/artifacts/${encodeURIComponent(key)}" target="_blank" rel="noopener">Open</a>`
            : "";
        return `
            <div class="artifact-card">
                <h3>${escapeHtml(artifactLabels[key] || key)}</h3>
                <div class="artifact-meta">
                    <div><strong>File:</strong> ${escapeHtml(item.name || key)}</div>
                    <div><strong>Status:</strong> ${item.exists ? "Tersedia" : "Belum ada"}</div>
                    <div><strong>Size:</strong> ${item.exists ? formatBytes(item.size || 0) : "-"}</div>
                    <div><strong>Updated:</strong> ${item.modified_at ? formatDate(item.modified_at) : "-"}</div>
                </div>
                <div class="artifact-actions">${viewButton}</div>
            </div>
        `;
    }).join("");
}

function renderPreviewGrid(artifacts) {
    const grid = document.getElementById("preview-grid");
    const available = previewArtifacts.filter((key) => artifacts[key] && artifacts[key].exists);
    if (!available.length) {
        grid.innerHTML = '<div class="empty-state">Belum ada visualisasi.</div>';
        return;
    }
    grid.innerHTML = available.map((key) => `
        <div class="preview-card">
            <h3>${escapeHtml(artifactLabels[key] || key)}</h3>
            <img src="/api/eval/artifacts/${encodeURIComponent(key)}?t=${Date.now()}" alt="${escapeHtml(artifactLabels[key] || key)}">
        </div>
    `).join("");
}

async function loadReports(conversationId = "") {
    try {
        const url = conversationId
            ? `/api/reports?conversation_id=${encodeURIComponent(conversationId)}`
            : "/api/reports";
        const res = await fetch(url);
        const json = await res.json();
        if (!res.ok) throw new Error(json.error || "Failed to load reports");

        renderReportStats(json.stats || {});
        renderConversationFilter(json.conversations || [], conversationId);
        renderReportsTable(json.reports || []);
    } catch (error) {
        console.error(error);
        showToast(error.message, "error");
    }
}

function renderReportStats(stats) {
    document.getElementById("stat-upvotes").textContent = stats.total_upvotes || 0;
    document.getElementById("stat-downvotes").textContent = stats.total_downvotes || 0;
    document.getElementById("stat-responses").textContent = stats.total_responses || 0;
    document.getElementById("stat-conversations").textContent = stats.total_conversations || 0;
}

function renderConversationFilter(conversations, selectedValue) {
    const dropdown = document.getElementById("filter-conversation");
    dropdown.innerHTML = '<option value="">Tampilkan Semua Conversation</option>';
    conversations.forEach((conv) => {
        const option = document.createElement("option");
        option.value = conv.id;
        option.selected = conv.id === selectedValue;
        const shortId = (conv.id.split("_")[1] || conv.id).substring(0, 12);
        option.textContent = `${shortId} — ${formatDate(conv.created_at)}`;
        dropdown.appendChild(option);
    });
}

function renderReportsTable(rows) {
    const tbody = document.getElementById("table-body");
    const empty = document.getElementById("uat-empty-state");
    tbody.innerHTML = "";
    if (!rows.length) {
        empty.style.display = "block";
        return;
    }
    empty.style.display = "none";
    rows.forEach((row) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
            <td>${row.no}</td>
            <td title="${escapeHtml(row.conversation_id)}">${escapeHtml(((row.conversation_id || "").split("_")[1] || row.conversation_id || "").substring(0, 12))}</td>
            <td>${escapeHtml(row.question || "")}</td>
            <td>${escapeHtml(row.answer || "")}</td>
            <td>${renderVoteBadge(row.vote)}</td>
        `;
        tbody.appendChild(tr);
    });
}

function renderVoteBadge(vote) {
    if (vote === 1) return '<span class="vote-badge upvote">Upvote</span>';
    if (vote === -1) return '<span class="vote-badge downvote">Downvote</span>';
    return '<span class="vote-badge none">—</span>';
}

function formatMetric(value) {
    return typeof value === "number" ? value.toFixed(3) : "-";
}

function formatPercent(value) {
    return typeof value === "number" ? `${value.toFixed(2)}%` : "-";
}

function formatMs(value) {
    return typeof value === "number" ? `${value.toFixed(2)} ms` : "-";
}

function formatBytes(value) {
    if (!value) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let n = value;
    let idx = 0;
    while (n >= 1024 && idx < units.length - 1) {
        n /= 1024;
        idx += 1;
    }
    return `${n.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

function formatDate(iso) {
    if (!iso) return "-";
    try {
        return new Date(iso).toLocaleString("id-ID");
    } catch (_) {
        return iso;
    }
}

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

function showToast(message, type = "success") {
    const existing = document.querySelector(".toast");
    if (existing) existing.remove();
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    document.body.appendChild(toast);
    setTimeout(() => toast.classList.add("show"), 10);
    setTimeout(() => {
        toast.classList.remove("show");
        setTimeout(() => toast.remove(), 300);
    }, 3500);
}
