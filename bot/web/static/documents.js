// Documents Management Script

let _pollTimer = null;

// ─── Init ───────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    loadDocuments();
    loadStats();
    setupDropZone();
    pollStatus(); // cek status ingest yang mungkin masih berjalan
});

// ─── Load file list ──────────────────────────────────────────────────────────
async function loadDocuments() {
    try {
        const res = await fetch('/api/documents');
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Gagal memuat');
        renderDocList(data.files || []);
    } catch (e) {
        showToast('Gagal memuat daftar dokumen: ' + e.message, 'error');
    }
}

function renderDocList(files) {
    const empty = document.getElementById('doc-empty');
    const table = document.getElementById('doc-table');
    const tbody = document.getElementById('doc-tbody');
    const counter = document.getElementById('doc-count');
    const infoFiles = document.getElementById('info-files');

    counter.textContent = `${files.length} file`;
    if (infoFiles) infoFiles.textContent = files.length;

    if (files.length === 0) {
        empty.style.display = 'flex';
        table.style.display = 'none';
        return;
    }

    empty.style.display = 'none';
    table.style.display = 'table';

    tbody.innerHTML = files.map((f, i) => `
        <tr id="row-${CSS.escape(f.name)}">
            <td class="td-no">${i + 1}</td>
            <td class="td-name">
                <span class="file-ext-badge ext-${f.ext}">${f.ext.toUpperCase()}</span>
                ${escHtml(f.name)}
            </td>
            <td class="td-type">${f.ext.toUpperCase()}</td>
            <td class="td-size">${f.size_kb} KB</td>
            <td class="td-date">${f.modified}</td>
            <td class="td-action">
                <button class="btn-delete" data-filename="${escHtml(f.name)}" title="Hapus file ini">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <polyline points="3 6 5 6 21 6"></polyline>
                        <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path>
                        <path d="M10 11v6M14 11v6"></path>
                        <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"></path>
                    </svg>
                    Hapus
                </button>
            </td>
        </tr>
    `).join('');

    // Attach event listeners setelah render (hindari inline onclick yang bisa break karena single quote)
    tbody.querySelectorAll('.btn-delete').forEach(btn => {
        btn.addEventListener('click', () => deleteDocument(btn.dataset.filename));
    });
}

// ─── Load stats ───────────────────────────────────────────────────────────────
async function loadStats() {
    try {
        const res = await fetch('/api/stats');
        const data = await res.json();
        const el = document.getElementById('info-docs');
        if (el) el.textContent = data.total_docs ?? '-';
    } catch (_) { }
}

// ─── Upload ───────────────────────────────────────────────────────────────────
function setupDropZone() {
    const zone = document.getElementById('drop-zone');
    const input = document.getElementById('file-input');

    // Input change
    input.addEventListener('change', () => {
        if (input.files.length) handleFiles(Array.from(input.files));
        input.value = '';
    });

    // Drag events
    zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
    zone.addEventListener('dragleave', e => { e.preventDefault(); zone.classList.remove('drag-over'); });
    zone.addEventListener('drop', e => {
        e.preventDefault();
        zone.classList.remove('drag-over');
        const files = Array.from(e.dataTransfer.files).filter(f => isAllowed(f.name));
        if (files.length) handleFiles(files);
        else showToast('Format tidak didukung. Gunakan PDF, DOCX, PPTX, atau XLSX.', 'error');
    });
}

function isAllowed(name) {
    return /\.(pdf|docx|pptx|xlsx)$/i.test(name);
}

async function handleFiles(files) {
    const queue = document.getElementById('upload-queue');
    const itemsEl = document.getElementById('upload-items');
    queue.style.display = 'block';

    for (const file of files) {
        if (!isAllowed(file.name)) {
            showToast(`"${file.name}" tidak didukung, dilewati.`, 'error');
            continue;
        }

        const itemId = 'uitem-' + Date.now() + Math.random().toString(36).slice(2);
        const div = document.createElement('div');
        div.className = 'upload-item';
        div.id = itemId;
        div.innerHTML = `
            <span class="upload-item-name">${escHtml(file.name)}</span>
            <span class="upload-item-status uploading">Mengunggah...</span>
        `;
        itemsEl.appendChild(div);

        try {
            const form = new FormData();
            form.append('file', file);
            const res = await fetch('/api/documents/upload', { method: 'POST', body: form });
            const data = await res.json();

            if (res.ok) {
                div.querySelector('.upload-item-status').textContent = 'Berhasil';
                div.querySelector('.upload-item-status').className = 'upload-item-status success';
                showToast(data.message, 'success');
                startPolling();
            } else {
                div.querySelector('.upload-item-status').textContent = 'Gagal: ' + (data.error || 'Gagal');
                div.querySelector('.upload-item-status').className = 'upload-item-status error';
                showToast(data.error || 'Gagal upload', 'error');
            }
        } catch (e) {
            div.querySelector('.upload-item-status').textContent = 'Error jaringan';
            div.querySelector('.upload-item-status').className = 'upload-item-status error';
        }

        // Bersihkan item setelah 4 detik
        setTimeout(() => { div.remove(); if (!itemsEl.children.length) queue.style.display = 'none'; }, 4000);
    }
}

// ─── Delete ───────────────────────────────────────────────────────────────────
async function deleteDocument(filename) {
    if (!confirm(`Hapus file "${filename}"?\n\nFile akan dihapus permanen dan index akan dibangun ulang.`)) return;

    try {
        const res = await fetch(`/api/documents/${encodeURIComponent(filename)}`, { method: 'DELETE' });
        const data = await res.json();

        if (res.ok) {
            showToast(data.message, 'success');
            loadDocuments();
            startPolling();
        } else {
            showToast(data.error || 'Gagal menghapus file', 'error');
        }
    } catch (e) {
        showToast('Gagal menghubungi server', 'error');
    }
}

// ─── Re-ingest manual ─────────────────────────────────────────────────────────
async function triggerReingest() {
    if (!confirm('Jalankan ulang proses ingest + rebuild index untuk semua dokumen?')) return;

    const btn = document.getElementById('btn-reingest');
    btn.disabled = true;
    btn.textContent = 'Memproses...';

    try {
        const res = await fetch('/api/cache/rebuild', { method: 'POST' });
        const data = await res.json();
        if (res.ok) {
            showToast(data.message || 'Proses dimulai...', 'success');
            startPolling();
        } else {
            showToast(data.error || 'Gagal memulai proses', 'error');
        }
    } catch (e) {
        showToast('Gagal menghubungi server', 'error');
    } finally {
        btn.textContent = 'Re-ingest Semua';
        btn.disabled = false;
    }
}

// ─── Status Polling ──────────────────────────────────────────────────────────
function startPolling() {
    if (_pollTimer) return; // sudah berjalan
    _pollTimer = setInterval(pollStatus, 1200);
    showStatusBar(true);
}

function stopPolling() {
    if (_pollTimer) { clearInterval(_pollTimer); _pollTimer = null; }
}

async function pollStatus() {
    try {
        const res = await fetch('/api/documents/status');
        const data = await res.json();
        updateStatusBar(data);

        if (!data.running) {
            stopPolling();
            // Refresh daftar file & stats setelah selesai
            if (data.last_result === 'ok') {
                loadDocuments();
                loadStats();
            }
            // Sembunyikan status bar setelah 5 detik
            setTimeout(() => showStatusBar(false), 5000);
        }
    } catch (_) { }
}

function showStatusBar(visible) {
    const bar = document.getElementById('status-bar');
    if (bar) bar.style.display = visible ? 'flex' : 'none';
}

function updateStatusBar(data) {
    const bar = document.getElementById('status-bar');
    const msg = document.getElementById('status-message');
    const fill = document.getElementById('progress-fill');
    const pct = document.getElementById('status-pct');
    const icon = document.getElementById('status-icon');

    if (!bar) return;
    bar.style.display = 'flex';

    const p = data.progress ?? 0;
    msg.textContent = data.message || 'Memproses...';
    fill.style.width = p + '%';
    pct.textContent = p + '%';

    if (data.running) {
        icon.textContent = '...';
        bar.className = 'doc-status-bar running';
    } else if (data.last_result === 'ok') {
        icon.textContent = 'OK';
        bar.className = 'doc-status-bar success';
    } else if (data.last_result === 'error') {
        icon.textContent = 'X';
        bar.className = 'doc-status-bar error';
    }
}

// ─── Helpers ─────────────────────────────────────────────────────────────────
function escHtml(str) {
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

function showToast(message, type = 'success') {
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    document.body.appendChild(toast);

    setTimeout(() => toast.classList.add('show'), 10);
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}
