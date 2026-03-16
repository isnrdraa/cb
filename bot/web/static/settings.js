// Settings Script

const defaultSettings = {
    provider: 'openrouter',
    model: 'google/gemini-2.5-flash-lite',
    temperature: 0.15,
    num_predict: 2048,
    num_ctx: 3584,
    topk_retrieve: 25,
    topk_rerank: 7,
    min_score: 0.22,
    max_context: 5500,
    semantic_weight: 0.65,
};

// Model list per provider
const providerModels = {
    ollama: [
        { value: 'gemma3:4b',         label: 'gemma3:4b' },
        { value: 'gemma3:4b-it-qat',  label: 'gemma3:4b-it-qat' },
        { value: 'qwen2.5:3b',        label: 'qwen2.5:3b' },
        { value: 'qwen2.5:1.5b',      label: 'qwen2.5:1.5b' },
        { value: 'phi3:mini',         label: 'phi3:mini' },
        { value: 'llama3.2:3b',       label: 'llama3.2:3b' },
    ],
    openrouter: [
        { value: 'google/gemma-3-27b-it',       label: 'google/gemma-3-27b-it' },
        { value: 'google/gemma-3-12b-it',       label: 'google/gemma-3-12b-it' },
        { value: 'google/gemma-3-4b-it',        label: 'google/gemma-3-4b-it' },
        { value: 'google/gemini-2.5-flash-lite', label: 'google/gemini-2.5-flash-lite' },
        { value: 'google/gemini-2.0-flash-001', label: 'google/gemini-2.0-flash-001' },
    ],
    gemini: [
        { value: 'gemini-2.0-flash',        label: 'gemini-2.0-flash' },
        { value: 'gemini-2.0-flash-lite',   label: 'gemini-2.0-flash-lite' },
        { value: 'gemini-1.5-flash',        label: 'gemini-1.5-flash' },
        { value: 'gemini-1.5-pro',          label: 'gemini-1.5-pro' },
    ],
};

function updateModelOptions(provider, selectedModel) {
    const modelEl = document.getElementById('setting-model');
    if (!modelEl) return;

    const models = providerModels[provider] || [];
    modelEl.innerHTML = '';

    models.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m.value;
        opt.textContent = m.label;
        modelEl.appendChild(opt);
    });

    // Jika model yang tersimpan tidak ada di list provider ini, tambahkan sebagai opsi custom
    if (selectedModel) {
        let found = Array.from(modelEl.options).some(o => o.value === selectedModel);
        if (!found) {
            const opt = document.createElement('option');
            opt.value = selectedModel;
            opt.textContent = selectedModel + ' (custom)';
            modelEl.appendChild(opt);
        }
        modelEl.value = selectedModel;
    }
}

// Slider Bindings
const sliderBindings = [
    { slider: 'setting-temperature', display: 'temp-val' },
    { slider: 'setting-max-tokens', display: 'tokens-val' },
    { slider: 'setting-ctx', display: 'ctx-val' },
    { slider: 'setting-topk-retrieve', display: 'retrieve-val' },
    { slider: 'setting-topk-rerank', display: 'rerank-val' },
    { slider: 'setting-min-score', display: 'score-val' },
    { slider: 'setting-max-context', display: 'context-val' },
    { slider: 'setting-semantic', display: 'semantic-val' },
];

document.addEventListener('DOMContentLoaded', () => {
    setupSliders();
    loadCurrentConfig();
    loadStats();

    // Filter model list saat provider berubah
    document.getElementById('setting-provider').addEventListener('change', (e) => {
        const currentModel = document.getElementById('setting-model').value;
        updateModelOptions(e.target.value, currentModel);
    });
});

function setupSliders() {
    sliderBindings.forEach(({ slider, display }) => {
        const el = document.getElementById(slider);
        const disp = document.getElementById(display);
        if (el && disp) {
            el.addEventListener('input', () => {
                disp.textContent = el.value;

                // Update Lexical
                if (slider === 'setting-semantic') {
                    const lex = (1 - parseFloat(el.value)).toFixed(1);
                    document.getElementById('lexical-val').textContent = lex;
                }
            });
        }
    });
}

async function loadCurrentConfig() {
    try {
        const res = await fetch('/api/config');
        const data = await res.json();

        // Provider
        const providerEl = document.getElementById('setting-provider');
        if (providerEl && data.provider) {
            providerEl.value = data.provider;
            document.getElementById('provider-badge').textContent = data.provider;
        }

        // Model — update list sesuai provider terlebih dahulu
        if (data.provider) {
            updateModelOptions(data.provider, data.model);
        }

        // Sliders
        setSlider('setting-temperature', 'temp-val', data.temperature);
        setSlider('setting-max-tokens', 'tokens-val', data.num_predict);
        setSlider('setting-ctx', 'ctx-val', data.num_ctx);
        setSlider('setting-topk-retrieve', 'retrieve-val', data.topk_retrieve);
        setSlider('setting-topk-rerank', 'rerank-val', data.topk_rerank);
        setSlider('setting-min-score', 'score-val', data.min_score);
        setSlider('setting-max-context', 'context-val', data.max_context);
        setSlider('setting-semantic', 'semantic-val', data.semantic_weight);

        if (data.semantic_weight !== undefined) {
            const lex = (1 - data.semantic_weight).toFixed(1);
            document.getElementById('lexical-val').textContent = lex;
        }

    } catch (e) {
        console.error('Failed to load config:', e);
        showToast('Gagal memuat pengaturan', 'error');
    }
}

function setSlider(sliderId, displayId, value) {
    const slider = document.getElementById(sliderId);
    const display = document.getElementById(displayId);
    if (slider && value !== undefined) slider.value = value;
    if (display && value !== undefined) display.textContent = value;
}

async function loadStats() {
    try {
        const res = await fetch('/api/stats');
        const data = await res.json();
        const statDocs = document.getElementById('stat-docs');
        if (statDocs) statDocs.textContent = data.total_docs || 0;
    } catch (e) {
        console.error('Failed to load stats:', e);
    }
}

function getFormValues() {
    return {
        provider: document.getElementById('setting-provider').value,
        model: document.getElementById('setting-model').value,
        temperature: parseFloat(document.getElementById('setting-temperature').value),
        num_predict: parseInt(document.getElementById('setting-max-tokens').value),
        num_ctx: parseInt(document.getElementById('setting-ctx').value),
        topk_retrieve: parseInt(document.getElementById('setting-topk-retrieve').value),
        topk_rerank: parseInt(document.getElementById('setting-topk-rerank').value),
        min_score: parseFloat(document.getElementById('setting-min-score').value),
        max_context: parseInt(document.getElementById('setting-max-context').value),
        semantic_weight: parseFloat(document.getElementById('setting-semantic').value),
    };
}

async function saveAllSettings() {
    const settings = getFormValues();
    const btn = document.getElementById('btn-save');
    btn.textContent = 'Menyimpan...';
    btn.disabled = true;

    try {
        const res = await fetch('/api/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(settings)
        });

        if (res.ok) {
            document.getElementById('provider-badge').textContent = settings.provider;
            showToast('Pengaturan berhasil disimpan!', 'success');
        } else {
            showToast('Gagal menyimpan pengaturan', 'error');
        }
    } catch (e) {
        console.error('Failed to save:', e);
        showToast('Gagal menyimpan pengaturan', 'error');
    } finally {
        btn.textContent = 'Simpan Pengaturan';
        btn.disabled = false;
    }
}

function resetAllSettings() {
    const s = defaultSettings;

    document.getElementById('setting-provider').value = s.provider;
    document.getElementById('setting-model').value = s.model;

    setSlider('setting-temperature', 'temp-val', s.temperature);
    setSlider('setting-max-tokens', 'tokens-val', s.num_predict);
    setSlider('setting-ctx', 'ctx-val', s.num_ctx);
    setSlider('setting-topk-retrieve', 'retrieve-val', s.topk_retrieve);
    setSlider('setting-topk-rerank', 'rerank-val', s.topk_rerank);
    setSlider('setting-min-score', 'score-val', s.min_score);
    setSlider('setting-max-context', 'context-val', s.max_context);
    setSlider('setting-semantic', 'semantic-val', s.semantic_weight);

    const lex = (1 - s.semantic_weight).toFixed(1);
    document.getElementById('lexical-val').textContent = lex;

    showToast('Direset ke default. Klik Simpan untuk menerapkan.', 'success');
}

async function rebuildCache() {
    const btn = document.getElementById('btn-rebuild');
    btn.textContent = '⏳ Membangun ulang...';
    btn.disabled = true;

    try {
        const res = await fetch('/api/cache/rebuild', { method: 'POST' });
        const data = await res.json();
        if (res.ok) {
            showToast(data.message || 'Cache berhasil dibangun ulang!', 'success');
            // Refresh stats
            loadStats();
        } else {
            showToast(data.error || 'Gagal rebuild cache', 'error');
        }
    } catch (e) {
        console.error('Rebuild cache error:', e);
        showToast('Gagal menghubungi server', 'error');
    } finally {
        btn.textContent = '🔄 Rebuild Cache';
        btn.disabled = false;
    }
}

async function restartServer() {
    if (!confirm('Yakin ingin merestart server? Koneksi akan terputus sebentar.')) return;

    const btn = document.getElementById('btn-restart');
    btn.textContent = '⏳ Merestart...';
    btn.disabled = true;

    try {
        const res = await fetch('/api/server/restart', { method: 'POST' });
        const data = await res.json();
        if (res.ok) {
            showToast('Server sedang restart, halaman akan dimuat ulang...', 'success');
            setTimeout(() => location.reload(), 3000);
        } else {
            showToast(data.error || 'Gagal restart server', 'error');
            btn.textContent = '⟳ Restart Server';
            btn.disabled = false;
        }
    } catch (e) {
        // Server mungkin sudah restart, coba reload
        showToast('Server restart, memuat ulang halaman...', 'success');
        setTimeout(() => location.reload(), 3000);
    }
}

async function updateGroundTruth() {
    const query = document.getElementById('gt-query').value.trim();
    const idsRaw = document.getElementById('gt-ids').value.trim();

    if (!query) {
        showToast('Query tidak boleh kosong', 'error');
        return;
    }
    if (!idsRaw) {
        showToast('Doc IDs ground truth tidak boleh kosong', 'error');
        return;
    }

    const groundTruth = idsRaw.split(',').map(s => s.trim()).filter(s => s.length > 0);
    if (groundTruth.length === 0) {
        showToast('Masukkan setidaknya satu Doc ID', 'error');
        return;
    }

    const btn = document.getElementById('btn-update-gt');
    btn.textContent = '⏳ Menyimpan...';
    btn.disabled = true;

    try {
        const res = await fetch('/api/eval/update_ground_truth', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query, ground_truth: groundTruth })
        });
        const data = await res.json();
        if (res.ok) {
            showToast(`Ground truth berhasil diperbarui untuk: "${query}"`, 'success');
            document.getElementById('gt-query').value = '';
            document.getElementById('gt-ids').value = '';
        } else {
            showToast(data.error || 'Gagal update ground truth', 'error');
        }
    } catch (e) {
        console.error('Update ground truth error:', e);
        showToast('Gagal menghubungi server', 'error');
    } finally {
        btn.textContent = '📝 Update Ground Truth';
        btn.disabled = false;
    }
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
    }, 3000);
}
