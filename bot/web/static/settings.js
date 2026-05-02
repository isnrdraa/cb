// Settings Script

const defaultSettings = {
    provider: 'sumopod',
    model: 'gpt-4o-mini',
    ragas_provider: 'sumopod',
    ragas_model: 'gpt-4o-mini',
    embed_provider: 'sumopod',
    embed_model: 'text-embedding-3-large',
    ragas_embed_provider: 'sumopod',
    ragas_embed_model: 'text-embedding-3-large',
    temperature: 0.2,
    num_predict: 2048,
    num_ctx: 3584,
    topk_retrieve: 25,
    topk_rerank: 3,
    min_score: 0.35,
    max_context: 2500,
    semantic_weight: 0.7,
};

const dynamicProviderModels = {};

// Model list per provider
const providerModels = {
    'api-isnrdra': [
        { value: 'claude-opus-4.6', label: 'claude-opus-4.6' },
        { value: 'deepseek-v3-2-volc', label: 'deepseek-v3-2-volc' },
        { value: 'enowx-default', label: 'enowx-default' },
        { value: 'gemini-2.5-flash', label: 'gemini-2.5-flash' },
        { value: 'gemini-2.5-pro', label: 'gemini-2.5-pro' },
        { value: 'gemini-3.0-flash', label: 'gemini-3.0-flash' },
        { value: 'gemini-3.1-flash-lite', label: 'gemini-3.1-flash-lite' },
        { value: 'gemini-3.1-pro', label: 'gemini-3.1-pro' },
        { value: 'gpt-5.1', label: 'gpt-5.1' },
        { value: 'gpt-5.1-codex', label: 'gpt-5.1-codex' },
        { value: 'gpt-5.1-codex-max', label: 'gpt-5.1-codex-max' },
        { value: 'gpt-5.1-codex-mini', label: 'gpt-5.1-codex-mini' },
        { value: 'gpt-5.2', label: 'gpt-5.2' },
        { value: 'gpt-5.2-codex', label: 'gpt-5.2-codex' },
        { value: 'gpt-5.3-codex', label: 'gpt-5.3-codex' },
        { value: 'gpt-5.4', label: 'gpt-5.4' },
        { value: 'kimi-k2.5', label: 'kimi-k2.5' },
    ],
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
    sumopod: [],  // Diisi dinamis via API
};

const ragasProviderModels = {
    'api-isnrdra': providerModels['api-isnrdra'],
    sumopod: providerModels.sumopod,
    openrouter: providerModels.openrouter,
};

const embedModels = {
    sumopod: [
        { value: 'text-embedding-3-small', label: 'text-embedding-3-small' },
        { value: 'text-embedding-3-large', label: 'text-embedding-3-large' },
    ],
    local: [
        { value: 'intfloat/multilingual-e5-small', label: 'multilingual-e5-small' },
        { value: 'intfloat/multilingual-e5-large', label: 'multilingual-e5-large' },
    ],
    openrouter: [
        { value: 'text-embedding-3-small', label: 'text-embedding-3-small' },
        { value: 'text-embedding-3-large', label: 'text-embedding-3-large' },
    ],
};

function getModelsForProvider(provider, isRagas = false) {
    if ((provider === 'api-isnrdra' || provider === 'sumopod') && Array.isArray(dynamicProviderModels[provider]) && dynamicProviderModels[provider].length > 0) {
        return dynamicProviderModels[provider];
    }
    return isRagas ? (ragasProviderModels[provider] || []) : (providerModels[provider] || []);
}

function getDefaultRagasModel(provider) {
    const models = getModelsForProvider(provider, true);
    return models.length > 0 ? models[0].value : '';
}

function updateEmbedModelOptions(selectId, provider, selectedModel) {
    const el = document.getElementById(selectId);
    if (!el) return;

    const models = embedModels[provider] || [];
    el.innerHTML = '';

    models.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m.value;
        opt.textContent = m.label;
        el.appendChild(opt);
    });

    if (selectedModel) {
        let found = Array.from(el.options).some(o => o.value === selectedModel);
        if (!found && selectedModel) {
            const opt = document.createElement('option');
            opt.value = selectedModel;
            opt.textContent = selectedModel + ' (custom)';
            el.appendChild(opt);
        }
        el.value = selectedModel;
    }
}

function updateModelOptions(provider, selectedModel) {
    const modelEl = document.getElementById('setting-model');
    if (!modelEl) return;

    const models = getModelsForProvider(provider);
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

function updateRagasModelOptions(provider, selectedModel) {
    const modelEl = document.getElementById('setting-ragas-model');
    if (!modelEl) return;

    const models = getModelsForProvider(provider, true);
    modelEl.innerHTML = '';

    models.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m.value;
        opt.textContent = m.label;
        modelEl.appendChild(opt);
    });

    if (selectedModel) {
        let found = Array.from(modelEl.options).some(o => o.value === selectedModel);
        if (!found && models.length === 0) {
            const opt = document.createElement('option');
            opt.value = selectedModel;
            opt.textContent = selectedModel + ' (custom)';
            modelEl.appendChild(opt);
        }
        modelEl.value = found ? selectedModel : getDefaultRagasModel(provider);
        return;
    }

    modelEl.value = getDefaultRagasModel(provider);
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

document.addEventListener('DOMContentLoaded', async () => {
    setupSliders();
    updateModelOptions(defaultSettings.provider, defaultSettings.model);
    updateRagasModelOptions(defaultSettings.ragas_provider, defaultSettings.ragas_model);
    updateEmbedModelOptions('setting-embed-model', defaultSettings.embed_provider, defaultSettings.embed_model);
    updateEmbedModelOptions('setting-ragas-embed-model', defaultSettings.ragas_embed_provider, defaultSettings.ragas_embed_model);
    // Tunggu provider models selesai di-fetch sebelum load config dari server
    await Promise.all([
        loadProviderModels('api-isnrdra'),
        loadProviderModels('sumopod'),
    ]);
    await loadCurrentConfig();
    loadStats();

    // Filter model list saat provider berubah
    document.getElementById('setting-provider').addEventListener('change', (e) => {
        const provider = e.target.value;
        const currentModel = document.getElementById('setting-model').value;
        loadProviderModels(provider);
        updateModelOptions(provider, currentModel);
    });
    document.getElementById('setting-ragas-provider').addEventListener('change', (e) => {
        const provider = e.target.value;
        const currentModel = document.getElementById('setting-ragas-model').value;
        loadProviderModels(provider);
        updateRagasModelOptions(provider, currentModel);
    });
    document.getElementById('setting-embed-provider').addEventListener('change', (e) => {
        const provider = e.target.value;
        updateEmbedModelOptions('setting-embed-model', provider, embedModels[provider]?.[0]?.value || '');
    });
    document.getElementById('setting-ragas-embed-provider').addEventListener('change', (e) => {
        const provider = e.target.value;
        updateEmbedModelOptions('setting-ragas-embed-model', provider, embedModels[provider]?.[0]?.value || '');
    });
});

async function loadProviderModels(provider) {
    if (provider !== 'api-isnrdra' && provider !== 'sumopod') return;

    try {
        const res = await fetch(`/api/provider-models?provider=${encodeURIComponent(provider)}`);
        const data = await res.json();
        if (!res.ok || !Array.isArray(data.models) || data.models.length === 0) {
            console.warn('Failed to load provider models:', data.error || res.statusText);
            return;
        }

        dynamicProviderModels[provider] = data.models;

        const providerEl = document.getElementById('setting-provider');
        const currentProvider = providerEl ? providerEl.value : defaultSettings.provider;
        const currentModel = document.getElementById('setting-model')?.value || defaultSettings.model;
        if (currentProvider === provider) {
            updateModelOptions(provider, currentModel);
        }

        const ragasProviderEl = document.getElementById('setting-ragas-provider');
        const currentRagasProvider = ragasProviderEl ? ragasProviderEl.value : defaultSettings.ragas_provider;
        const currentRagasModel = document.getElementById('setting-ragas-model')?.value || defaultSettings.ragas_model;
        if (currentRagasProvider === provider) {
            updateRagasModelOptions(provider, currentRagasModel);
        }
    } catch (e) {
        console.warn('Failed to fetch provider models:', e);
    }
}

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
        const merged = {
            ...defaultSettings,
            ...data,
        };

        // Provider
        const providerEl = document.getElementById('setting-provider');
        if (providerEl) {
            providerEl.value = merged.provider;
            document.getElementById('provider-badge').textContent = merged.provider;
        }

        // Model — update list sesuai provider terlebih dahulu
        updateModelOptions(merged.provider, merged.model);

        const ragasProviderEl = document.getElementById('setting-ragas-provider');
        if (ragasProviderEl) {
            ragasProviderEl.value = merged.ragas_provider;
            updateRagasModelOptions(merged.ragas_provider, merged.ragas_model);
        }

        // Embed provider
        const embedProviderEl = document.getElementById('setting-embed-provider');
        if (embedProviderEl && merged.embed_provider) {
            embedProviderEl.value = merged.embed_provider;
            updateEmbedModelOptions('setting-embed-model', merged.embed_provider, merged.embed_model);
        }

        // RAGAS embed provider
        const ragasEmbedProviderEl = document.getElementById('setting-ragas-embed-provider');
        if (ragasEmbedProviderEl && merged.ragas_embed_provider) {
            ragasEmbedProviderEl.value = merged.ragas_embed_provider;
            updateEmbedModelOptions('setting-ragas-embed-model', merged.ragas_embed_provider, merged.ragas_embed_model);
        }

        // Sliders
        setSlider('setting-temperature', 'temp-val', merged.temperature);
        setSlider('setting-max-tokens', 'tokens-val', merged.num_predict);
        setSlider('setting-ctx', 'ctx-val', merged.num_ctx);
        setSlider('setting-topk-retrieve', 'retrieve-val', merged.topk_retrieve);
        setSlider('setting-topk-rerank', 'rerank-val', merged.topk_rerank);
        setSlider('setting-min-score', 'score-val', merged.min_score);
        setSlider('setting-max-context', 'context-val', merged.max_context);
        setSlider('setting-semantic', 'semantic-val', merged.semantic_weight);

        if (merged.semantic_weight !== undefined) {
            const lex = (1 - merged.semantic_weight).toFixed(1);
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
        embed_provider: document.getElementById('setting-embed-provider').value,
        embed_model: document.getElementById('setting-embed-model').value,
        ragas_provider: document.getElementById('setting-ragas-provider').value,
        ragas_model: document.getElementById('setting-ragas-model').value,
        ragas_embed_provider: document.getElementById('setting-ragas-embed-provider').value,
        ragas_embed_model: document.getElementById('setting-ragas-embed-model').value,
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
    updateModelOptions(s.provider, s.model);
    document.getElementById('setting-ragas-provider').value = s.ragas_provider;
    updateRagasModelOptions(s.ragas_provider, s.ragas_model);
    document.getElementById('setting-embed-provider').value = s.embed_provider;
    updateEmbedModelOptions('setting-embed-model', s.embed_provider, s.embed_model);
    document.getElementById('setting-ragas-embed-provider').value = s.ragas_embed_provider;
    updateEmbedModelOptions('setting-ragas-embed-model', s.ragas_embed_provider, s.ragas_embed_model);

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
    btn.textContent = 'Membangun ulang...';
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
        btn.textContent = 'Rebuild Cache';
        btn.disabled = false;
    }
}

async function restartServer() {
    if (!confirm('Yakin ingin merestart server? Koneksi akan terputus sebentar.')) return;

    const btn = document.getElementById('btn-restart');
    btn.textContent = 'Merestart...';
    btn.disabled = true;

    try {
        const res = await fetch('/api/server/restart', { method: 'POST' });
        const data = await res.json();
        if (res.ok) {
            showToast('Server sedang restart, halaman akan dimuat ulang...', 'success');
            setTimeout(() => location.reload(), 3000);
        } else {
            showToast(data.error || 'Gagal restart server', 'error');
            btn.textContent = 'Restart Server';
            btn.disabled = false;
        }
    } catch (e) {
        // Server mungkin sudah restart, coba reload
        showToast('Server restart, memuat ulang halaman...', 'success');
        setTimeout(() => location.reload(), 3000);
    }
}

async function resetTestingData() {
    if (!confirm('Yakin ingin menghapus cache, logs evaluasi, visualisasi lama, dan seluruh data chat di database? Aksi ini tidak bisa dibatalkan.')) return;

    const btn = document.getElementById('btn-reset-testing');
    btn.textContent = 'Mereset...';
    btn.disabled = true;

    try {
        const res = await fetch('/api/testing/reset_all', { method: 'POST' });
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || 'Gagal reset data testing');
        }
        showToast(data.message || 'Data testing berhasil direset', 'success');
        loadStats();
    } catch (e) {
        console.error('Reset testing data error:', e);
        showToast(e.message || 'Gagal reset data testing', 'error');
    } finally {
        btn.textContent = 'Reset Testing Data';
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
