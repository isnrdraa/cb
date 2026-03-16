// Main Script

const chatMessages = document.getElementById('chat-messages');
const messageInput = document.getElementById('message-input');
const sendBtn = document.getElementById('send-btn');
const welcome = document.getElementById('welcome');
const sidebar = document.getElementById('sidebar');
const sessionList = document.getElementById('session-list');

let isLoading = false;
let currentChatId = null;

// Browser ID
function getBrowserId() {
    let id = localStorage.getItem('fti_browser_id');
    if (!id) {
        id = 'b_' + crypto.randomUUID();
        localStorage.setItem('fti_browser_id', id);
    }
    return id;
}

// Init
document.addEventListener('DOMContentLoaded', () => {
    loadConfig();
    loadSessions();
    messageInput.focus();

    // Restore Chat
    const lastChat = localStorage.getItem('fti_current_chat');
    if (lastChat) {
        loadChat(lastChat);
    }
});

// Sidebar
function toggleSidebar() {
    sidebar.classList.toggle('collapsed');
    sidebar.classList.toggle('open');

    // Mobile Overlay
    if (window.innerWidth <= 768) {
        let overlay = document.querySelector('.sidebar-overlay');
        if (!overlay) {
            overlay = document.createElement('div');
            overlay.className = 'sidebar-overlay';
            overlay.onclick = () => toggleSidebar();
            document.body.appendChild(overlay);
        }
        overlay.classList.toggle('show', sidebar.classList.contains('open'));
    } else {
        // Desktop Cleanup
        const overlay = document.querySelector('.sidebar-overlay');
        if (overlay) overlay.classList.remove('show');
    }
}

// Config
async function loadConfig() {
    try {
        const res = await fetch('/api/config');
        const data = await res.json();
        const model = data.model || 'Unknown';
        // Singkat nama model: ambil bagian setelah '/' terakhir
        const shortModel = model.includes('/') ? model.split('/').pop() : model;
        document.getElementById('current-model').textContent = shortModel;
    } catch (e) {
        console.error('Failed to load config:', e);
    }
}

// Sessions
async function loadSessions() {
    try {
        const res = await fetch('/api/sessions?browser_id=' + encodeURIComponent(getBrowserId()));
        const data = await res.json();
        renderSessions(data.sessions || []);
    } catch (e) {
        console.error('Failed to load sessions:', e);
        sessionList.innerHTML = '<div class="sessions-empty">Tidak dapat memuat riwayat chat</div>';
    }
}

function renderSessions(sessions) {
    if (!sessions.length) {
        sessionList.innerHTML = '<div class="sessions-empty">Belum ada riwayat chat.<br>Mulai percakapan baru!</div>';
        return;
    }

    sessionList.innerHTML = sessions.map(s => {
        const isActive = s.id === currentChatId;
        const date = formatSessionDate(s.updated_at);
        return `
            <div class="session-item ${isActive ? 'active' : ''}" 
                 onclick="loadChat('${s.id}')" data-id="${s.id}">
                <div class="session-icon">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
                    </svg>
                </div>
                <div class="session-info">
                    <div class="session-preview">${escapeHtml(s.preview)}</div>
                    <div class="session-meta">${date} · ${s.message_count} pesan</div>
                </div>
                <button class="session-delete" onclick="event.stopPropagation(); deleteChat('${s.id}')" title="Hapus">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <line x1="18" y1="6" x2="6" y2="18"></line>
                        <line x1="6" y1="6" x2="18" y2="18"></line>
                    </svg>
                </button>
            </div>
        `;
    }).join('');
}

function formatSessionDate(isoStr) {
    if (!isoStr) return '';
    try {
        const d = new Date(isoStr);
        const now = new Date();
        const diff = now - d;
        const mins = Math.floor(diff / 60000);
        if (mins < 1) return 'Baru saja';
        if (mins < 60) return `${mins} menit lalu`;
        const hours = Math.floor(mins / 60);
        if (hours < 24) return `${hours} jam lalu`;
        const days = Math.floor(hours / 24);
        if (days < 7) return `${days} hari lalu`;
        return d.toLocaleDateString('id-ID', { day: 'numeric', month: 'short' });
    } catch {
        return '';
    }
}

async function createNewChat() {
    try {
        const res = await fetch('/api/sessions/new', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ browser_id: getBrowserId() })
        });
        const data = await res.json();
        if (data.chat_id) {
            currentChatId = data.chat_id;
            localStorage.setItem('fti_current_chat', currentChatId);
            clearChatUI();
            showWelcome();
            loadSessions();
            showToast('Chat baru dimulai');
        }
    } catch (e) {
        showToast('Gagal membuat chat baru', 'error');
    }
}

async function loadChat(chatId) {
    currentChatId = chatId;
    localStorage.setItem('fti_current_chat', chatId);

    try {
        const res = await fetch(`/api/sessions/${chatId}/messages?browser_id=${encodeURIComponent(getBrowserId())}`);
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || 'Gagal memuat chat');
        }
        clearChatUI();

        if (data.messages && data.messages.length > 0) {
            hideWelcome();
            data.messages.forEach(msg => {
                addMessage(msg.content, msg.role, msg.id, msg.vote);
            });
        } else {
            showWelcome();
        }

        // Highlight
        document.querySelectorAll('.session-item').forEach(el => {
            el.classList.toggle('active', el.dataset.id === chatId);
        });

        // Close Mobile Sidebar
        if (window.innerWidth <= 768 && sidebar.classList.contains('open')) {
            toggleSidebar();
        }
    } catch (e) {
        console.error('Failed to load chat:', e);
        showToast('Gagal memuat chat', 'error');
    }
}

async function deleteChat(chatId) {
    if (!confirm('Hapus chat ini?')) return;

    try {
        const res = await fetch(`/api/sessions/${chatId}/delete`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ browser_id: getBrowserId() })
        });
        if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            throw new Error(data.error || 'Gagal menghapus chat');
        }
        if (currentChatId === chatId) {
            currentChatId = null;
            localStorage.removeItem('fti_current_chat');
            clearChatUI();
            showWelcome();
        }
        loadSessions();
        showToast('Chat dihapus');
    } catch (e) {
        showToast('Gagal menghapus chat', 'error');
    }
}

// UI Helpers
function clearChatUI() {
    chatMessages.innerHTML = '';
    // Show Welcome
    const welcomeEl = document.createElement('div');
    welcomeEl.className = 'welcome-container';
    welcomeEl.id = 'welcome';
    welcomeEl.innerHTML = `
        <div class="welcome-logo">FTI</div>
        <h2>FTI RAG Assistant</h2>
        <p>Tanyakan apapun tentang Fakultas Teknologi Informasi UKSW</p>
    `;
    chatMessages.appendChild(welcomeEl);
}

function showWelcome() {
    const w = document.getElementById('welcome');
    if (w) w.style.display = 'flex';
}

function hideWelcome() {
    const w = document.getElementById('welcome');
    if (w) w.style.display = 'none';
}

// Send Message
function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage(e);
    }
}

function autoResize(textarea) {
    textarea.style.height = 'auto';
    textarea.style.height = Math.min(textarea.scrollHeight, 180) + 'px';
}


async function sendMessage(e) {
    e.preventDefault();

    const message = messageInput.value.trim();
    if (!message || isLoading) return;

    hideWelcome();
    addMessage(message, 'user');

    messageInput.value = '';
    messageInput.style.height = 'auto';

    isLoading = true;
    sendBtn.disabled = true;

    // AI Container
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    messageDiv.innerHTML = `
        <div class="message-content">
            <div class="message-avatar">AI</div>
            <div class="message-body">
                <div class="message-status">
                    <div class="typing-indicator">
                        <span></span><span></span><span></span>
                    </div>
                </div>
                <div class="message-text"></div>
            </div>
        </div>
    `;
    chatMessages.appendChild(messageDiv);
    scrollToBottom();

    const statusEl = messageDiv.querySelector('.message-status');
    const textEl = messageDiv.querySelector('.message-text');
    let fullText = '';
    let sources = '';
    let docsCount = 0;
    let timeMs = 0;
    let messageId = null;  // For voting

    try {
        const response = await fetch('/api/chat/stream', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message, chat_id: currentChatId || '', browser_id: getBrowserId() })
        });
        const contentType = response.headers.get('content-type') || '';
        if (!response.ok || !contentType.includes('text/event-stream')) {
            let errMsg = 'Maaf, tidak dapat memproses permintaan.';
            try {
                const err = await response.json();
                if (err && err.error) errMsg = err.error;
            } catch (_) {
                // ignore non-json response body
            }
            throw new Error(errMsg);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder('utf-8', { stream: true });
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            // Simpan baris terakhir (mungkin belum lengkap) ke buffer
            buffer = lines.pop();

            for (const line of lines) {
                if (line.startsWith('data: ')) {
                    const raw = line.slice(6).trim();
                    if (!raw || raw === '[DONE]') continue;
                    try {
                        const data = JSON.parse(raw);

                        if (data.type === 'status') {
                            // Capture Chat ID dari status
                            if (data.chat_id && !currentChatId) {
                                currentChatId = data.chat_id;
                                localStorage.setItem('fti_current_chat', currentChatId);
                            }
                        } else if (data.type === 'content') {
                            fullText += data.text;
                            textEl.innerHTML = formatMessage(fullText);
                            statusEl.style.display = 'none';
                            scrollToBottom();
                        } else if (data.type === 'sources') {
                            sources = data.text;
                            docsCount = data.docs_count;
                        } else if (data.type === 'done') {
                            timeMs = data.time_ms;
                            messageId = data.message_id;  // Capture for voting
                            // Selalu sembunyikan typing indicator saat selesai
                            statusEl.style.display = 'none';
                            // Jika tidak ada teks jawaban sama sekali, tampilkan fallback
                            if (!fullText && !textEl.innerHTML) {
                                textEl.innerHTML = '<em style="opacity:0.6">Tidak ada jawaban yang diterima.</em>';
                            }
                            if (data.chat_id && !currentChatId) {
                                currentChatId = data.chat_id;
                                localStorage.setItem('fti_current_chat', currentChatId);
                            }
                        } else if (data.type === 'error') {
                            textEl.innerHTML = 'Maaf, terjadi kesalahan: ' + escapeHtml(data.message);
                        }
                    } catch (e) {
                        // Ignore parse errors
                    }
                }
            }
        }

        // Add Meta
        const bodyEl = messageDiv.querySelector('.message-body');

        if (timeMs) {
            const metaDiv = document.createElement('div');
            metaDiv.className = 'message-meta';
            metaDiv.innerHTML = `<span>${timeMs}ms</span>`;
            bodyEl.appendChild(metaDiv);
        }

        // Add Vote + Copy
        const actionsDiv = document.createElement('div');
        actionsDiv.className = 'message-actions';

        if (messageId) {
            actionsDiv.innerHTML = `
                <button class="vote-btn vote-up" onclick="voteMessage(${messageId}, 1, this)" title="Jawaban bagus">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path>
                    </svg>
                </button>
                <button class="vote-btn vote-down" onclick="voteMessage(${messageId}, -1, this)" title="Jawaban kurang tepat">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h2.67A2.31 2.31 0 0 1 22 4v7a2.31 2.31 0 0 1-2.33 2H17"></path>
                    </svg>
                </button>
            `;
        }
        // Tombol copy selalu ada
        const copyBtn = document.createElement('button');
        copyBtn.className = 'vote-btn copy-btn';
        copyBtn.title = 'Salin jawaban';
        copyBtn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
            <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
        </svg>`;
        copyBtn.onclick = () => copyText(fullText, copyBtn);
        actionsDiv.appendChild(copyBtn);

        bodyEl.appendChild(actionsDiv);

        // Refresh
        loadSessions();

    } catch (error) {
        textEl.innerHTML = 'Maaf, tidak dapat terhubung ke server.';
        statusEl.style.display = 'none';
    } finally {
        isLoading = false;
        sendBtn.disabled = false;
        messageInput.focus();
    }
}

// UI Utils
function addMessage(text, role, messageId = null, voteValue = null) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;

    const avatar = role === 'user' ? 'U' : 'AI';
    const formattedText = formatMessage(text);

    // Vote + Copy UI untuk pesan dari history
    let actionsHtml = '';
    if (role === 'assistant') {
        const upActive = voteValue === 1 ? 'active' : '';
        const downActive = voteValue === -1 ? 'active' : '';
        const voteHtml = messageId ? `
            <button class="vote-btn vote-up ${upActive}" onclick="voteMessage(${messageId}, 1, this)" title="Jawaban bagus">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path>
                </svg>
            </button>
            <button class="vote-btn vote-down ${downActive}" onclick="voteMessage(${messageId}, -1, this)" title="Jawaban kurang tepat">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h2.67A2.31 2.31 0 0 1 22 4v7a2.31 2.31 0 0 1-2.33 2H17"></path>
                </svg>
            </button>
        ` : '';
        actionsHtml = `
            <div class="message-actions">
                ${voteHtml}
                <button class="vote-btn copy-btn" title="Salin jawaban"
                    onclick="copyText(this.closest('.message-body').querySelector('.message-text').innerText, this)">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
                    </svg>
                </button>
            </div>
        `;
    }

    messageDiv.innerHTML = `
        <div class="message-content">
            <div class="message-avatar">${avatar}</div>
            <div class="message-body">
                <div class="message-text">${formattedText}</div>
                ${actionsHtml}
            </div>
        </div>
    `;

    chatMessages.appendChild(messageDiv);
    scrollToBottom();
    return messageDiv;
}

async function copyText(text, btn) {
    try {
        await navigator.clipboard.writeText(text);
        const orig = btn.innerHTML;
        btn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="20 6 9 17 4 12"></polyline>
        </svg>`;
        btn.style.color = 'var(--success)';
        btn.style.borderColor = 'var(--success)';
        setTimeout(() => {
            btn.innerHTML = orig;
            btn.style.color = '';
            btn.style.borderColor = '';
        }, 1500);
    } catch {
        showToast('Gagal menyalin teks', 'error');
    }
}

function toggleSourcesView(id) {
    const el = document.getElementById(id);
    if (el) el.classList.toggle('show');
}

async function voteMessage(messageId, voteValue, buttonEl) {
    try {
        const res = await fetch(`/api/messages/${messageId}/vote`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ vote: voteValue, browser_id: getBrowserId() })
        });

        if (res.ok) {
            // Update UI — container yang benar adalah .message-actions
            const voteContainer = buttonEl.closest('.message-actions');
            if (voteContainer) {
                const upBtn = voteContainer.querySelector('.vote-up');
                const downBtn = voteContainer.querySelector('.vote-down');

                if (voteValue === 1) {
                    if (upBtn) upBtn.classList.add('active');
                    if (downBtn) downBtn.classList.remove('active');
                    showToast('Terima kasih atas feedback positif Anda!');
                } else {
                    if (downBtn) downBtn.classList.add('active');
                    if (upBtn) upBtn.classList.remove('active');
                    showToast('Feedback Anda membantu kami memperbaiki jawaban.');
                }
            }
        } else {
            const data = await res.json().catch(() => ({}));
            showToast(data.error || 'Gagal mengirim feedback', 'error');
        }
    } catch (e) {
        console.error('Vote failed:', e);
        showToast('Gagal mengirim feedback', 'error');
    }
}

function formatMessage(text) {
    // Escape HTML terlebih dahulu
    text = escapeHtml(text);

    // Inline code (sebelum bold/italic agar tidak conflik)
    text = text.replace(/`([^`]+)`/g, '<code>$1</code>');

    // Bold & italic
    text = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    text = text.replace(/__(.*?)__/g, '<strong>$1</strong>');
    text = text.replace(/\*(.*?)\*/g, '<em>$1</em>');

    // Proses per-baris untuk heading & list
    const lines = text.split('\n');
    const result = [];
    let inUl = false;
    let inOl = false;

    for (const line of lines) {
        const h3Match = line.match(/^### (.+)$/);
        const h2Match = line.match(/^## (.+)$/);
        const h1Match = line.match(/^# (.+)$/);
        const ulMatch = line.match(/^[-*] (.+)$/);
        const olMatch = line.match(/^(\d+)\. (.+)$/);

        if (h1Match || h2Match || h3Match) {
            if (inUl) { result.push('</ul>'); inUl = false; }
            if (inOl) { result.push('</ol>'); inOl = false; }
            if (h3Match) result.push(`<h3>${h3Match[1]}</h3>`);
            else if (h2Match) result.push(`<h2>${h2Match[1]}</h2>`);
            else result.push(`<h1>${h1Match[1]}</h1>`);
        } else if (ulMatch) {
            if (inOl) { result.push('</ol>'); inOl = false; }
            if (!inUl) { result.push('<ul>'); inUl = true; }
            result.push(`<li>${ulMatch[1]}</li>`);
        } else if (olMatch) {
            if (inUl) { result.push('</ul>'); inUl = false; }
            if (!inOl) { result.push('<ol>'); inOl = true; }
            result.push(`<li>${olMatch[2]}</li>`);
        } else {
            if (inUl) { result.push('</ul>'); inUl = false; }
            if (inOl) { result.push('</ol>'); inOl = false; }
            result.push(line);
        }
    }
    if (inUl) result.push('</ul>');
    if (inOl) result.push('</ol>');

    // Gabungkan baris, bungkus paragraf
    let joined = result.join('\n');
    const paragraphs = joined.split('\n\n');
    if (paragraphs.length > 1) {
        joined = paragraphs.map(p => p.trim() ? `<p>${p}</p>` : '').join('');
    }
    joined = joined.replace(/\n/g, '<br>');
    return joined;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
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
