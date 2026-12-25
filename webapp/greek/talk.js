// Conversation practice. The server keeps the talk, here are the picture of it, the microphone and the voice

let talkData = null;       // The last state from the server
let talkSession = 0;       // Changes with the language, answers for the old one are ignored
let talkPending = null;    // An answer on its way: { text }, { isVoice } or { question }, {} when there is nothing to show
let talkUnsent = null;     // A recording which didn't reach the partner: { talkId, blob }
let talkShown = new Set(); // Lines whose hidden text or translation is opened: "text:id", "translation:id"
let talkAskId = null;      // The line whose correction is discussed in the sheet
let talkRecording = null;  // { recorder, stream, chunks, timer, startedAt, isCancelled }

const TALK_ART = {
    cafe: '☕', shop: '👗', market: '🍅', doctor: '🩺', rent: '🔑',
    directions: '🧭', hotel: '🛎️', office: '📄', work: '💼', friend: '👋'
};
const TALK_MAX_RECORDING = 60;  // Seconds
const TALK_STORAGE_KEY = 'greek_talk';
const TALK_SILENCE = 'data:audio/wav;base64,UklGRigAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQQAAAAAAAAA';

const TALK_TYPING = '<div class="bubble talk-typing" role="status" aria-label="Please wait"><i></i><i></i><i></i></div>';

const talkOptions = { sound: true, hideText: false, directVoice: false };
try {
    Object.assign(talkOptions, JSON.parse(localStorage.getItem(TALK_STORAGE_KEY)));
} catch (error) {
    console.warn('Options of talks are not restored', error);
}

const talkPlayer = new Audio();

// ========== State ==========

async function loadTalk() {
    const session = ++talkSession;
    let data = null;
    try {
        data = await apiRequest('talk');
    } catch (error) {
        console.error('Error loading the talk:', error);
    }
    if (session !== talkSession) return;
    talkData = data;
    document.getElementById('talk-card').classList.toggle('hidden', !talkData);
    if (talkData) {
        document.getElementById('talk-card-text').textContent = talkData.talk?.phase === 'talk'
            ? `Continue: ${talkData.talk.title}`
            : 'Talk in Greek and get corrections';
    }
}

/** `params` are an object or a recording. Returns true when it is done, false when it has failed and null when the user has left the talk in the meantime */
async function playTalk(action, params = {}, pending = {}) {
    if (talkPending) return null;
    const session = talkSession;
    const isScrolling = !pending.question;  // Questions are asked in a sheet, the talk behind it stays in place
    talkPending = pending;
    renderTalk(isScrolling);
    try {
        const data = await apiRequest(`talk/${action}`, params instanceof Blob
            ? { method: 'POST', body: params, headers: { 'Content-Type': params.type || 'application/octet-stream' } }
            : { method: 'POST', body: JSON.stringify(params) });
        if (session !== talkSession) {
            loadTalk().then(renderTalk);  // What is loaded may be older than this answer
            return null;
        }
        talkData = data;
        return true;
    } catch (error) {
        if (isScreenActive('talk-screen')) notify(error.message, { isError: true });
        return false;
    } finally {
        talkPending = null;
        renderTalk(isScrolling);
    }
}

function openTalk() {
    if (!talkData) return;
    showScreen('talk-screen');
    renderTalk();
}

function exitTalk() {
    stopTalkRecording(true);
    talkPlayer.pause();
    showMainScreen();
}

// ========== Rendering ==========

function renderTalk(isScrolling = true) {
    if (!isScreenActive('talk-screen') || !talkData) return;
    const { talk } = talkData;
    const isTalking = talk?.phase === 'talk';
    document.getElementById('talk-title').textContent = talk ? talk.title : 'Conversation';
    document.getElementById('talk-finish').classList.toggle('hidden', !isTalking);
    document.getElementById('talk-finish').disabled = Boolean(talkPending);
    document.getElementById('talk-composer').classList.toggle('hidden', !isTalking);
    renderTalkComposer();
    renderTalkQuestions();

    if (!talk) renderTalkLobby();
    else if (isTalking) renderTalkMessages(isScrolling);
    else renderTalkReview();
}

function setTalkContent(html) {
    document.getElementById('talk-content').innerHTML = html;
}

function renderTalkLobby() {
    if (talkPending) {
        setTalkContent('<div class="screen-center"><div class="loader"></div><p class="muted">Your partner is coming…</p></div>');
        return;
    }
    setTalkContent(`
        <p class="talk-intro">Choose a situation. Your partner speaks Greek of level ${escapeHtml(state.level)}, you answer by voice or in writing.</p>
        <div class="talk-topics">
            ${Object.entries(talkData.topics).map(([name, title]) => `
                <button class="card" data-topic="${escapeHtml(name)}"><span>${TALK_ART[name] || '💬'}</span>${escapeHtml(title)}</button>
            `).join('')}
        </div>
        <form id="talk-topic-form" class="talk-own-topic">
            <input id="talk-topic" class="input" maxlength="200" placeholder="Or your own situation" aria-label="Your own situation" autocomplete="off">
            <button class="btn btn-primary">Start</button>
        </form>
        <div class="chips">
            <label class="chip"><input type="checkbox" data-option="sound" ${talkOptions.sound ? 'checked' : ''}><span>Read lines aloud</span></label>
            <label class="chip"><input type="checkbox" data-option="hideText" ${talkOptions.hideText ? 'checked' : ''}><span>Hide the text, listen first</span></label>
            ${canRecordTalk() ? `<label class="chip"><input type="checkbox" data-option="directVoice" ${talkOptions.directVoice ? 'checked' : ''}><span>Pronunciation hints</span></label>` : ''}
        </div>
        ${canRecordTalk() ? '<p class="hint talk-hint">With pronunciation hints your voice goes straight to the partner. Without them you check the recognized text first.</p>' : ''}
    `);
}

function renderTalkWords(text) {
    return text.split(/\s+/).map(part => {
        const word = part.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{M}\p{N}]+$/gu, '');
        return word ? `<span class="talk-word" data-word="${escapeHtml(word)}">${escapeHtml(part)}</span>` : escapeHtml(part);
    }).join(' ');
}

function renderTalkAskButton(line) {
    const count = line.questions?.length;
    return `<button class="link-btn" data-ask="${line.id}">${count ? `Questions · ${count}` : 'Ask about it'}</button>`;
}

function renderTalkRemarks({ correction, pronunciation }) {
    return `
            ${correction ? `
                <div class="talk-correction">
                    <div class="greek" lang="el">${escapeHtml(correction.greek)}</div>
                    ${correction.note ? `<div>${escapeHtml(correction.note)}</div>` : ''}
                </div>
            ` : ''}
            ${pronunciation ? `
                <div class="talk-correction talk-pronunciation"><b>${icon('mic')}Pronunciation</b><div>${escapeHtml(pronunciation)}</div></div>
            ` : ''}
    `;
}

function renderTalkLine(line, canSayAgain) {
    if (line.role === 'user') {
        const canAsk = line.correction || line.pronunciation;
        return `
            <div class="bubble bubble-user" lang="el">${escapeHtml(line.greek)}</div>
            ${renderTalkRemarks(line)}
            ${canAsk || canSayAgain ? `
                <div class="talk-again">
                    ${canAsk ? renderTalkAskButton(line) : ''}
                    ${canSayAgain ? '<button class="link-btn" data-again>Say again</button>' : ''}
                </div>
            ` : ''}
        `;
    }
    const isHidden = talkOptions.hideText && !talkShown.has(`text:${line.id}`);
    const hasTranslation = talkShown.has(`translation:${line.id}`);
    return `
        <div class="bubble">
            ${isHidden ? '' : `<div class="greek" lang="el">${renderTalkWords(line.greek)}</div>`}
            ${hasTranslation ? `<div class="bubble-translation">${escapeHtml(line.translation)}</div>` : ''}
            <div class="bubble-actions">
                <button class="icon-btn" data-play="${line.id}" aria-label="Listen">${icon('sound')}</button>
                ${isHidden ? `<button class="link-btn" data-show="text:${line.id}">Show text</button>` : ''}
                ${!isHidden && !hasTranslation && line.translation ? `<button class="link-btn" data-show="translation:${line.id}">Translate</button>` : ''}
            </div>
        </div>
    `;
}

function renderTalkMessages(isScrolling = true) {
    const { messages } = talkData.talk;
    const lastAnswer = messages.at(-2);
    setTalkContent(`
        <div class="talk-messages">
            ${messages.map(x => renderTalkLine(x, x === lastAnswer && x.is_voice && !talkPending)).join('')}
            ${talkPending?.text ? `<div class="bubble bubble-user" lang="el">${escapeHtml(talkPending.text)}</div>` : ''}
            ${talkPending?.isVoice ? `<div class="bubble bubble-user talk-voice">${icon('mic')}Voice message</div>` : ''}
            ${getUnsentTalkVoice() && !talkPending ? `
                <div class="bubble bubble-user talk-voice">${icon('mic')}Not sent</div>
                <div class="talk-again">
                    <button class="link-btn" data-resend>Send again</button>
                    <button class="link-btn" data-discard>Delete</button>
                </div>
            ` : ''}
            ${talkPending && !talkPending.question ? TALK_TYPING : ''}
        </div>
        ${messages.length === 1 && !talkPending ? `<p class="hint">Tap a word to see what it means. If you are stuck, write in ${escapeHtml(getLanguageName())}: you’ll see how to say it in Greek.</p>` : ''}
    `);
    if (isScrolling) window.scrollTo(0, document.documentElement.scrollHeight);
}

function renderTalkReview() {
    const { messages, review } = talkData.talk;
    const answers = messages.filter(x => x.role === 'user');
    const mistakes = answers.filter(x => x.correction);
    setTalkContent(`
        <div class="stack">
            <div class="card">
                <div class="card-title">${answers.length - mistakes.length} of ${answers.length} answers without mistakes</div>
                ${review.summary ? `<p class="talk-summary">${escapeHtml(review.summary)}</p>` : ''}
            </div>
            ${mistakes.length ? `
                <h2 class="talk-heading">Corrections</h2>
                <div class="rows">${mistakes.map(line => `
                    <div class="row">
                        <div class="row-main">
                            <div class="talk-wrong" lang="el">${escapeHtml(line.greek)}</div>
                            <div class="row-greek" lang="el">${escapeHtml(line.correction.greek)}</div>
                            ${line.correction.note ? `<div class="row-meta">${escapeHtml(line.correction.note)}</div>` : ''}
                            <div class="talk-row-ask">${renderTalkAskButton(line)}</div>
                        </div>
                        ${speakButton(line.correction.greek, 'greek')}
                    </div>
                `).join('')}</div>
            ` : ''}
            ${review.words.length ? `
                <h2 class="talk-heading">New words</h2>
                <div class="rows">${review.words.map((word, number) => `
                    <div class="row">
                        <div class="row-main">
                            <div class="row-greek" lang="el">${escapeHtml(word.greek)}</div>
                            <div class="row-russian">${escapeHtml(word.translation)}</div>
                        </div>
                        ${speakButton(word.greek, 'greek')}
                        ${word.is_added
                            ? `<span class="talk-added">${icon('check')}Added</span>`
                            : `<button class="btn btn-soft btn-small" data-add="${number}" ${talkPending ? 'disabled' : ''}>${icon('plus')}Learn</button>`}
                    </div>
                `).join('')}</div>
            ` : ''}
            <button class="btn btn-primary btn-wide" onclick="playTalk('close')" ${talkPending ? 'disabled' : ''}>New conversation</button>
        </div>
    `);
}

function renderTalkComposer() {
    const input = document.getElementById('talk-input');
    const isRecording = talkRecording?.recorder?.state === 'recording';
    const isBusy = Boolean(talkPending) || Boolean(talkRecording && !isRecording);
    const mic = document.getElementById('talk-mic');
    mic.classList.toggle('hidden', !canRecordTalk());
    mic.classList.toggle('recording', isRecording);
    mic.classList.toggle('loading', Boolean(talkRecording && !isRecording));
    mic.disabled = isBusy;
    mic.setAttribute('aria-label', isRecording ? 'Stop recording' : 'Answer by voice');
    document.getElementById('talk-send').disabled = isBusy || isRecording || !input.value.trim();
    input.readOnly = Boolean(talkRecording);
    input.placeholder = isRecording ? 'Listening…' : talkRecording?.recorder ? 'Recognizing…' : talkRecording ? 'Starting…' : 'Your answer';
    input.maxLength = talkData?.max_text || 500;
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight + 2, 130)}px`;
}

// ========== Questions about corrections ==========

function openTalkQuestions(lineId) {
    if (talkRecording) return;  // The sheet would cover the microphone
    if (talkAskId !== lineId) document.getElementById('talk-ask-input').value = '';
    talkAskId = lineId;
    openModal('talk-ask-modal');
    renderTalkQuestions();
}

function renderTalkQuestions() {
    const line = talkData?.talk?.messages.find(x => x.id === talkAskId);
    if (!line) return;
    const content = document.getElementById('talk-ask-content');
    const { question } = talkPending || {};
    content.innerHTML = `
        <div class="talk-messages">
            <div class="bubble bubble-user" lang="el">${escapeHtml(line.greek)}</div>
            ${renderTalkRemarks(line)}
            ${(line.questions || []).map(x => `
                <div class="bubble bubble-user talk-question">${escapeHtml(x.question)}</div>
                <div class="bubble talk-reply">${escapeHtml(x.answer)}</div>
            `).join('')}
            ${question ? `<div class="bubble bubble-user talk-question">${escapeHtml(question)}</div>${TALK_TYPING}` : ''}
        </div>
    `;
    content.scrollTop = content.scrollHeight;
    renderTalkAskForm();
}

function renderTalkAskForm() {
    const input = document.getElementById('talk-ask-input');
    document.getElementById('talk-ask-send').disabled = Boolean(talkPending) || !input.value.trim();
    input.maxLength = talkData?.max_text || 500;
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight + 2, 130)}px`;
}

async function sendTalkQuestion() {
    const input = document.getElementById('talk-ask-input');
    const text = input.value.trim();
    const lineId = talkAskId;
    if (!text || talkPending) return;
    input.value = '';
    const isDone = await playTalk('ask', { message_id: lineId, text }, { question: text });
    // The question isn't lost when there is no answer
    if (isDone === false && talkAskId === lineId && !input.value) input.value = text;
    renderTalkAskForm();
}

// ========== Actions ==========

async function startTalk(topic) {
    if (!topic) return;
    unlockTalkPlayer();
    talkShown = new Set();
    const isDone = await playTalk('start', { topic });
    if (isDone) playLastTalkLine();
    const input = document.getElementById('talk-topic');
    if (isDone === false && input && !talkData.topics[topic]) input.value = topic;
}

async function sendTalkAnswer() {
    const input = document.getElementById('talk-input');
    const text = input.value.trim();
    if (!text || talkPending || talkRecording) return;
    unlockTalkPlayer();
    input.value = '';
    const isDone = await playTalk('say', { text }, { text });
    if (isDone) {
        playLastTalkLine();
    } else if (isDone === false && !input.value) {
        input.value = text;
        renderTalkComposer();
    }
}

function getUnsentTalkVoice() {
    return talkUnsent && talkUnsent.talkId === talkData?.talk?.id ? talkUnsent.blob : null;
}

async function sendTalkVoice(blob) {
    if (!blob || talkPending || talkRecording) return;
    const talkId = talkData.talk.id;
    talkUnsent = null;
    const isDone = await playTalk('say-audio', blob, { isVoice: true });
    if (isDone) {
        playLastTalkLine();
    } else if (isDone === false) {
        talkUnsent = { talkId, blob };
        renderTalk();
    }
}

async function sayTalkAgain() {
    talkPlayer.pause();
    if (await playTalk('undo') && isScreenActive('talk-screen')) toggleTalkRecording();
}

async function finishTalk() {
    talkPlayer.pause();
    stopTalkRecording(true);
    if (await playTalk('finish')) {
        document.getElementById('talk-input').value = '';
        window.scrollTo(0, 0);
    }
}

// ========== Voice of the partner ==========

// Browsers allow a sound only after a tap, and the line comes later than the tap. The same player stays allowed
function unlockTalkPlayer() {
    if (!talkOptions.sound) return;
    talkPlayer.src = TALK_SILENCE;
    talkPlayer.play().catch(() => {});
}

function playLastTalkLine() {
    const line = talkData.talk?.messages.at(-1);
    if (line && talkOptions.sound && isScreenActive('talk-screen')) playTalkLine(line.id, true);
}

async function playTalkLine(lineId, isAutomatic = false) {
    const line = talkData.talk?.messages.find(x => x.id === lineId);
    if (!line) return;
    const getButton = () => document.querySelector(`[data-play="${lineId}"]`);
    let objectUrl = null;
    getButton()?.classList.add('loading');
    try {
        const result = await speakText(line.greek, 'greek');
        // The user has left, speaks already or listens to another line
        if (!isScreenActive('talk-screen') || talkRecording || talkData.talk?.phase !== 'talk') return;
        if (isAutomatic && talkData.talk.messages.at(-1)?.id !== lineId) return;
        if (result.type === 'blob') objectUrl = URL.createObjectURL(result.data);
        talkPlayer.onended = () => objectUrl && URL.revokeObjectURL(objectUrl);
        talkPlayer.src = objectUrl || result.data;
        await talkPlayer.play();
    } catch (error) {
        console.error('Error playing the line:', error);
        if (error.name !== 'NotAllowedError' && error.name !== 'AbortError') {
            notify('Couldn’t play the line', { isError: true });
            // Without the sound a hidden text would be a dead end
            talkShown.add(`text:${lineId}`);
            if (!talkPending && talkData.talk?.phase === 'talk') renderTalkMessages(false);
        }
    } finally {
        getButton()?.classList.remove('loading');
    }
}

// ========== Microphone ==========

function canRecordTalk() {
    return Boolean(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);
}

async function toggleTalkRecording() {
    if (talkRecording) {
        if (talkOptions.directVoice) unlockTalkPlayer();
        stopTalkRecording();
        return;
    }
    if (talkPending) return;
    talkPlayer.pause();
    talkUnsent = null;
    if (talkData.talk?.phase === 'talk') renderTalkMessages(false);
    const recording = { chunks: [], isCancelled: false };
    talkRecording = recording;
    renderTalkComposer();
    try {
        recording.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        if (recording.isCancelled) {
            recording.stream.getTracks().forEach(track => track.stop());
            return;
        }
        const mimeType = ['audio/webm;codecs=opus', 'audio/mp4', 'audio/ogg;codecs=opus'].find(x => MediaRecorder.isTypeSupported(x));
        // Speech doesn't need more, and a minute of it stays far from the limits of servers
        recording.recorder = new MediaRecorder(recording.stream, { mimeType, audioBitsPerSecond: 32000 });
        recording.recorder.ondataavailable = (e) => recording.chunks.push(e.data);
        recording.recorder.onstop = () => recognizeTalkAnswer(recording);
        recording.recorder.start();
        recording.startedAt = Date.now();
        recording.timer = setInterval(() => {
            const seconds = Math.floor((Date.now() - recording.startedAt) / 1000);
            document.getElementById('talk-timer').textContent = `0:${String(Math.min(seconds, 59)).padStart(2, '0')}`;
            if (seconds >= TALK_MAX_RECORDING) stopTalkRecording();
        }, 250);
        document.getElementById('talk-timer').textContent = '0:00';
        tg?.HapticFeedback?.impactOccurred('light');
    } catch (error) {
        console.error('Error starting the recording:', error);
        const isActive = talkRecording === recording;
        releaseTalkRecording(recording);
        if (isActive) {
            notify(error.name === 'NotAllowedError'
                ? 'Telegram has no access to the microphone. Allow it in the settings of your phone or write the answer.'
                : 'The microphone doesn’t work here, write the answer instead', { isError: true });
        }
    }
    renderTalkComposer();
}

function stopTalkRecording(isCancelled = false) {
    const recording = talkRecording;
    if (!recording) return;
    recording.isCancelled ||= isCancelled;
    if (recording.recorder?.state === 'recording') recording.recorder.stop();
    if (recording.isCancelled) releaseTalkRecording(recording);
}

function releaseTalkRecording(recording) {
    clearInterval(recording.timer);
    recording.stream?.getTracks().forEach(track => track.stop());
    if (talkRecording === recording) talkRecording = null;
    renderTalkComposer();
}

async function recognizeTalkAnswer(recording) {
    clearInterval(recording.timer);
    recording.stream.getTracks().forEach(track => track.stop());
    if (recording.isCancelled) return;
    const blob = new Blob(recording.chunks, { type: recording.recorder.mimeType });
    if (talkOptions.directVoice) {
        releaseTalkRecording(recording);
        sendTalkVoice(blob);
        return;
    }
    renderTalkComposer();
    try {
        const { text } = await apiRequest('talk/recognize', {
            method: 'POST', body: blob, headers: { 'Content-Type': blob.type || 'application/octet-stream' }
        });
        if (recording.isCancelled) return;
        const input = document.getElementById('talk-input');
        input.value = `${input.value} ${text}`.trim().slice(0, talkData.max_text);
    } catch (error) {
        if (!recording.isCancelled) notify(error.message, { isError: true });
    } finally {
        releaseTalkRecording(recording);
    }
}

// ========== Events ==========

document.addEventListener('DOMContentLoaded', () => {
    const content = document.getElementById('talk-content');
    content.addEventListener('click', (e) => {
        const target = e.target.closest('[data-topic], [data-play], [data-show], [data-word], [data-add], [data-ask], [data-again], [data-resend], [data-discard]');
        if (!target || target.disabled) return;
        const { topic, play, show, word, add, ask } = target.dataset;
        if (topic) startTalk(topic);
        else if (play) playTalkLine(play);
        else if (word) showWordDetailsModalByText(word);
        else if (ask) openTalkQuestions(ask);
        else if ('again' in target.dataset) sayTalkAgain();
        else if ('resend' in target.dataset) {
            unlockTalkPlayer();
            sendTalkVoice(getUnsentTalkVoice());
        } else if ('discard' in target.dataset) {
            talkUnsent = null;
            renderTalkMessages(false);
        } else if (show) {
            talkShown.add(show);
            renderTalkMessages(false);
        } else if (add) playTalk('add-word', { number: Number(add) });
    });
    content.addEventListener('submit', (e) => {
        e.preventDefault();
        startTalk(document.getElementById('talk-topic').value.trim());
    });
    content.addEventListener('change', (e) => {
        if (!e.target.dataset.option) return;
        talkOptions[e.target.dataset.option] = e.target.checked;
        try {
            localStorage.setItem(TALK_STORAGE_KEY, JSON.stringify(talkOptions));
        } catch (error) {
            console.warn('Options of talks are not saved', error);
        }
    });

    const input = document.getElementById('talk-input');
    input.addEventListener('input', renderTalkComposer);
    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
            e.preventDefault();
            sendTalkAnswer();
        }
    });

    const askInput = document.getElementById('talk-ask-input');
    askInput.addEventListener('input', renderTalkAskForm);
    askInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
            e.preventDefault();
            sendTalkQuestion();
        }
    });
    document.getElementById('talk-ask-form').addEventListener('submit', (e) => {
        e.preventDefault();
        sendTalkQuestion();
    });
});
