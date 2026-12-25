const tg = window.Telegram?.WebApp;
const MAX_UNSENT = 192000; // 4 seconds of audio
const PING_INTERVAL = 5000;
const PHOTO_SIZE = 1280;
const CHOICE_KEY = 'callOptions';

const el = id => document.getElementById(id);
let call = null;
let models = [];
let choice = {}; // model and the voice of every model

function setStatus(text) {
    el('status').textContent = text;
}

function formatTime(seconds) {
    return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
}

function addCaption(speaker, text) {
    const captions = el('captions');
    let line = captions.lastElementChild;
    if (line?.className !== speaker) {
        if (!text.trim()) return;
        line = document.createElement('p');
        line.className = speaker;
        captions.append(line);
    }
    line.textContent += text;
    captions.scrollTop = captions.scrollHeight;
}

function saveChoice() {
    choice.model = el('model').value;
    choice[choice.model] = el('voice').value;
    try { localStorage.setItem(CHOICE_KEY, JSON.stringify(choice)); } catch { /* not important */ }
}

function showVoices() {
    const model = models.find(x => x.id === el('model').value);
    const voices = Object.entries(model.voices);
    el('voice').replaceChildren(...voices.map(([name, about]) => new Option(`${name} · ${about}`, name)));
    if (choice[model.id] in model.voices) el('voice').value = choice[model.id];
}

async function loadModels() {
    try { choice = JSON.parse(localStorage.getItem(CHOICE_KEY)) || {}; } catch { /* the defaults are used */ }
    el('noisy').checked = Boolean(choice.noisy);
    try {
        models = await (await fetch('api/models')).json();
        el('model').replaceChildren(...models.map(x => new Option(x.title + (x.photos ? ' · sees photos' : ''), x.id)));
        if (models.some(x => x.id === choice.model)) el('model').value = choice.model;
        showVoices();
    } catch (error) {
        console.error(error);
        el('options').hidden = true; // the server uses its defaults
    }
}

async function keepScreenOn(current) {
    try {
        const lock = await navigator.wakeLock?.request('screen');
        if (call === current) current.lock = lock;
        else lock?.release();
    } catch { /* it is only a convenience */ }
}

async function startCall() {
    const current = { muted: false };
    call = current;
    el('captions').textContent = '';
    el('timer').textContent = '';
    document.body.classList.add('active');
    el('call').textContent = 'End';
    setStatus('Connecting…');
    tg?.enableClosingConfirmation?.();

    try {
        // Safari allows sound only if the context is created right in the handler of the click
        const context = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' });
        current.context = context;
        context.resume();
        // Gain control makes the noise as loud as the voice in pauses
        const microphone = navigator.mediaDevices.getUserMedia({
            audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false, channelCount: 1 }
        });
        microphone.then(stream => {
            current.stream = stream;
            if (call !== current) stream.getTracks().forEach(x => x.stop());
        }, () => {});
        await Promise.all([microphone, context.audioWorklet.addModule('worklet.js?a=2')]);
        if (call !== current) return;

        const node = new AudioWorkletNode(context, 'call', { outputChannelCount: [1] });
        context.createMediaStreamSource(current.stream).connect(node);
        node.connect(context.destination);
        node.port.onmessage = ({ data }) => {
            if (data.levels) showLevel(current, data.levels);
            else if (current.socket?.readyState === WebSocket.OPEN && current.socket.bufferedAmount < MAX_UNSENT) {
                if (current.authorized) current.socket.send(data.audio);
            }
        };
        current.node = node;
        applyNoisy();
        connect(current, node);
        keepScreenOn(current);
    } catch (error) {
        console.error(error);
        if (call !== current) return;
        endCall(error.name === 'NotAllowedError'
            ? 'Allow access to the microphone and call again' : 'Could not start the call on this device');
    }
}

function connect(current, node) {
    const socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/call/api/ws`);
    current.socket = socket;
    socket.binaryType = 'arraybuffer';
    socket.onopen = () => {
        socket.send(JSON.stringify({ init_data: tg?.initData || '', model: el('model').value, voice: el('voice').value }));
        current.authorized = true;
        // The microphone may stop while the camera is open
        current.ping = setInterval(() => socket.send('{}'), PING_INTERVAL);
    };
    socket.onmessage = ({ data }) => {
        if (call !== current) return;
        if (data instanceof ArrayBuffer) {
            if (!current.skipping) node.port.postMessage(data, [data]);
            return;
        }
        const event = JSON.parse(data);
        if (event.type === 'started') onStarted(current, event);
        else if (event.type === 'interrupted') node.port.postMessage('clear');
        else if (event.type === 'answer') current.skipping = false;
        else if (event.type === 'transcript') addCaption(event.speaker, event.text);
        else if (event.type === 'working') {
            current.working = event.active;
            showState(current);
        } else if (event.type === 'ended') endCall(event.reason || 'The call is over');
    };
    socket.onclose = () => {
        if (call === current) endCall('The connection is lost');
    };
}

function onStarted(current, { limit, photos }) {
    current.started = true;
    const start = Date.now();
    const tick = () => {
        el('timer').textContent = `${formatTime((Date.now() - start) / 1000)} / ${formatTime(limit)}`;
    };
    tick();
    current.timer = setInterval(tick, 1000);
    el('mute').hidden = false;
    el('photo').hidden = !photos;
    showState(current);
    tg?.HapticFeedback?.notificationOccurred?.('success');
}

function showState(current) {
    if (!current.started) return;
    setStatus(current.working ? 'Looking it up…' : current.muted ? 'The microphone is off'
        : el('noisy').checked ? 'Speak, tap the circle to interrupt' : 'Speak, you can interrupt');
}

function showLevel(current, { input, output }) {
    if (call !== current) return;
    const level = Math.min(1, Math.max(output, current.muted ? 0 : input * .6) * 1.6);
    el('orb').style.setProperty('--level', (1 + level * .45).toFixed(3));
}

// The voice of other people can't be told from the voice of the user, so listening is off while the model speaks
function applyNoisy() {
    call?.node?.port.postMessage({ blocked: el('noisy').checked });
}

function interrupt() {
    if (!call?.started) return;
    const current = call;
    current.node.port.postMessage('clear');
    // The rest of the answer is still coming, the model stops when it hears the user
    current.skipping = true;
    clearTimeout(current.skipTimer);
    current.skipTimer = setTimeout(() => { current.skipping = false; }, 8000);
    setStatus('Go ahead');
}

function toggleMute() {
    if (!call?.stream) return;
    call.muted = !call.muted;
    // A disabled track gives silence, the model needs a continuous stream
    call.stream.getAudioTracks().forEach(x => { x.enabled = !call.muted; });
    el('mute').textContent = call.muted ? 'Unmute' : 'Mute';
    el('mute').setAttribute('aria-pressed', call.muted);
    document.body.classList.toggle('muted', call.muted);
    showState(call);
}

async function sendPhoto(file) {
    const current = call;
    if (!file || !current?.started) return;
    const url = URL.createObjectURL(file);
    try {
        const image = new Image();
        image.src = url;
        await image.decode();
        const scale = Math.min(1, PHOTO_SIZE / Math.max(image.naturalWidth, image.naturalHeight));
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(image.naturalWidth * scale);
        canvas.height = Math.round(image.naturalHeight * scale);
        const context = canvas.getContext('2d');
        context.fillStyle = '#fff'; // JPEG has no transparency
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.drawImage(image, 0, 0, canvas.width, canvas.height);
        if (call !== current || current.socket.readyState !== WebSocket.OPEN) return;
        current.socket.send(JSON.stringify({ photo: canvas.toDataURL('image/jpeg', .85) }));

        const line = document.createElement('p');
        line.className = 'user photo';
        image.alt = 'Sent photo';
        line.append(image);
        el('captions').append(line);
        el('captions').scrollTop = el('captions').scrollHeight;
        setStatus('The photo is sent, ask about it');
    } catch (error) {
        console.error(error);
        URL.revokeObjectURL(url);
        if (call === current) setStatus('Could not read the photo');
    }
}

function endCall(reason) {
    const ended = call;
    call = null;
    if (!ended) return;
    clearInterval(ended.timer);
    clearInterval(ended.ping);
    ended.socket?.close();
    ended.stream?.getTracks().forEach(x => x.stop());
    ended.context?.close();
    ended.lock?.release();
    document.body.classList.remove('active', 'muted');
    el('orb').style.removeProperty('--level');
    el('mute').hidden = true;
    el('photo').hidden = true;
    el('mute').textContent = 'Mute';
    el('mute').setAttribute('aria-pressed', false);
    el('call').textContent = 'Call again';
    setStatus(reason);
    tg?.disableClosingConfirmation?.();
}

el('call').addEventListener('click', () => (call ? endCall('The call is over') : startCall()));
el('mute').addEventListener('click', toggleMute);
el('photo').querySelector('input').addEventListener('change', event => {
    sendPhoto(event.target.files[0]);
    event.target.value = ''; // the same photo may be sent again
    call?.context?.resume();
});
el('orb').addEventListener('click', interrupt);
el('noisy').addEventListener('change', () => {
    choice.noisy = el('noisy').checked;
    saveChoice();
    applyNoisy();
    if (call) showState(call);
});
el('model').addEventListener('change', () => { showVoices(); saveChoice(); });
el('voice').addEventListener('change', saveChoice);
window.addEventListener('pagehide', () => endCall('The call is over'));
document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible' || !call) return;
    call.context?.resume();
    keepScreenOn(call);
});

loadModels();
tg?.ready();
tg?.expand();
tg?.disableVerticalSwipes?.();
if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
    el('call').disabled = true;
    setStatus('Calls are not supported on this device');
}
