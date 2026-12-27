// The network uses mono PCM16 at 24 kHz, the device has its own rate
const NET_RATE = 24000;
const CHUNK = 960;            // 40 ms
const PREBUFFER = 0.12;       // seconds collected before playing, hides uneven delivery
const MAX_WAIT = 0.25;        // a short tail is played even if it is less than the prebuffer
const MAX_DELAY = 0.6;        // silence is skipped above it, so the delay doesn't stay after a bad connection
const SILENCE = 0.004;

// Models take any noise for speech and stop talking, so only the voice is sent and the rest is replaced with silence.
// While the model speaks the voice has to be louder and longer: it may be the echo of the model itself
const GATE = {
    listening: { minLevel: 0.003, ratio: 2.5, voiced: 3, of: 5 },
    speaking: { minLevel: 0.012, ratio: 4, voiced: 6, of: 9 }
};
const ECHO = 0.12;            // the part of the played sound which may return to the microphone
const NOISE_WINDOW = 75;      // chunks, the quietest one of them is the noise: speech always has pauses
const PREROLL = 25;           // chunks sent when the gate opens, otherwise the first word would be cut
const HOLD = 18;              // chunks sent after the last voiced one, the server may ask for another number
const ECHO_TAIL = 8;          // chunks after the end of playing

class NoiseGate {
    constructor() {
        this.levels = [];
        this.voiced = [];
        this.recent = [];
        this.hold = 0;
        this.maxHold = HOLD;
        this.low = 0;
        this.outputs = new Array(ECHO_TAIL).fill(0);
    }

    // Low rumble is loud, but it is not a voice
    getLevel(chunk) {
        let sum = 0;
        for (const value of chunk) {
            const sample = value / 32768;
            this.low += (sample - this.low) * 0.05;
            sum += (sample - this.low) ** 2;
        }
        return Math.sqrt(sum / chunk.length);
    }

    // Returns chunks to send: silence, the chunk itself or the beginning of the phrase
    process(chunk, output, blocked) {
        const level = this.getLevel(chunk);
        this.outputs.push(output);
        this.outputs.shift();
        this.levels.push(level);
        if (this.levels.length > NOISE_WINDOW) this.levels.shift();
        const echo = Math.max(...this.outputs);
        const mode = echo > 0 ? GATE.speaking : GATE.listening;
        const threshold = Math.max(mode.minLevel, Math.min(...this.levels) * mode.ratio, echo * ECHO);

        const isVoiced = level > threshold;
        this.voiced.push(isVoiced);
        if (this.voiced.length > GATE.speaking.of) this.voiced.shift();
        if (blocked && echo > 0) {
            this.hold = 0;
            this.voiced = [];
            this.recent = [];
            return [new Int16Array(chunk.length)];
        }
        if (this.hold > 0) {
            this.hold = isVoiced ? this.maxHold : this.hold - 1;
            return [chunk];
        }
        this.recent.push(chunk);
        if (this.recent.length > PREROLL) this.recent.shift();
        if (isVoiced && this.voiced.slice(-mode.of).filter(Boolean).length >= mode.voiced) {
            this.hold = this.maxHold;
            const phrase = this.recent;
            this.recent = [];
            return phrase;
        }
        return [new Int16Array(chunk.length)];
    }
}

class CallProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        this.chunk = new Int16Array(CHUNK);
        this.filled = 0;
        this.inStep = sampleRate / NET_RATE;
        this.need = this.inStep;
        this.sum = 0;

        this.gate = new NoiseGate();
        this.isAhead = false;     // the model sends sound faster than it is played, then a long queue is not a delay
        this.blocked = false;     // don't listen while the model speaks
        this.played = 0;          // the sum of squares since the last chunk
        this.playedCount = 0;
        this.paused = false;      // the user has started to speak, maybe the model has to stop
        this.clear();

        this.levels = { input: 0, output: 0 };
        this.frames = 0;
        this.port.onmessage = ({ data }) => {
            if (data === 'clear') {
                this.paused = false;
                this.clear();
            } else if ('paused' in data) this.paused = data.paused;
            else if ('hold' in data) this.gate.maxHold = data.hold;
            else if ('blocked' in data) this.blocked = data.blocked;
            else if ('ahead' in data) this.isAhead = data.ahead;
            else this.enqueue(new Int16Array(data));
        };
    }

    clear() {
        this.queue = [];
        this.queued = 0;
        this.position = 0;
        this.playing = false;
        this.waited = 0;
    }

    enqueue(pcm) {
        if (!pcm.length) return;
        const samples = new Float32Array(pcm.length);
        let peak = 0;
        for (let i = 0; i < pcm.length; i++) {
            samples[i] = pcm[i] / 32768;
            peak = Math.max(peak, Math.abs(samples[i]));
        }
        if (peak < SILENCE && this.queued > MAX_DELAY * NET_RATE && !this.isAhead) return;
        this.queue.push(samples);
        this.queued += samples.length;
    }

    // Every output sample is the average of the input it covers, it works for any ratio of the rates
    capture(input) {
        for (const sample of input) {
            let rest = 1;
            while (this.need <= rest) {
                this.push((this.sum + sample * this.need) / this.inStep);
                rest -= this.need;
                this.sum = 0;
                this.need = this.inStep;
            }
            this.sum += sample * rest;
            this.need -= rest;
        }
    }

    push(sample) {
        this.chunk[this.filled++] = Math.max(-1, Math.min(1, sample)) * 32767;
        if (this.filled === CHUNK) {
            const output = this.playedCount ? Math.sqrt(this.played / this.playedCount) + 1e-6 : 0;
            this.played = 0;
            this.playedCount = 0;
            for (const chunk of this.gate.process(this.chunk, output, this.blocked)) {
                for (const value of chunk) this.levels.input = Math.max(this.levels.input, Math.abs(value) / 32768);
                this.port.postMessage({ audio: chunk.buffer }, [chunk.buffer]);
            }
            this.chunk = new Int16Array(CHUNK);
            this.filled = 0;
        }
    }

    play(output) {
        if (this.paused) return;
        if (!this.playing) {
            if (!this.queued) return;
            this.waited += output.length / sampleRate;
            if (this.queued < PREBUFFER * NET_RATE && this.waited < MAX_WAIT) return;
            this.playing = true;
        }
        const step = NET_RATE / sampleRate;
        for (let i = 0; i < output.length; i++) {
            while (this.queue.length && this.position >= this.queue[0].length) {
                this.position -= this.queue[0].length;
                this.queued -= this.queue.shift().length;
            }
            if (!this.queue.length) {
                this.clear();
                return;
            }
            const index = Math.floor(this.position);
            const current = this.queue[0][index];
            const next = index + 1 < this.queue[0].length ? this.queue[0][index + 1] : this.queue[1]?.[0] ?? current;
            output[i] = current + (next - current) * (this.position - index);
            this.levels.output = Math.max(this.levels.output, Math.abs(output[i]));
            this.position += step;
            this.played += output[i] ** 2;
            this.playedCount++;
        }
    }

    process(inputs, outputs) {
        const output = outputs[0];
        // Without an input the server would think that the page is lost
        this.capture(inputs[0][0] || new Float32Array(output[0].length));
        this.play(output[0]);
        for (let i = 1; i < output.length; i++) output[i].set(output[0]);

        this.frames += output[0].length;
        if (this.frames > sampleRate / 20) {
            this.port.postMessage({ levels: this.levels });
            this.levels = { input: 0, output: 0 };
            this.frames = 0;
        }
        return true;
    }
}

registerProcessor('call', CallProcessor);
