// The network uses mono PCM16 at 24 kHz, the device has its own rate
const NET_RATE = 24000;
const CHUNK = 960;            // 40 ms
const PREBUFFER = 0.12;       // seconds collected before playing, hides uneven delivery
const MAX_WAIT = 0.25;        // a short tail is played even if it is less than the prebuffer
const MAX_DELAY = 0.6;        // silence is skipped above it, so the delay doesn't stay after a bad connection
const SILENCE = 0.004;

class CallProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        this.chunk = new Int16Array(CHUNK);
        this.filled = 0;
        this.inStep = sampleRate / NET_RATE;
        this.need = this.inStep;
        this.sum = 0;

        this.queue = [];
        this.queued = 0;
        this.position = 0;
        this.playing = false;
        this.waited = 0;

        this.levels = { input: 0, output: 0 };
        this.frames = 0;
        this.port.onmessage = ({ data }) => {
            if (data === 'clear') this.clear();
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
        if (peak < SILENCE && this.queued > MAX_DELAY * NET_RATE) return;
        this.queue.push(samples);
        this.queued += samples.length;
    }

    // Every output sample is the average of the input it covers, it works for any ratio of the rates
    capture(input) {
        for (const sample of input) {
            this.levels.input = Math.max(this.levels.input, Math.abs(sample));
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
            this.port.postMessage({ audio: this.chunk.buffer }, [this.chunk.buffer]);
            this.chunk = new Int16Array(CHUNK);
            this.filled = 0;
        }
    }

    play(output) {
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
