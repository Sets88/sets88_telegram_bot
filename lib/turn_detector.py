"""Has the user finished the phrase or only paused? Smart Turn listens to the sound itself, no transcript is needed

The model (BSD-2, https://github.com/pipecat-ai/smart-turn) takes the last 8 seconds of the phrase as a mel spectrogram
of Whisper, which is computed here: transformers would be too heavy just for it.
"""
import asyncio
import functools
import os
from typing import Any

import numpy as np

from logger import logger


MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'smart-turn-v3.2-cpu.onnx'))
RATE = 16000
SECONDS = 8
FFT = 400
HOP = 160
MELS = 80


def resample(pcm: bytes) -> np.ndarray:
    """PCM16 24 kHz -> floats 16 kHz"""
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
    if not samples.size:
        return samples
    # Twice more samples, a filter which leaves only what fits into 16 kHz, then every third one
    doubled = np.zeros(samples.size * 2, dtype=np.float32)
    doubled[::2] = samples
    taps = np.arange(-30, 31)
    kernel = np.sinc(taps / 3) * np.hamming(taps.size) * 2 / 3
    return np.convolve(doubled, kernel.astype(np.float32), 'same')[::3]


@functools.cache
def _get_filters() -> np.ndarray:
    """Slaney mel scale: linear up to 1 kHz, logarithmic above it"""
    step = np.log(6.4) / 27
    top = 15 + np.log(RATE / 2 / 1000) / step
    mels = np.linspace(0, top, MELS + 2)
    points = np.where(mels < 15, mels * 200 / 3, 1000 * np.exp(step * (mels - 15)))
    bins = np.linspace(0, RATE / 2, FFT // 2 + 1)[:, None]
    widths = np.diff(points)
    filters = np.maximum(0, np.minimum((bins - points[:-2]) / widths[:-1], (points[2:] - bins) / widths[1:]))
    return filters * 2 / (points[2:] - points[:-2])


def get_features(samples: np.ndarray) -> np.ndarray:
    length = RATE * SECONDS
    samples = samples[-length:]
    samples = np.pad(samples, (length - samples.size, 0)).astype(np.float64)
    samples = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
    samples = np.pad(samples, FFT // 2, mode='reflect')
    frames = np.lib.stride_tricks.sliding_window_view(samples, FFT)[::HOP][:-1]
    window = np.hanning(FFT + 1)[:-1]
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    logs = np.log10(np.maximum(power @ _get_filters(), 1e-10))
    logs = (np.maximum(logs, logs.max() - 8) + 4) / 4
    return logs.T[None].astype(np.float32)


@functools.cache
def _get_session() -> Any | None:
    """None when the model can't be used, calls work without it then, only wait longer"""
    try:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 2
        return onnxruntime.InferenceSession(MODEL_PATH, options, providers=['CPUExecutionProvider'])
    except Exception as exc:
        logger.error(f'Smart Turn is not available: {type(exc).__name__}: {exc}')
        return None


def _predict(pcm: bytes) -> float | None:
    session = _get_session()
    if not session:
        return None
    # The rest would be cut anyway
    features = get_features(resample(pcm[-24000 * 2 * (SECONDS + 1):]))
    return float(session.run(None, {'input_features': features})[0].flatten()[0])


async def get_turn_end_probability(pcm: bytes) -> float | None:
    """`pcm` is the whole phrase, PCM16 24 kHz, with a bit of silence at the end"""
    try:
        return await asyncio.to_thread(_predict, pcm)
    except Exception as exc:
        logger.warning(f'Smart Turn has failed: {type(exc).__name__}: {exc}')
        return None
