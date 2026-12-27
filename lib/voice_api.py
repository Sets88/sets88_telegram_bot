"""Speech services for calls: recognition, voices and Jev, which judges whose turn it is to speak

The sound everywhere is mono PCM16 24 kHz. Models of OpenRouter are fast, Replicate gives the sound of a phrase only as a whole.
"""
import asyncio
import base64
import io
import re
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncGenerator, Callable

import aiohttp

import config
from lib.audio import convert_to_pcm
from lib.speech_models import OPENROUTER_URL, SPEECH_MODELS, make_call_speech, transcribe_blocking
from logger import logger


JUDGE_MODEL = '~typesafe/jev-latest'
RATE = 24000
STT_TIMEOUT = 15
JUDGE_TIMEOUT = 2
TTS_TIMEOUT = 30
REPLICATE_TIMEOUT = 60
# Its own threads: slow answers of Replicate must not stop the rest of the bot
REPLICATE_THREADS = ThreadPoolExecutor(16, 'call-replicate')

NOTES = (
    'It is a voice call of a person with an AI assistant. You see only a text of a speech recognizer, not the sound: '
    'its punctuation is guessed and proves nothing, fillers and repeated words are normal.'
)
QUESTIONS: dict[str, dict[str, Any]] = {
    'is_complete': {
        'type': 'noul',
        'instructions': 'Has the user finished what they wanted to say and now expects the assistant to respond? '
            'A short direct answer to a question of the assistant is complete.',
        'criteria': {
            'true': 'A complete thought, question, request or answer; nothing signals that more is coming.',
            'false': 'Still going: mid-sentence, trailing off, ended on a connector or a lead-in, or gave only a part.'
        }
    },
    'is_interruption': {
        'type': 'noul',
        'instructions': 'The assistant was speaking (assistant_current_speech) when the user said user_speech. '
            'Does the user want to take the floor, so that the assistant has to stop?',
        'criteria': {
            'true': 'Asks to stop or wait, objects, asks something, says something new or answers a question of the assistant.',
            'false': 'Only reacts while listening, like "uh-huh", "yeah", "I see", laughs, or it is an echo of the assistant.'
        }
    }
}


class VoiceError(Exception):
    pass


def make_wav(pcm: bytes) -> bytes:
    file = io.BytesIO()
    with wave.open(file, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(pcm)
    return file.getvalue()


async def run_replicate(function: Callable[..., Any], *args: Any) -> Any:
    """A thread can't be cancelled, so on a timeout or an interruption it is told to stop and cancels the prediction"""
    stop = threading.Event()
    try:
        async with asyncio.timeout(REPLICATE_TIMEOUT):
            return await asyncio.get_running_loop().run_in_executor(REPLICATE_THREADS, lambda: function(*args, stop=stop))
    finally:
        stop.set()


class VoiceApi:
    def __init__(self, session: aiohttp.ClientSession, voice_model: str, recognition_model: str, language: str | None = None) -> None:
        """Names of the models are from SPEECH_MODELS"""
        self.session = session
        self.voice_model = voice_model
        self.recognition_model = recognition_model
        self.language = language

    def _post(self, path: str, data: dict[str, Any], timeout: float) -> Any:
        return self.session.post(
            f'{OPENROUTER_URL}/{path}', json=data, timeout=aiohttp.ClientTimeout(total=timeout),
            headers={'Authorization': f'Bearer {config.OPENROUTER_API_KEY}'}
        )

    async def _ask(self, path: str, data: dict[str, Any], timeout: float) -> dict[str, Any]:
        async with self._post(path, data, timeout) as response:
            if response.status != 200:
                raise VoiceError(f'{path} {response.status}: {(await response.text())[:300]}')
            return await response.json()

    async def recognize(self, pcm: bytes) -> str:
        """An empty string if there is no speech"""
        model = SPEECH_MODELS[self.recognition_model]
        sound = make_wav(pcm)
        if model['provider'] == 'replicate':
            file = io.BytesIO(sound)
            file.name = 'speech.wav'
            text = await run_replicate(transcribe_blocking, self.recognition_model, file)
        else:
            text = (await self._ask('audio/transcriptions', {
                'model': model['model_id'], 'input_audio': {'data': base64.b64encode(sound).decode(), 'format': 'wav'}
            }, STT_TIMEOUT)).get('text')
        # Sounds come as (laughs) or [noise]
        text = re.sub(r'\([^)]*\)|\[[^\]]*\]', ' ', str(text or ''))
        text = ' '.join(text.split())
        return text if any(x.isalnum() for x in text) else ''

    async def judge(self, text: str, last_answer: str, current_speech: str | None = None) -> dict[str, float]:
        """Probabilities by the names of the questions, empty if the judge is not available"""
        if not config.OPENROUTER_API_KEY:
            return {}
        state = {'notes': NOTES, 'assistant_last_message': last_answer[-1000:], 'user_speech': text}
        names = ['is_complete']
        if current_speech is not None:
            state['assistant_current_speech'] = current_speech[-1000:]
            names.append('is_interruption')
        try:
            answers = (await self._ask('decisions', {
                'model': JUDGE_MODEL, 'state': state, 'questions': {x: QUESTIONS[x] for x in names}
            }, JUDGE_TIMEOUT))['answers']
            return {x: float(answers[x]['noul']) for x in names}
        except (aiohttp.ClientError, TimeoutError, VoiceError, KeyError, TypeError, ValueError) as exc:
            logger.warning(f'Jev has not answered: {type(exc).__name__}: {exc}')
            return {}

    async def speak(self, voice: str, text: str) -> AsyncGenerator[bytes, None]:
        """Parts of the sound as they come, every one has whole samples"""
        model = SPEECH_MODELS[self.voice_model]
        if model['provider'] == 'replicate':
            file = await run_replicate(make_call_speech, self.voice_model, voice, text, self.language)
            sound = await asyncio.to_thread(convert_to_pcm, file, RATE)
            for start in range(0, len(sound), RATE * 2):
                yield sound[start:start + RATE * 2]
            return

        data = {'model': model['model_id'], 'voice': voice, 'input': text, 'response_format': 'pcm'}
        async with self._post('audio/speech', data, TTS_TIMEOUT) as response:
            if response.status != 200:
                raise VoiceError(f'{self.voice_model} {response.status}: {(await response.text())[:300]}')
            rest = b''
            async for part in response.content.iter_any():
                part = rest + part
                size = len(part) // 2 * 2
                rest = part[size:]
                if size:
                    yield part[:size]
