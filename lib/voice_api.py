"""Fast speech services of OpenRouter for live calls: recognition, voices and Jev, which judges whose turn it is to speak

The sound everywhere is mono PCM16 24 kHz.
"""
import base64
import io
import re
import wave
from typing import Any, AsyncGenerator

import aiohttp

import config
from lib.speech_models import OPENROUTER_URL, get_call_model
from logger import logger


JUDGE_MODEL = 'typesafe/jev-1.16'
RATE = 24000
STT_TIMEOUT = 15
JUDGE_TIMEOUT = 2
TTS_TIMEOUT = 30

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


class VoiceApi:
    def __init__(self, session: aiohttp.ClientSession, voice_model: str, recognition_model: str) -> None:
        self.session = session
        self.voice_model = get_call_model(voice_model, 'is_speech')['model_id']
        self.recognition_model = get_call_model(recognition_model, 'is_transcription')['model_id']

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
        answer = await self._ask('audio/transcriptions', {
            'model': self.recognition_model, 'input_audio': {'data': base64.b64encode(make_wav(pcm)).decode(), 'format': 'wav'}
        }, STT_TIMEOUT)
        # Sounds come as (laughs) or [noise]
        text = re.sub(r'\([^)]*\)|\[[^\]]*\]', ' ', str(answer.get('text') or ''))
        text = ' '.join(text.split())
        return text if any(x.isalnum() for x in text) else ''

    async def judge(self, text: str, last_answer: str, current_speech: str | None = None) -> dict[str, float]:
        """Probabilities by the names of the questions, empty if the judge is not available"""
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
        data = {'model': self.voice_model, 'voice': voice, 'input': text, 'response_format': 'pcm'}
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
