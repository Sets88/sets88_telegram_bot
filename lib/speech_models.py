"""Models which speak and recognize speech, common for all providers

Used by the settings, voice messages, the Greek app, calls and the tools of LLM. Models of Replicate are taken from its own
list, names of the models of OpenRouter start with `or/`, like the names of its LLM.
"""
import asyncio
import base64
import os
import re
import threading
import time
from io import BytesIO
from typing import Any

import httpx
from replicate.exceptions import ModelError, ReplicateError
from telebot.util import smart_split

import config
import replicate_module
from lib.audio import convert_to_mp3
from lib.permissions import get_allowed_replicate_models
from lib.structs import ToolError
from logger import logger
from telebot_nav import TeleBotNav


OPENROUTER_URL = 'https://openrouter.ai/api/v1'
OPENROUTER_TIMEOUT = 300
REFUSED_LANGUAGE_LIFETIME = 3600  # seconds, then the language is tried again
AUDIO_FORMATS = {'mp4': 'm4a', 'oga': 'ogg'}

ELEVENLABS_VOICES = {
    'sarah': 'female', 'alice': 'female, British', 'laura': 'female, lively', 'george': 'male, warm', 'brian': 'male, deep',
    'liam': 'male, lively'
}
GEMINI_VOICES = {'Kore': 'female, firm', 'Aoede': 'female, breezy', 'Puck': 'male, upbeat', 'Charon': 'male, calm'}


def _make_voice_model(
    model_id: str, description: str, voices: dict[str, str], speed: tuple[float, float] | None = None, style: bool = False,
    is_mp3: bool = True
) -> dict[str, Any]:
    """`study_params` make the speech slow and clear for learners, the first voice is the default"""
    params: dict[str, Any] = {
        'voice': {'type': 'select', 'options': list(voices), 'default': next(iter(voices)), 'description': 'Voice'}
    }
    study: dict[str, Any] = {}
    if speed:
        params['speed'] = {'type': 'float', 'min': speed[0], 'max': speed[1], 'description': 'Speech speed multiplier'}
        study['speed'] = .8
    if style:
        params['instructions'] = {'type': 'str', 'description': 'How to say it in a few words, like "whispered urgently"'}
        study['instructions'] = 'Speak slowly and clearly'
    return {
        'provider': 'openrouter', 'model_id': model_id, 'description': description, 'is_speech': True, 'voices': voices,
        'input_type': 'text', 'input_field': 'text', 'output_type': 'audio', 'is_mp3': is_mp3,
        'study_params': study, 'available_params': params
    }


TRANSCRIPTION: dict[str, Any] = {
    'is_transcription': True,
    'input_type': 'audio',
    'input_field': 'audio_file',
    'output_type': 'text',
    'available_params': {
        'language': {
            'type': 'str',
            'description': 'Two-letter code of the language of the audio, like ru or el, makes the result more accurate'
        }
    }
}


def _make_recognition_model(model_id: str, description: str) -> dict[str, Any]:
    return {
        **TRANSCRIPTION, 'provider': 'openrouter', 'model_id': model_id,
        'description': f'{description}: a text of an audio file, links are not accepted'
    }


# The fastest ones are the first, they are the defaults of calls
OPENROUTER_MODELS: dict[str, dict[str, Any]] = {
    'or/eleven-flash-v2.5': _make_voice_model(
        'elevenlabs/eleven-flash-v2.5', 'ElevenLabs fast speech', ELEVENLABS_VOICES, speed=(.7, 1.2)
    ),
    'or/eleven-v4-turbo': _make_voice_model('elevenlabs/eleven-v4-turbo', 'ElevenLabs lively and fast speech', ELEVENLABS_VOICES),
    'or/grok-voice-tts': _make_voice_model('x-ai/grok-voice-tts-1.0', 'xAI fast speech, cheaper than ElevenLabs', {
        'eve': 'female, energetic', 'ara': 'female, warm', 'rex': 'male, confident', 'sal': 'neutral, smooth',
        'leo': 'male, authoritative'
    }, speed=(.7, 1.5)),
    'or/gemini-3.8-flash-lite-tts': _make_voice_model(
        'google/gemini-3.8-flash-lite-tts', 'Google expressive speech, cheap', GEMINI_VOICES, style=True, is_mp3=False
    ),
    'or/gemini-3.8-flash-tts': _make_voice_model(
        'google/gemini-3.8-flash-tts', 'Google most expressive speech, starts slowly', GEMINI_VOICES, style=True, is_mp3=False
    ),
    'or/speech-2.8-turbo': _make_voice_model('minimax/speech-2.8-turbo', 'MiniMax speech, starts slowly', {
        'English_CalmWoman': 'female, calm', 'English_Upbeat_Woman': 'female, upbeat',
        'English_Trustworth_Man': 'male, trustworthy', 'English_Gentle-voiced_man': 'male, gentle'
    }, speed=(.5, 2)),
    'or/scribe-v3': _make_recognition_model('elevenlabs/scribe-v3', 'ElevenLabs fast speech recognition'),
    'or/gemini-3.5-transcribe': _make_recognition_model('google/gemini-3.5-transcribe', 'Google fast speech recognition'),
    'or/gpt-4o-transcribe': _make_recognition_model('openai/gpt-4o-transcribe', 'OpenAI accurate speech recognition'),
    'or/gpt-4o-mini-transcribe': _make_recognition_model('openai/gpt-4o-mini-transcribe', 'OpenAI speech recognition, cheaper'),
    'or/whisper-large-v3-turbo': _make_recognition_model('openai/whisper-large-v3-turbo', 'Open Whisper, the cheapest recognition'),
}

SPEECH_MODELS: dict[str, dict[str, Any]] = {
    **{
        name: {**model, 'provider': 'replicate', 'model_id': model['replicate_id']}
        for name, model in replicate_module.REPLICATE_MODELS.items() if model.get('is_speech') or model.get('is_transcription')
    },
    **OPENROUTER_MODELS
}


REFUSAL_WORDS = re.compile(r'language|unsupported|not supported', re.I)

# (model, code of the language) -> until when it is not sent
_refused_languages: dict[tuple[str, str], float] = {}


class SpeechFile:
    """Looks like a file of Replicate, but there is no link to it"""
    name = 'speech.mp3'

    def __init__(self, data: bytes) -> None:
        self.data = data

    def read(self) -> bytes:
        return self.data


def _get_available(user_id: int, kind: str) -> list[str]:
    """Replicate has its own permission, OpenRouter is open to everybody, like its LLM"""
    replicate_models = get_allowed_replicate_models(user_id)
    return [
        name for name, model in SPEECH_MODELS.items()
        if model.get(kind) and (name in replicate_models if model['provider'] == 'replicate' else config.OPENROUTER_API_KEY)
    ]


def get_speech_models(user_id: int) -> list[str]:
    """Models which read a text aloud"""
    return _get_available(user_id, 'is_speech')


def get_transcription_models(user_id: int) -> list[str]:
    """Models which recognize speech"""
    return _get_available(user_id, 'is_transcription')


def get_call_models(user_id: int, kind: str) -> list[str]:
    """Models of OpenRouter are the first: they give the sound in parts, so the answer starts much earlier"""
    return sorted(_get_available(user_id, kind), key=lambda x: SPEECH_MODELS[x]['provider'] == 'replicate')


def get_call_model(user_id: int, name: str, kind: str) -> str | None:
    """A model which is not available is replaced with the first one"""
    names = get_call_models(user_id, kind)
    return name if name in names else next(iter(names), None)


def can_talk(user_id: int) -> bool:
    """There is everything for a call with a model which can't talk by itself"""
    return all(get_call_models(user_id, x) for x in ('is_speech', 'is_transcription'))


def get_voices(model_name: str) -> dict[str, str]:
    """Name -> description, the first one is the default"""
    model = SPEECH_MODELS[model_name]
    if 'voices' in model:
        return model['voices']
    param = model['available_params'].get('voice')
    if not param:
        return {'default': ''}
    return dict.fromkeys([param['default'], *param['options']], '')


def accepts_audio(user_id: int) -> bool:
    return bool(get_transcription_models(user_id)) or replicate_module.accepts_audio(user_id)


def make_study_speech_input(model_name: str, text: str, language: str, code: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Input for slow and clear speech, and the hint about the language, which the model may refuse"""
    model = SPEECH_MODELS[model_name]
    hint = {}
    if 'language_param' in model:
        name, kind = model['language_param']
        hint[name] = code if kind == 'code' else language
    data = {replicate_module.get_input_field(model): text, **model['study_params']}
    return replicate_module.build_full_params(model, data), hint


def _ask_openrouter(path: str, data: dict[str, Any]) -> httpx.Response:
    response = httpx.post(
        f'{OPENROUTER_URL}/{path}', json=data, timeout=OPENROUTER_TIMEOUT,
        headers={'Authorization': f'Bearer {config.OPENROUTER_API_KEY}'}
    )
    if response.status_code != 200:
        raise RuntimeError(f'OpenRouter {response.status_code}: {response.text[:300]}')
    return response


def _execute_openrouter(model: dict[str, Any], input_data: dict[str, Any]) -> SpeechFile | list[str]:
    data = dict(input_data)
    if model.get('is_speech'):
        speech = _ask_openrouter('audio/speech', {
            'model': model['model_id'], 'input': data.pop('text'), 'response_format': 'mp3' if model['is_mp3'] else 'wav', **data
        }).content
        if not speech:
            raise RuntimeError(f'{model["model_id"]} has returned no sound')
        return SpeechFile(speech if model['is_mp3'] else convert_to_mp3(speech))

    file = data.pop('audio_file')
    if not isinstance(file, BytesIO):
        raise ToolError('this model does not accept links, ask the user to send the file or use a model without or/')
    extension = os.path.splitext(getattr(file, 'name', ''))[1].lstrip('.').lower() or 'mp3'
    audio = {'data': base64.b64encode(file.getvalue()).decode(), 'format': AUDIO_FORMATS.get(extension, extension)}
    answer = _ask_openrouter('audio/transcriptions', {'model': model['model_id'], 'input_audio': audio, **data}).json()
    return [str(answer.get('text') or '')]


def execute(model_name: str, input_data: dict[str, Any], stop: threading.Event | None = None) -> Any:
    """Blocks. Speech is a link, a file of Replicate or SpeechFile, a recognized text may come in parts. `stop` is only for Replicate"""
    model = SPEECH_MODELS[model_name]
    if model['provider'] == 'replicate':
        return replicate_module.replicate_execute(model['model_id'], input_data, stop)
    return _execute_openrouter(model, input_data)


def transcribe_blocking(
    model_name: str, audio: BytesIO, language: str | None = None, stop: threading.Event | None = None
) -> str:
    model = SPEECH_MODELS[model_name]
    input_data = {replicate_module.get_input_field(model): audio}
    if language:
        input_data[model.get('language_field', 'language')] = language
    input_data = replicate_module.build_full_params(model, input_data)
    # The output is read here too, it may come in parts
    return ''.join(execute(model_name, input_data, stop) or []).strip()


async def transcribe(model_name: str, audio: BytesIO, language: str | None = None) -> str:
    return await asyncio.to_thread(transcribe_blocking, model_name, audio, language)


def _may_be_refusal(exc: Exception) -> bool:
    """The input may be wrong. ModelError is also a temporary failure of the model"""
    return isinstance(exc, ModelError) or _is_refusal(exc)


def _is_refusal(exc: Exception) -> bool:
    """The input is wrong for sure, unlike a failure of the service"""
    if isinstance(exc, ModelError):
        return bool(REFUSAL_WORDS.search(str(exc)))
    return isinstance(exc, ReplicateError) and exc.status in (400, 422)


def make_call_speech(
    model_name: str, voice: str, text: str, language: str | None, stop: threading.Event | None = None
) -> bytes:
    """Only for Replicate. Blocks, returns a file in the format of the model"""
    model = SPEECH_MODELS[model_name]
    data = {replicate_module.get_input_field(model): text, **model.get('call_params', {})}
    if 'voice' in model['available_params']:
        data['voice'] = voice
    # ElevenLabs thinks that the text is English without it, the others find out the language by themselves
    key = (model_name, language.split('-')[0]) if language and 'language_code' in model['available_params'] else None
    hint = {'language_code': key[1]} if key and _refused_languages.get(key, 0) < time.monotonic() else {}
    try:
        result = execute(model_name, replicate_module.build_full_params(model, {**data, **hint}), stop)
    except Exception as exc:
        if not hint or not _may_be_refusal(exc) or stop and stop.is_set():
            raise
        logger.warning(f'{model_name} has refused a phrase with the language {key[1]}: {exc}')
        result = execute(model_name, replicate_module.build_full_params(model, data), stop)
        # Only now it is clear that the language was the reason. After a random failure the next phrase is sent with it again
        if _is_refusal(exc):
            _refused_languages[key] = time.monotonic() + REFUSED_LANGUAGE_LIFETIME
    if isinstance(result, str):
        return httpx.get(result, timeout=60, follow_redirects=True).raise_for_status().content
    return result.read()


async def execute_and_send(botnav: TeleBotNav, user_id: int, model_name: str, input_data: dict[str, Any]) -> Any:
    """For tools of LLM, the same as the function of Replicate"""
    model = SPEECH_MODELS[model_name]
    if model['provider'] == 'replicate':
        return await replicate_module.replicate_execute_and_send(botnav, user_id, model_name, input_data)

    full_input = replicate_module.build_full_params(model, input_data)
    replicate_module.check_input(model, full_input)
    result = await botnav.await_coro_sending_action(
        user_id, asyncio.to_thread(execute, model_name, full_input), replicate_module.get_await_action_type(model)
    )
    if model.get('is_speech'):
        await replicate_module.send_result(botnav, user_id, 'audio', result)
        return result
    text = ''.join(result).strip()
    for part in smart_split(text or 'The model returned no text'):
        await botnav.bot.send_message(user_id, part)
    return text
