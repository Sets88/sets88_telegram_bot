"""Models which speak and recognize speech, common for all providers

Used by the settings, voice messages, the Greek app, calls and the tools of LLM. Models of Replicate are taken from its own
list, names of the models of OpenRouter start with `or/`, like the names of its LLM.
"""
import asyncio
import base64
import os
from io import BytesIO
from typing import Any

import httpx
from telebot.util import smart_split

import config
import replicate_module
from lib.audio import convert_to_mp3
from lib.permissions import get_allowed_replicate_models
from lib.structs import ToolError
from telebot_nav import TeleBotNav


OPENROUTER_URL = 'https://openrouter.ai/api/v1'
OPENROUTER_TIMEOUT = 300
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


def _make_recognition_model(model_id: str, description: str) -> dict[str, Any]:
    return {
        **replicate_module.OPENAI_TRANSCRIPTION, 'provider': 'openrouter', 'model_id': model_id,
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


def get_call_models(kind: str) -> list[str]:
    """Calls need the sound in parts, only OpenRouter gives it"""
    return [name for name, model in OPENROUTER_MODELS.items() if model.get(kind)]


def get_call_model(name: str | None, kind: str) -> dict[str, Any]:
    """An unknown model is replaced with the fastest one"""
    names = get_call_models(kind)
    return OPENROUTER_MODELS[name if name in names else names[0]]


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


def execute(model_name: str, input_data: dict[str, Any]) -> Any:
    """Blocks. Speech is a link, a file of Replicate or SpeechFile, a recognized text may come in parts"""
    model = SPEECH_MODELS[model_name]
    if model['provider'] == 'replicate':
        return replicate_module.replicate_execute(model['model_id'], input_data)
    return _execute_openrouter(model, input_data)


async def transcribe(model_name: str, audio: BytesIO, language: str | None = None) -> str:
    input_data: dict[str, Any] = {replicate_module.get_input_field(SPEECH_MODELS[model_name]): audio}
    if language:
        input_data['language'] = language
    # The output is read here too, it may come in parts
    return (await asyncio.to_thread(lambda: ''.join(execute(model_name, input_data) or []))).strip()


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
