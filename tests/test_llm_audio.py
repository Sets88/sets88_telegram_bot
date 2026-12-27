"""Models which can listen get the recording itself, others get its text or id"""
import asyncio
import base64
import shutil
from types import SimpleNamespace

import pytest

import llm_module
from lib import audio
from lib.llm.conversation import AUDIO_IS_NOT_HEARD
from lib.structs import AIProvider, LLMModel, MessageRole, MessageType
from llm_module import AVAILABLE_LLM_MODELS, LLMRouter
from test_llm_router import Turn, router  # noqa: F401
from test_replicate import AUDIO, MP3, VOICE, FileBot
from test_reply_context import make
from lib.tool_context import ToolContext


LISTENER = LLMModel(AIProvider.OPENROUTER, 'listener', audio=True)
DEAF = LLMModel(AIProvider.OPENROUTER, 'deaf')
RECORDING = 'data:audio/mpeg;base64,' + base64.b64encode(MP3).decode()


@pytest.fixture
def chat(router, monkeypatch):  # noqa: F811
    async def await_coro_sending_action(chat_id, coro, action):
        return await coro

    async def recognize(user_id, file, language=None):
        return 'recognized'

    conversation, _ = router.prepare()
    requests = []

    def start_turn(request_data):
        requests.append(request_data)
        return Turn([['ok']])

    async def get_file(file_id):
        return SimpleNamespace(file_path='voice.mp3')

    conversation.openrouter_instance = SimpleNamespace(start_turn=start_turn)
    conversation.set_model(LISTENER)
    router.nav.await_coro_sending_action = await_coro_sending_action
    router.nav.bot.get_file, router.nav.bot.download_file = get_file, FileBot().download_file
    monkeypatch.setattr(audio, 'convert_to_mp3', lambda data, options=(): MP3)
    monkeypatch.setattr(llm_module, 'recognize_speech', recognize)
    monkeypatch.setattr(llm_module, 'accepts_audio', lambda user_id: False)

    def send(**kwargs):
        message = make(**kwargs)
        asyncio.run(LLMRouter.chat_message_handler(router.nav, message))
        return requests[-1]['input'][1:] if requests else None
    return SimpleNamespace(send=send, conversation=conversation, bot=router.nav.bot)


def get_recordings(messages):
    return [
        part['audio_url'] for x in messages if isinstance(x['content'], list)
        for part in x['content'] if part['type'] == 'input_audio'
    ]


def test_voice_is_heard(chat):
    chat.conversation.set_config_param('one_off', True)
    for _ in range(2):  # the note and the recording are one question
        messages = chat.send(voice=VOICE, text=None)
        assert len(messages) == 2 and get_recordings(messages) == [RECORDING]
        assert 'audio_id: ' in messages[0]['content']
    assert not any('You said' in str(x) for x in chat.bot.sent)


@pytest.mark.parametrize('kwargs,question', [
    ({'audio': AUDIO, 'caption': 'what is it?', 'text': None}, 'what is it?'),
    ({'reply': {'voice': VOICE}, 'text': 'translate'}, 'translate'),
])
def test_files_and_replies_are_heard(chat, kwargs, question):
    messages = chat.send(**kwargs)
    assert messages[0]['content'].endswith(question) and get_recordings(messages) == [RECORDING]


def test_deaf_model_gets_text(chat):
    chat.conversation.set_model(DEAF)
    assert [x['content'] for x in chat.send(voice=VOICE, text=None)] == ['recognized']


def test_too_long(chat, monkeypatch):
    monkeypatch.setattr(audio, 'MAX_LLM_AUDIO_SIZE', 1)
    messages = chat.send(voice=VOICE, text=None)
    assert [x['content'] for x in messages] == ['recognized']
    messages = chat.send(audio=AUDIO, text=None)
    assert 'too long' in messages[-1]['content'] and not get_recordings(messages)


def test_switch_to_deaf_model(chat):
    chat.send(voice=VOICE, text=None)
    for provider in AIProvider:
        chat.conversation.set_model(LLMModel(provider, 'deaf'))
        data = str(chat.conversation.converters[provider].get_request_parameters(ToolContext(user_id=1)))
        assert AUDIO_IS_NOT_HEARD in data and RECORDING not in data
    chat.conversation.set_model(LISTENER)
    assert chat.conversation.get_valid_messages() == chat.conversation.messages


def test_newest_recordings_fit(chat, monkeypatch):
    monkeypatch.setattr('lib.llm.conversation.MAX_LLM_AUDIO_SIZE', 10)
    for content in ('a' * 4, 'b' * 8, 'c' * 8):
        chat.conversation.add_message(MessageRole.USER, content, MessageType.AUDIO)
    # A small old one is not kept without the bigger one after it
    assert [x.content for x in chat.conversation.get_valid_messages()] == [AUDIO_IS_NOT_HEARD] * 2 + ['c' * 8]


def test_only_supported_providers():
    for model in AVAILABLE_LLM_MODELS.values():
        assert not model.audio or model.provider in (AIProvider.OPENAI, AIProvider.OPENROUTER)


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg is not installed')
def test_real_conversion():
    wav = b'RIFF' + (36 + 96000).to_bytes(4, 'little') + b'WAVEfmt ' + (16).to_bytes(4, 'little') + (
        b'\x01\x00\x01\x00' + (48000).to_bytes(4, 'little') + (96000).to_bytes(4, 'little') + b'\x02\x00\x10\x00'
    ) + b'data' + (96000).to_bytes(4, 'little') + bytes(96000)
    data = base64.b64decode(asyncio.run(audio.make_llm_audio(wav)).split(',')[1])
    assert audio.get_audio_format(data) == 'mp3' and 7000 < len(data) < 11000  # a second
