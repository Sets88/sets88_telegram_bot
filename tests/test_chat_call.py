"""Calls with the usual models: speech services and the model are fake, the page and the server are real"""
import asyncio

import numpy as np
import pytest

import llm_module
from lib import chat_call, live_call, user_settings
from lib.chat_call import clean_speech, cut_phrase
from lib.speech_models import get_call_models
from lib.structs import AIProvider, LLMModel, MessageRole, MessageType
from lib.turn_detector import MODEL_PATH, get_features, resample
from lib.voice_api import VoiceApi
from live_call_module import handle_chat_message
from test_live_call import connect, make_message, run, until
from test_web_security import make_init_data


VOICE = b'\x01\x02' * 960
SILENCE = bytes(1920)
SECOND = b'\x05\x00' * 24000


class Services:
    """What is heard, what Jev thinks and what the model says"""
    def __init__(self, monkeypatch, audio=False):
        self.texts = []
        self.recognized = []
        self.verdicts = {}
        self.answers = []
        self.asked = []
        self.spoken = []
        self.turn_end = None
        self.wait_model = None
        services = self

        class Api:
            def __init__(self, session, voice_model, recognition_model):
                services.models = voice_model, recognition_model

            async def recognize(self, pcm):
                services.recognized.append(pcm)
                text = services.texts.pop(0)
                if isinstance(text, Exception):
                    raise text
                return text

            async def judge(self, text, last_answer, current_speech=None):
                return services.verdicts.get(text, {'is_complete': .9, 'is_interruption': .9})

            async def speak(self, voice, text):
                services.voice = voice
                services.spoken.append(text)
                yield SECOND[:1000]
                yield SECOND[1000:]

        async def make_request(brain, params):
            services.asked.append([(x.role.value, x.content_type.value, x.content) for x in brain.messages])
            services.config = brain.config
            if services.wait_model:
                await services.wait_model.wait()
            answer = services.answers.pop(0) if services.answers else 'Okay.'
            if callable(answer):
                answer = await answer(brain, params)
            brain.add_message(MessageRole.ASSISTANT, answer)
            for word in answer.split(' '):
                if word == '|':
                    await services.search.wait()
                else:
                    yield word + ' '

        async def get_probability(pcm):
            return services.turn_end

        monkeypatch.setattr(chat_call, 'VoiceApi', Api)
        monkeypatch.setattr(chat_call, 'get_turn_end_probability', get_probability)
        monkeypatch.setattr(chat_call.ConversationManager, 'make_request', make_request)
        monkeypatch.setattr(chat_call, 'MAX_PAUSE', .3)
        model = LLMModel(AIProvider.OPENROUTER, 'test', 'Test model', audio=audio)
        role = llm_module.CHAT_ROLES[llm_module.DEFAULT_ROLE]
        monkeypatch.setitem(llm_module.CHAT_ROLES, llm_module.DEFAULT_ROLE, role | {'model': model})
        monkeypatch.setattr(llm_module, 'is_llm_model_allowed', lambda *args: True)


async def start(client):
    page = await connect(client, model='chat')
    event = await page.receive_json()
    assert event['type'] == 'started' and event['ahead'] and event['pause'] == 6
    call = live_call.active_calls[1]
    await until(lambda: call.turn and call.turn.task.done())
    return page, call


async def say(page, sound=VOICE):
    await page.send_bytes(sound)
    await page.send_bytes(SILENCE)


async def wait_event(page, name):
    while True:
        message = await page.receive()
        if message.type.name == 'TEXT' and message.json()['type'] == name:
            return


async def hang_up(page):
    await page.close()
    await until(lambda: not live_call.active_calls)


def test_conversation(monkeypatch):
    services = Services(monkeypatch)
    services.answers = ['Hello!', 'It is sunny. **Take** a hat.']
    services.texts = ['Weather in Athens?']

    async def scenario(client, provider):
        page, call = await start(client)
        assert services.config.effort == 'none' and not services.config.thinking
        assert 'read aloud' in services.config.system_prompt
        call.play_end = 0  # the greeting has been played
        await say(page)
        await until(lambda: len(services.asked) == 2 and call.turn.task.done())
        assert services.recognized == [VOICE]
        assert services.asked[1][-1] == ('user', 'text', 'Weather in Athens?')
        assert services.spoken == ['Hello!', 'It is sunny.', 'Take a hat.']
        assert call.turn.length == 2 and call.title == 'Test model'
        await until(lambda: '🎤 Weather in Athens?' in provider.nav.bot.sent)
        call.play_end = 0
        await hang_up(page)
        messages = llm_module.conversations[1].messages
        assert [x.content for x in messages] == ['Hello!', 'Weather in Athens?', 'It is sunny. Take a hat.']
    run(monkeypatch, scenario)


def test_words_do_not_wait_for_search(monkeypatch):
    services = Services(monkeypatch)
    services.answers = ['Hello!', 'It is long enough for the first phrase. Let me check. | It is sunny.']
    services.texts = ['Weather?']

    async def scenario(client, provider):
        services.search = asyncio.Event()
        page, call = await start(client)
        call.play_end = 0
        await say(page)
        await until(lambda: services.spoken[-1] == 'Let me check.')
        assert not call.turn.task.done()
        services.search.set()
        await until(lambda: call.turn.task.done())
        assert services.spoken[-1] == 'It is sunny.'
        await hang_up(page)
    run(monkeypatch, scenario)


def test_unfinished_phrase(monkeypatch):
    services = Services(monkeypatch)
    services.texts = ['I want to', 'I want to know the weather', 'And']
    services.verdicts = {'I want to': {'is_complete': .1}, 'And': {'is_complete': .1}}

    async def scenario(client, provider):
        page, call = await start(client)
        call.play_end = 0
        await say(page)
        await asyncio.sleep(.1)
        assert len(services.asked) == 1
        await say(page)
        await until(lambda: len(services.asked) == 2 and call.turn.task.done())
        assert services.recognized[1] == VOICE * 2
        assert services.asked[1][-1][2] == 'I want to know the weather'
        # Nothing comes after a long pause, so it is answered as it is
        call.play_end = 0
        await say(page)
        await until(lambda: len(services.asked) == 3)
        assert services.asked[2][-1][2] == 'And'
        await hang_up(page)
    run(monkeypatch, scenario)


def test_user_goes_on_before_the_answer(monkeypatch):
    services = Services(monkeypatch)
    services.texts = ['Tell me a story', 'Tell me a story about cats']

    async def scenario(client, provider):
        page, call = await start(client)
        call.play_end = 0
        services.wait_model = asyncio.Event()
        await say(page)
        await until(lambda: len(services.asked) == 2)
        await page.send_bytes(VOICE)
        await until(lambda: not call.turn)
        await page.send_bytes(SILENCE)
        await until(lambda: len(services.asked) == 3)
        assert services.recognized[1] == VOICE * 2
        assert [x[2] for x in services.asked[2] if x[0] == 'user'][1:] == ['Tell me a story about cats']
        services.wait_model.set()
        await until(lambda: call.turn.task.done())
        await hang_up(page)
        assert not any(x == '🎤 Tell me a story' for x in provider.nav.bot.sent)
    run(monkeypatch, scenario)


def test_interruptions(monkeypatch):
    services = Services(monkeypatch)
    services.answers = ['Hello!', 'First sentence here. ' + 'Second sentence is much longer than the first one was before.']
    services.texts = ['Talk', 'uh-huh', '', 'Stop']
    services.verdicts = {'uh-huh': {'is_complete': .9, 'is_interruption': .1}}

    async def scenario(client, provider):
        page, call = await start(client)
        call.play_end = 0
        await say(page)
        await until(lambda: len(services.asked) == 2 and call.turn.task.done())
        for _ in range(2):  # a reaction and a noise
            await say(page)
            await wait_event(page, 'hold')
            await wait_event(page, 'resume')
            assert call.held is None and call.play_end and len(services.asked) == 2 and not call.phrase

        await page.send_bytes(VOICE)
        await wait_event(page, 'hold')
        call.held = .5  # a half of the second sentence is left
        await page.send_bytes(SILENCE)
        await wait_event(page, 'interrupted')
        await until(lambda: len(services.asked) == 3 and call.turn.task.done())
        role, _, text = services.asked[2][-2]
        assert role == 'assistant' and text.startswith('First sentence here. Second') and 'before' not in text
        assert 'interrupted' in text and services.asked[2][-1][2] == 'Stop'

        await page.send_str('{"type":"interrupt"}')
        await wait_event(page, 'interrupted')
        assert not call.turn
        await hang_up(page)
        saved = [x.content for x in llm_module.conversations[1].messages]
        assert any(x.startswith('First sentence here. Second') and x.endswith('…') for x in saved)
    run(monkeypatch, scenario)


@pytest.mark.parametrize('turn_end,verdict,language', [(.95, .1, 'en'), (.95, .9, 'el'), (.2, .9, 'en'), (None, .9, 'en')])
def test_model_which_listens(monkeypatch, turn_end, verdict, language):
    """It gets the sound, the next requests have the text instead of it. Greek is judged only by the text"""
    services = Services(monkeypatch, audio=True)
    services.turn_end = turn_end
    services.texts = ['Question']
    judged = []
    services.verdicts = type('Verdicts', (), {'get': lambda self, text, default: judged.append(text) or {'is_complete': verdict}})()

    async def scenario(client, provider):
        page, call = await start(client)
        call.play_end = 0
        call.last_heard = 'Καλημέρα' if language == 'el' else 'Hi'
        await say(page)
        await until(lambda: len(services.asked) == 2 and call.turn.task.done())
        assert services.asked[1][-1][1] == 'audio' and services.asked[1][-1][2].startswith('data:audio/wav;base64,')
        assert bool(judged) == (language == 'el' or turn_end != .95)
        assert [x.content for x in call.brain.messages if x.role == MessageRole.USER][-1] == 'Question'
        assert all(x.content_type == MessageType.TEXT for x in call.brain.messages)
        await hang_up(page)
    run(monkeypatch, scenario)


def test_noise_is_not_answered(monkeypatch):
    services = Services(monkeypatch, audio=True)
    services.turn_end = .99
    services.texts = ['']

    async def scenario(client, provider):
        page, call = await start(client)
        call.play_end = 0
        count = len(services.spoken)
        await say(page)
        await until(lambda: len(services.asked) == 2 and call.turn.task.done())
        assert call.turn.task.cancelled() and call.turn.length == 0 and len(services.spoken) <= count + 1
        assert not any(x.content_type == MessageType.AUDIO for x in call.brain.messages)
        await hang_up(page)
    run(monkeypatch, scenario)


def test_errors(monkeypatch):
    services = Services(monkeypatch)

    async def fail(brain, params):
        raise RuntimeError('no model')
    services.answers = ['Hello!', fail]
    services.texts = [chat_call.aiohttp.ClientError(), 'Question', 'Again']

    async def scenario(client, provider):
        sent = provider.nav.bot.sent
        page, call = await start(client)
        call.play_end = 0
        await say(page)
        await until(lambda: any('Could not recognize' in x for x in sent))
        await say(page)
        await until(lambda: any('went wrong' in x for x in sent))
        await say(page)  # the call goes on
        await until(lambda: len(services.asked) == 3 and call.turn.task.done())
        await hang_up(page)
    run(monkeypatch, scenario)


def test_text_photo_and_slow_tool(monkeypatch):
    services = Services(monkeypatch)
    monkeypatch.setattr(chat_call, 'SLOW_TASK', .05)
    ready = asyncio.Event()

    class Tool(live_call.AgentTool):
        type, name, providers = 'function', 'run_media_model', []

        async def execute(self, conversation, params):
            await ready.wait()
            return 'the video is sent'

    async def use_tool(brain, params):
        await params['status_callback']('run_media_model')
        assert await chat_call.SlowTool(Tool(), live_call.active_calls[1]).execute(brain, {}) == chat_call.STILL_WORKING
        return 'I am making it.'
    services.answers = ['Hello!', use_tool]

    async def scenario(client, provider):
        page, call = await start(client)
        assert await handle_chat_message(provider.nav, make_message(photo='cat'))
        assert await handle_chat_message(provider.nav, make_message('Make a video'))
        await until(lambda: len(services.asked) == 2 and call.turn.task.done())
        assert [x[1] for x in services.asked[1][-2:]] == ['image', 'text'] and services.asked[1][-1][2] == 'Make a video'
        call.play_end = 0
        ready.set()
        await until(lambda: len(services.asked) == 3)
        assert 'the video is sent' in services.asked[2][-1][2]
        await hang_up(page)
    run(monkeypatch, scenario)


def test_settings_of_the_voice(monkeypatch, tmp_path):
    services = Services(monkeypatch)
    monkeypatch.setattr(user_settings, 'SETTINGS_PATH', str(tmp_path))
    monkeypatch.setattr(user_settings, '_cache', {})

    async def get_voices(client, headers=None):
        options = await (await client.get('/call/api/models', headers=headers)).json()
        return next(x['voices'] for x in options['models'] if x['id'] == 'chat')

    async def scenario(client, provider):
        user_settings.set_setting(1, 'call_tts_model', 'or/grok-voice-tts')
        user_settings.set_setting(1, 'call_stt_model', 'or/gemini-3.5-transcribe')
        assert 'rex' in await get_voices(client, {'X-Telegram-Init-Data': make_init_data(1)})
        assert 'sarah' in await get_voices(client)
        page, call = await start(client)
        assert services.models == ('or/grok-voice-tts', 'or/gemini-3.5-transcribe') and services.voice == 'eve'
        await hang_up(page)
    run(monkeypatch, scenario)


def test_unknown_models_are_replaced():
    api = VoiceApi(None, 'removed', 'removed')
    assert api.voice_model == 'elevenlabs/eleven-flash-v2.5' and api.recognition_model == 'elevenlabs/scribe-v3'
    defaults = user_settings.DEFAULT_SETTINGS
    assert defaults['call_tts_model'] == get_call_models('is_speech')[0]
    assert defaults['call_stt_model'] == get_call_models('is_transcription')[0]


def test_phrases():
    assert clean_speech('# Hi\n- **see** [the site](https://a.b) https://c.d `now`') == 'Hi see the site now'
    assert cut_phrase('Да. Хорошо', True) == 4 and cut_phrase('Да. Хорошо', False) == 0
    assert cut_phrase('1. first', True) == 0 and cut_phrase('It is 3.5 now', True) == 0
    text = 'Если говорить совсем коротко, то это'
    assert text[:cut_phrase(text, True)] == 'Если говорить совсем коротко, '
    assert cut_phrase('Τι κάνεις; Εγώ', True) == 11


def test_smart_turn():
    pytest.importorskip('onnxruntime')
    time = np.arange(48000) / 24000
    sound = (np.sin(2 * np.pi * 440 * time) * 8000).astype(np.int16).tobytes()
    samples = resample(sound)
    assert samples.size == 32000 and abs(np.abs(samples[1000:-1000]).max() - 8000 / 32768) < .01
    assert get_features(samples).shape == (1, 80, 800)
    assert MODEL_PATH.endswith('.onnx')
    assert 0 <= asyncio.run(chat_call.get_turn_end_probability(sound)) <= 1
