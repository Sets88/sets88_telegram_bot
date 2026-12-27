"""Calls with the usual models: speech services and the model are fake, the page and the server are real"""
import asyncio
import struct
import threading
from types import SimpleNamespace

import pytest
from replicate.exceptions import ModelError, ReplicateError

from lib import audio, chat_call, live_call, speech_models, user_settings, voice_api
from lib.chat_call import clean_speech, cut_phrase
from lib.speech_models import get_call_model, get_call_models, get_voices
from lib.structs import AIProvider, LLMModel, MessageRole, MessageType
from lib.voice_api import VoiceApi
from live_call_module import handle_chat_message
from test_live_call import connect, make_message, run, until
from test_web_security import make_init_data
from lib import call_session, conversation_store, replicate_client
from lib.tool_context import ToolContext
from lib.agents import AgentTool
from lib.media_models import REPLICATE_MODELS
from lib.structs import ToolError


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
        self.wait_model = None
        self.is_mute = False
        services = self

        class Api:
            def __init__(self, session, voice_model, recognition_model, language):
                services.models = voice_model, recognition_model
                services.language = language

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
                if services.is_mute:
                    raise chat_call.aiohttp.ClientError()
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

        monkeypatch.setattr(chat_call, 'VoiceApi', Api)
        monkeypatch.setattr(chat_call.ConversationManager, 'make_request', make_request)
        monkeypatch.setattr(chat_call, 'MAX_PAUSE', .3)
        model = LLMModel(AIProvider.OPENROUTER, 'test', 'Test model', audio=audio)
        role = conversation_store.CHAT_ROLES[conversation_store.DEFAULT_ROLE]
        monkeypatch.setitem(conversation_store.CHAT_ROLES, conversation_store.DEFAULT_ROLE, role | {'model': model})
        monkeypatch.setattr(conversation_store, 'is_llm_model_allowed', lambda *args: True)


async def start(client):
    page = await connect(client, model='chat')
    event = await page.receive_json()
    assert event['type'] == 'started' and event['ahead'] and event['pause'] == 6
    call = call_session.active_calls[1]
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
    await until(lambda: not call_session.active_calls)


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
        messages = conversation_store.conversations[1].messages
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
        saved = [x.content for x in conversation_store.conversations[1].messages]
        assert any(x.startswith('First sentence here. Second') and x.endswith('…') for x in saved)
    run(monkeypatch, scenario)


@pytest.mark.parametrize('is_recognized', [True, False])
def test_model_which_listens(monkeypatch, is_recognized):
    """It gets the sound, the next requests have the text instead of it. A failed recognition doesn't stop the call"""
    services = Services(monkeypatch, audio=True)
    services.texts = ['', 'Question' if is_recognized else chat_call.aiohttp.ClientError()]

    async def scenario(client, provider):
        page, call = await start(client)
        call.play_end = 0
        await say(page)  # a noise
        await until(lambda: services.recognized and not call.phrase)
        assert len(services.asked) == 1
        await say(page)
        await until(lambda: len(services.asked) == 2 and call.turn.task.done())
        assert services.asked[1][-1][1] == 'audio' and services.asked[1][-1][2].startswith('data:audio/wav;base64,')
        message = [x for x in call.brain.messages if x.role == MessageRole.USER][-1]
        assert message.content == 'Question' if is_recognized else message.content_type == MessageType.AUDIO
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


def test_silent_answer(monkeypatch):
    services = Services(monkeypatch)
    services.is_mute = True

    async def scenario(client, provider):
        page, call = await start(client)
        await until(lambda: any('choose another voice model' in x for x in provider.nav.bot.sent))
        assert not call.ended
        await hang_up(page)
    run(monkeypatch, scenario)


def allow_replicate(monkeypatch):
    monkeypatch.setattr(speech_models, 'get_allowed_replicate_models', lambda x: list(REPLICATE_MODELS))


def test_models_of_replicate(monkeypatch):
    allow_replicate(monkeypatch)
    asked = []

    def replicate_execute(model_id, data, stop):
        asked.append((model_id, data))
        return speech_models.SpeechFile(b'mp3') if 'audio' not in data else '(noise) Hello'
    monkeypatch.setattr(replicate_client, 'replicate_execute', replicate_execute)
    monkeypatch.setattr(voice_api, 'convert_to_pcm', lambda data, rate: data[:2] * rate * 2)

    async def scenario():
        api = VoiceApi(None, 'elevenlabs-flash-v2.5', 'scribe-v2', 'pt-br')
        assert await api.recognize(VOICE) == 'Hello'
        file = asked[0][1]['audio']
        assert asked[0][1]['tag_audio_events'] is False and file.name.endswith('.wav') and file.getvalue()[:4] == b'RIFF'
        assert [len(x) async for x in api.speak('Aria', 'Hi')] == [48000, 48000]
        assert asked[1][0] == 'elevenlabs/flash-v2.5'
        assert asked[1][1] == {'prompt': 'Hi', 'voice': 'Aria', 'language_code': 'pt', 'speed': 1.0}
        api = VoiceApi(None, 'speech-2.8-turbo', 'scribe-v2', 'ru')
        assert [x async for x in api.speak('default', 'Hi')]
        assert asked[2][1] == {'text': 'Hi', 'speed': 1.0, 'audio_format': 'wav', 'sample_rate': 24000}
        api = VoiceApi(None, 'gemini-3.8-flash-tts', 'scribe-v2', 'ru')
        assert [x async for x in api.speak('Puck', 'Hi')]
        assert asked[3][1]['output_format'] == 'wav' and asked[3][1]['voice'] == 'Puck'
    asyncio.run(scenario())


def test_refused_language(monkeypatch):
    allow_replicate(monkeypatch)
    asked, errors = [], []

    def replicate_execute(model_id, data, stop):
        asked.append(data['language_code'])
        if errors and data['language_code'] == 'be':
            raise errors[0]
        return speech_models.SpeechFile(b'mp3')
    monkeypatch.setattr(replicate_client, 'replicate_execute', replicate_execute)
    monkeypatch.setattr(speech_models, '_refused_languages', {})

    def speak(language='be', model='elevenlabs-flash-v2.5'):
        asked.clear()
        speech_models.make_call_speech(model, 'Aria', 'Hi', language)
        return list(asked)

    # A failure of the service says nothing about the language
    for error in (ReplicateError(status=500), TimeoutError()):
        errors[:] = [error]
        with pytest.raises(type(error)):
            speak()
        assert asked == ['be']
    # The model has failed: the phrase is still heard, but the language is not blocked
    errors[:] = [ModelError(SimpleNamespace(error='Prediction failed, try again later'))]
    assert speak() == ['be', 'en'] and speak() == ['be', 'en']
    errors[:] = [ModelError(SimpleNamespace(error='Unsupported language: be'))]
    assert speak() == ['be', 'en'] and speak() == ['en']
    speech_models._refused_languages.clear()
    errors[:] = [ReplicateError(status=422)]
    assert speak() == ['be', 'en'] and speak() == ['en']
    assert speak('ru') == ['ru'] and speak(model='elevenlabs-v3') == ['be', 'en']
    monkeypatch.setattr(speech_models, '_refused_languages', dict.fromkeys(speech_models._refused_languages, 0))
    errors.clear()
    assert speak() == ['be']


@pytest.mark.parametrize('is_interrupted', [False, True])
def test_replicate_is_stopped(monkeypatch, is_interrupted):
    monkeypatch.setattr(voice_api, 'REPLICATE_TIMEOUT', 5 if is_interrupted else .05)
    stopped = threading.Event()

    def work(text, stop):
        if stop.wait(5):
            stopped.set()

    async def scenario():
        task = asyncio.create_task(voice_api.run_replicate(work, 'Hi'))
        await asyncio.sleep(.02)
        if is_interrupted:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if is_interrupted else TimeoutError):
            await task
        assert await asyncio.to_thread(stopped.wait, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('chosen,expected', [('el', 'el'), ('', None), ('xx', None), (['el'], None)])
def test_language_of_the_call(monkeypatch, chosen, expected):
    services = Services(monkeypatch)

    async def scenario(client, provider):
        assert (await (await client.get('/call/api/models')).json())['languages']['el'] == 'Greek'
        page = await client.ws_connect('/call/api/ws')
        await page.send_json({'init_data': make_init_data(1), 'model': 'chat', 'language': chosen})
        await until(lambda: services.asked)
        assert services.language == expected
        assert ('"el"' in services.asked[0][-1][2]) == (expected == 'el')
        await hang_up(page)
    run(monkeypatch, scenario)


def test_phrase_goes_on_after_details_of_a_tool(monkeypatch):
    services = Services(monkeypatch)
    services.texts = ['Draw a chart', 'Draw a chart only for 2025']
    waiting = asyncio.Event()

    async def read_details(brain, params):
        await params.status_callback('get_tool_details')
        for role, kind in ((MessageRole.ASSISTANT, MessageType.TOOL_USE), (MessageRole.USER, MessageType.TOOL_RESULT)):
            brain.add_message(role, 'details', kind, tool_call_id='1', tool_name='get_tool_details')
        waiting.set()
        await asyncio.Event().wait()
    services.answers = ['Hello!', read_details]

    async def scenario(client, provider):
        page, call = await start(client)
        call.play_end = 0
        await say(page)
        await waiting.wait()
        assert not call.turn.is_shown
        await say(page)
        await until(lambda: len(services.asked) == 3)
        assert services.recognized[1] == VOICE * 2
        assert not any(x[2] in ('details', 'Draw a chart') for x in services.asked[2])
        assert services.asked[2][-1][2] == 'Draw a chart only for 2025'
        await hang_up(page)
    run(monkeypatch, scenario)


def test_wav_does_not_need_ffmpeg(monkeypatch):
    used = []
    monkeypatch.setattr(audio, '_convert', lambda data, options: used.append(options) or b'converted')
    wav = voice_api.make_wav(VOICE)
    assert audio.convert_to_pcm(wav, 24000) == VOICE and not used
    # The sizes are unknown when the file is made on the fly
    for size in (bytes(4), b'\xff' * 4):
        assert audio.convert_to_pcm(wav[:4] + size + wav[8:40] + size + wav[44:], 24000) == VOICE
    assert audio.convert_to_pcm(wav[:36] + b'LIST\x03\0\0\0abc\0' + wav[36:], 24000) == VOICE

    def make(channels, width, rate, sound):
        return b'RIFF\0\0\0\0WAVEfmt ' + struct.pack(
            '<IHHIIHH', 16, 1, channels, rate, rate * width * channels, width * channels, width * 8
        ) + b'data' + struct.pack('<I', len(sound)) + sound
    assert audio.convert_to_pcm(make(2, 2, 24000, b'\x10\x02' * 200), 24000) == b'\x10\x02' * 100
    assert audio.convert_to_pcm(make(1, 3, 24000, b'\0\x10\x02' * 100), 24000) == b'\x10\x02' * 100
    assert abs(len(audio.convert_to_pcm(make(1, 2, 32000, b'\x10\x02' * 3200), 24000)) - 4800) <= 4
    assert not used
    assert audio.convert_to_pcm(b'ID3 mp3', 24000) == audio.convert_to_pcm(b'RIFF1234WAVEfmt ', 24000) == b'converted'


def test_calls_without_openrouter(monkeypatch):
    services = Services(monkeypatch)
    monkeypatch.setattr(live_call.config, 'OPENROUTER_API_KEY', '')

    async def scenario(client, provider):
        assert not live_call.is_call_available(1)
        headers = {'X-Telegram-Init-Data': make_init_data(1)}
        assert (await client.get('/call/api/models', headers=headers)).status == 200
        allow_replicate(monkeypatch)
        assert live_call.is_call_available(1)
        options = await (await client.get('/call/api/models', headers=headers)).json()
        assert [x['id'] for x in options['models']] == ['chat'] and options['models'][0]['voices'] == {'default': ''}
        page, _ = await start(client)
        assert services.models == ('speech-2.8-turbo', 'scribe-v2')
        await hang_up(page)
    run(monkeypatch, scenario)
    assert asyncio.run(VoiceApi(None, '', '').judge('Hi', '')) == {}


def test_text_photo_and_slow_tool(monkeypatch):
    services = Services(monkeypatch)
    monkeypatch.setattr(call_session, 'SLOW_TASK', .05)
    ready = asyncio.Event()

    class Tool(AgentTool):
        type, name, providers = 'function', 'run_media_model', []

        async def execute(self, conversation, params, context):
            await ready.wait()
            return 'the video is sent'

    async def use_tool(brain, params):
        await params.status_callback('run_media_model')
        assert await chat_call.SlowTool(Tool(), call_session.active_calls[1]).execute(brain, {}, ToolContext(user_id=1)) == chat_call.STILL_WORKING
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
        assert await get_voices(client) == {'default': ''}  # a stranger can't call anyway
        page, call = await start(client)
        assert services.models == ('or/grok-voice-tts', 'or/gemini-3.5-transcribe') and services.voice == 'eve'
        await hang_up(page)
    run(monkeypatch, scenario)


def test_lists_of_models(monkeypatch):
    defaults = user_settings.DEFAULT_SETTINGS
    for kind, key in (('is_speech', 'call_tts_model'), ('is_transcription', 'call_stt_model')):
        assert get_call_model(1, 'removed', kind) == defaults[key]
        assert all(x.startswith('or/') for x in get_call_models(1, kind))
    allow_replicate(monkeypatch)
    names = get_call_models(1, 'is_speech')
    assert names[0] == defaults['call_tts_model'] and 'elevenlabs-v3' in names
    assert get_call_model(1, 'elevenlabs-v3', 'is_speech') == 'elevenlabs-v3'
    assert all(get_voices(x) for x in names) and next(iter(get_voices('gemini-3.8-flash-tts'))) == 'Kore'


def test_phrases():
    assert clean_speech('# Hi\n- **see** [the site](https://a.b) https://c.d `now`') == 'Hi see the site now'
    assert cut_phrase('Да. Хорошо', True) == 4 and cut_phrase('Да. Хорошо', False) == 0
    assert cut_phrase('1. first', True) == 0 and cut_phrase('It is 3.5 now', True) == 0
    text = 'Если говорить совсем коротко, то это'
    assert text[:cut_phrase(text, True)] == 'Если говорить совсем коротко, '
    assert cut_phrase('Τι κάνεις; Εγώ', True) == 11


@pytest.mark.parametrize('error', [None, ToolError('no money')])
def test_result_of_a_tool_after_the_call(monkeypatch, error):
    services = Services(monkeypatch)
    monkeypatch.setattr(call_session, 'SLOW_TASK', .05)
    ready = asyncio.Event()

    class Tool(AgentTool):
        type, name, providers = 'function', 'subagent_webapp', []

        async def execute(self, conversation, params, context):
            await ready.wait()
            if error:
                raise error
            return '{"report": "The app is ready"}'

    async def use_tool(brain, context):
        tool = chat_call.SlowTool(Tool(), call_session.active_calls[1])
        for _ in range(call_session.MAX_TASKS):
            assert await tool.execute(brain, {}, context) == chat_call.STILL_WORKING
        with pytest.raises(ToolError, match='Too many'):
            await tool.execute(brain, {}, context)
        return 'I am making it.'
    services.answers = ['Hello!', use_tool]

    async def scenario(client, provider):
        page, call = await start(client)
        assert await handle_chat_message(provider.nav, make_message('Make an app'))
        await until(lambda: len(services.asked) == 2 and call.turn.task.done())
        await hang_up(page)
        ready.set()
        text = 'has failed: no money' if error else 'The app is ready'
        await until(lambda: any(text in x for x in provider.nav.bot.sent) and not call_session.running_tasks)
    run(monkeypatch, scenario)


@pytest.mark.parametrize('is_waiting', [False, True])
def test_hang_up_during_the_announcement(monkeypatch, is_waiting):
    """The report must get into the chat, and nothing new is asked after the call"""
    services = Services(monkeypatch)

    async def work():
        return '{"report": "The app is ready"}'

    async def scenario(client, provider):
        page, call = await start(client)
        call.play_end = 0
        services.wait_model = asyncio.Event()  # the announcement is not heard yet
        if is_waiting:
            await call.turn_lock.acquire()
        call.announce_later('subagent_webapp', call.start_job(work()))
        if is_waiting:
            await asyncio.sleep(.05)
            await page.close()
            await until(lambda: call.is_closing)
            assert not call.ended
            call.turn_lock.release()
        else:
            await until(lambda: len(services.asked) == 2)
            await page.close()
        await until(lambda: not call_session.active_calls)
        await until(lambda: any('The app is ready' in x for x in provider.nav.bot.sent) and not call_session.running_tasks)
        assert len(services.asked) == (1 if is_waiting else 2)
    run(monkeypatch, scenario)
