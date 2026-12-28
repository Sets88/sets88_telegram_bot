"""The whole way of a call: the page, the server of the bot and a fake OpenRouter"""
import asyncio
import base64
import json
import logging
import os
import tempfile
import time
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import config
import webapp_server
from lib import live_call
from lib.utils import mask_secrets
from live_call_module import LiveCallWebApp, handle_chat_message
from test_web_security import make_init_data
from lib import call_session, conversation_store, live_call_chat
from lib.llm import MessageRole, MessageType
from lib.tool_context import ToolContext


AUDIO = b'\x01\x02' * 960
GEMINI, GROK, GPT = live_call.CALL_TYPES


class Bot:
    def __init__(self):
        self.sent = []
        self.reactions = []
        self.drafts = []

    async def send_message(self, chat_id, text, **kwargs):
        assert chat_id == 1
        self.sent.append(text)

    async def send_rich_message(self, chat_id, message, **kwargs):
        await self.send_message(chat_id, message.markdown)

    async def send_message_draft(self, chat_id, draft_id, text, **kwargs):
        self.drafts.append(text)

    async def send_rich_message_draft(self, chat_id, draft_id, message, **kwargs):
        self.drafts.append(message.markdown or message.html)

    async def set_message_reaction(self, chat_id, message_id, reaction):
        self.reactions.append(message_id)

    async def get_file(self, file_id):
        return SimpleNamespace(file_path=file_id)

    async def download_file(self, path):
        return b'\xff\xd8\xff\xe0' + path.encode()


class Nav:
    def __init__(self):
        self.bot = Bot()

    def get_user(self, message):
        return message.from_user


def make_message(text=None, photo=None, chat_type='private'):
    return SimpleNamespace(
        from_user=SimpleNamespace(id=1), chat=SimpleNamespace(id=1, type=chat_type), message_id=7,
        content_type='photo' if photo else 'text', text=None if photo else text, caption=text if photo else None,
        photo=[SimpleNamespace(file_id=photo)], reply_to_message=None, quote=None, external_reply=None
    )


async def until(condition):
    while not condition():
        await asyncio.sleep(.01)


class Provider:
    def __init__(self, status=None):
        self.status = status
        self.model = None
        self.events = []
        self.changed = asyncio.Event()
        self.closed = asyncio.Event()

    async def handle(self, request):
        if self.status:
            return web.Response(status=self.status)
        self.model = request.query['model']
        self.socket = socket = web.WebSocketResponse()
        await socket.prepare(request)
        async for message in socket:
            event = json.loads(message.data)
            self.events.append(event)
            self.changed.set()
            if event['type'] == 'session.update':
                await self.send('session.updated')
            elif event['type'] == 'session.start':
                await self.send('session.started')
            elif event['type'] == 'session.close':
                await self.send('session.closed', usage={'seconds': 3}, reason='client')
        self.closed.set()
        return socket

    async def send(self, event_type, **data):
        await self.socket.send_json({'type': event_type, **data})

    async def wait(self, event_type):
        while True:
            for event in self.events:
                if event['type'] == event_type:
                    self.events.remove(event)
                    return event
            self.changed.clear()
            await self.changed.wait()


def run(monkeypatch, scenario, status=None):
    async def main():
        provider = Provider(status)
        app = web.Application()
        app.router.add_get('/realtime', provider.handle)
        server = webapp_server.WebAppServer(None)
        provider.nav = Nav()
        LiveCallWebApp(provider.nav, server.app)
        async with TestServer(app) as upstream, TestClient(TestServer(server.app)) as client:
            monkeypatch.setattr(live_call, 'LIVE_URL', str(upstream.make_url('/realtime')))
            async with asyncio.timeout(10):
                await scenario(client, provider)
        assert not call_session.active_calls
    monkeypatch.setattr(conversation_store, 'conversations', {})
    monkeypatch.setattr(config, 'USER_PERMISSIONS', {'1': {'can_use_live_calls': True}, 'default': {}})
    with tempfile.TemporaryDirectory() as path:
        monkeypatch.setattr(conversation_store, 'CONV_PATH', path)
        asyncio.run(main())


async def connect(client, user_id=1, model=GEMINI, init_data=None):
    page = await client.ws_connect('/call/api/ws')
    await page.send_json({'init_data': init_data or make_init_data(user_id), 'model': model})
    return page


async def start(client, **kwargs):
    page = await connect(client, **kwargs)
    event = await page.receive_json()
    assert event['type'] == 'started' and event['limit'] == 900
    return page, event


def fake_llm(monkeypatch, answer):
    questions = []

    async def ask(self, request, context):
        questions.append((request, self.transcript))
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(live_call.LiveCall, '_ask_llm', ask)
    return questions


def test_gemini(monkeypatch):
    questions = fake_llm(monkeypatch, 'It is 14 degrees')

    async def scenario(client, provider):
        page, event = await start(client)
        assert provider.model == GEMINI
        assert 'Greet' in (await provider.wait('response.create'))['response']['instructions']

        await page.send_bytes(AUDIO)
        assert base64.b64decode((await provider.wait('input_audio_buffer.append'))['audio']) == AUDIO
        await page.send_str('{}')

        await provider.send('error', error={'code': 'session_option_ignored'})  # not fatal
        await provider.send('response.output_audio.delta', delta=base64.b64encode(AUDIO).decode())
        assert await page.receive_bytes() == AUDIO
        await provider.send('response.created')
        assert (await page.receive_json())['type'] == 'answer'
        await provider.send('input_audio_buffer.speech_started')
        assert (await page.receive_json())['type'] == 'interrupted'
        await provider.send('conversation.item.input_audio_transcription.completed', transcript='Weather?')
        await until(lambda: '🎤 Weather?' in provider.nav.bot.sent)

        await provider.send('response.function_call_arguments.done', call_id='c1', arguments='{"request": "weather"}')
        assert [(await page.receive_json())['active'] for _ in range(2)] == [True, False]
        item = (await provider.wait('conversation.item.create'))['item']
        assert item == {'type': 'function_call_output', 'call_id': 'c1', 'output': 'It is 14 degrees'}
        assert questions[0][0] == 'weather' and 'Weather?' in questions[0][1][-1][1]

        await page.close()
        await provider.closed.wait()  # otherwise the call would be still paid
        await asyncio.sleep(.05)
    run(monkeypatch, scenario)


def test_grok(monkeypatch):
    fake_llm(monkeypatch, 'Sunny')

    async def scenario(client, provider):
        async def no_request():
            await asyncio.sleep(.05)
            assert not [x for x in provider.events if x['type'] == 'response.create']

        page, event = await start(client, model=GROK)
        assert event['ahead'] and provider.model == GROK
        session = (await provider.wait('session.update'))['session']
        assert session['audio']['output']['voice'] == 'eve'
        await provider.wait('response.create')
        call = call_session.active_calls[1]
        sent = provider.nav.bot.sent

        # The phrase is recognized in several steps
        await provider.send('input_audio_buffer.speech_started')
        for text in ('Weather', 'Weather in Athens?'):
            await provider.send('conversation.item.input_audio_transcription.completed', item_id='u1', transcript=text)
        await provider.send('response.created')
        await until(lambda: '🎤 Weather in Athens?' in sent)
        assert '🎤 Weather' not in sent

        # The answer about the result waits for the end of the current one
        await provider.send('response.output_audio_transcript.delta', delta='Let me see.')
        await provider.send('response.function_call_arguments.done', name='ask_helper', call_id='c1', arguments='{"request": "w"}')
        assert (await provider.wait('conversation.item.create'))['item']['output'] == 'Sunny'
        await no_request()
        await provider.send('response.done')
        await provider.wait('response.create')
        await provider.send('response.created')
        await provider.send('response.output_audio_transcript.delta', delta='It is sunny.')

        # 2 seconds of sound come at once, a message from the chat stops them
        for _ in range(2):
            await provider.send('response.output_audio.delta', item_id='a1', delta=base64.b64encode(bytes(48000)).decode())
        await provider.send('response.done')
        await until(lambda: call.item_length == 1 * 2)
        await until(lambda: any('Let me see. It is sunny.' in x for x in sent))
        assert await handle_chat_message(provider.nav, make_message('And in Paris?'))
        event = await provider.wait('conversation.item.truncate')
        assert event['item_id'] == 'a1' and 0 <= event['audio_end_ms'] < 1000
        await provider.wait('response.create')

        # The user has started to speak: the answer to them tells about the result
        await provider.send('response.created')
        await provider.send('response.done')
        await provider.send('input_audio_buffer.speech_started')
        await until(lambda: call.is_user_speaking)
        await call._send_result('c2', 'Rain')
        await no_request()
        await provider.send('response.created')
        await provider.send('response.done')
        await no_request()
        assert not [x for x in provider.events if x['type'] == 'conversation.item.truncate']

        assert await handle_chat_message(provider.nav, make_message(photo='cat'))
        assert 'can not see photos' in sent[-1]
        await page.close()
        await until(lambda: not call_session.active_calls)
    run(monkeypatch, scenario)


def test_gpt_live(monkeypatch):
    fake_llm(monkeypatch, RuntimeError('no llm'))

    async def scenario(client, provider):
        page, event = await start(client, model=GPT)
        assert provider.model == GPT
        assert await handle_chat_message(provider.nav, make_message(photo='cat'))
        assert 'can not see photos' in provider.nav.bot.sent[-1]
        await page.send_bytes(AUDIO)
        await provider.wait('session.input_audio.append')
        await provider.send('session.delegation.created', delegation={'id': 'd1'})
        event = await provider.wait('session.commentary.append')
        assert event['delegation_id'] == 'd1' and 'not possible' in event['content']
        await page.close()
        await provider.wait('session.close')
        await provider.closed.wait()
        await asyncio.sleep(.05)
    run(monkeypatch, scenario)


@pytest.mark.parametrize('user_id,init_data,reason', [
    (2, None, 'not available'), (999, None, 'not available'), (1, 'user=1&hash=0', 'from the bot'),
])
def test_access(monkeypatch, user_id, init_data, reason):
    async def scenario(client, provider):
        page = await connect(client, user_id=user_id, init_data=init_data)
        event = await page.receive_json()
        assert event['type'] == 'ended' and reason in event['reason'] and provider.model is None
    run(monkeypatch, scenario)


def test_refused_by_openrouter(monkeypatch):
    async def scenario(client, provider):
        page = await connect(client)
        assert 'another one' in (await page.receive_json())['reason']
        assert (await page.receive()).type == aiohttp.WSMsgType.CLOSE
    run(monkeypatch, scenario, status=403)


@pytest.mark.parametrize('name,value,reason', [
    ('SILENCE_TIMEOUT', .1, 'suspended'), ('LIVE_CALL_MAX_MINUTES', .1 / 60, 'time limit'),
])
def test_call_does_not_last_forever(monkeypatch, name, value, reason):
    monkeypatch.setattr(call_session if hasattr(call_session, name) else config, name, value)

    async def scenario(client, provider):
        page = await connect(client)
        assert (await page.receive_json())['type'] == 'started'
        assert reason in (await page.receive_json())['reason']
        await provider.closed.wait()
    run(monkeypatch, scenario)


def test_new_call_replaces_the_old_one(monkeypatch):
    async def scenario(client, provider):
        first, _ = await start(client)
        second, _ = await start(client)
        assert 'another window' in (await first.receive_json())['reason']
        await second.close()
        await asyncio.sleep(.05)
    run(monkeypatch, scenario)


@pytest.mark.parametrize('voice,expected', [('Puck', 'Puck'), ('unknown', 'Kore'), (None, 'Kore')])
def test_voice(monkeypatch, voice, expected):
    async def scenario(client, provider):
        page = await client.ws_connect('/call/api/ws')
        await page.send_json({'init_data': make_init_data(1), 'voice': voice})
        session = (await provider.wait('session.update'))['session']
        assert session['audio']['output']['voice'] == expected
        await page.close()
        await provider.closed.wait()
        await asyncio.sleep(.05)
    run(monkeypatch, scenario)


def test_page(monkeypatch):
    async def scenario(client, provider):
        response = await client.get('/call/index.html')
        html = await response.text()
        assert 'wss:' in response.headers['Content-Security-Policy']
        assert 'call.js' in html
        options = await (await client.get('/call/api/models')).json()
        models = options['models']
        assert options['max_minutes'] == 15
        assert [x['id'] for x in models] == [GEMINI, GROK, GPT, 'chat'] and all(x['voices'] for x in models)
        assert (await client.get('/call/worklet.js')).status == 200
    run(monkeypatch, scenario)


def test_chat_is_a_part_of_the_call(monkeypatch):
    async def scenario(client, provider):
        nav = provider.nav
        assert not await handle_chat_message(nav, make_message('no call yet'))
        page, _ = await start(client)
        await provider.wait('response.create')

        assert not await handle_chat_message(nav, make_message('/start'))
        assert not await handle_chat_message(nav, make_message('in a group', chat_type='group'))

        assert await handle_chat_message(nav, make_message('Hello from the chat'))
        item = (await provider.wait('conversation.item.create'))['item']
        assert item['content'] == [{'type': 'input_text', 'text': 'Hello from the chat'}]
        await provider.wait('response.create')

        assert await handle_chat_message(nav, make_message(photo='cat'))
        item = (await provider.wait('conversation.item.create'))['item']
        assert base64.b64decode(item['content'][0]['image_url'].split(',')[1]).endswith(b'cat')
        assert nav.bot.reactions == [7]

        for text in ('It is ', 'a cat.'):
            await provider.send('response.output_audio_transcript.delta', delta=text)
        await provider.send('response.done')
        await until(lambda: any('It is a cat.' in x for x in nav.bot.sent))

        await page.close()
        await until(lambda: any('📞' in x for x in nav.bot.sent) and not call_session.active_calls)
        messages = conversation_store.conversations[1].messages
        assert [x.role.value for x in messages] == ['user', 'assistant']
        assert 'Hello from the chat' in messages[0].content and 'image_id' in messages[0].content
        assert messages[1].content == 'It is a cat.'
        # It is not lost if the bot is restarted before the next message
        name, = os.listdir(conversation_store.CONV_PATH)
        with open(os.path.join(conversation_store.CONV_PATH, name), encoding='utf-8') as fh:
            saved = fh.read()
        assert name.startswith('1_') and 'Hello from the chat' in saved and 'It is a cat.' in saved
        assert not await handle_chat_message(nav, make_message('the call is over'))
    run(monkeypatch, scenario)


def test_memory_is_saved_by_the_model_itself(monkeypatch):
    async def scenario(client, provider):
        conversation = conversation_store.get_conversation(1)
        conversation.set_config_param('memory', True)
        conversation.memory = {}
        saved = []
        monkeypatch.setattr(conversation, 'save_memory', lambda: saved.append(dict(conversation.memory)))
        page, _ = await start(client)
        session = (await provider.wait('session.update'))['session']
        assert [x['name'] for x in session['tools']] == ['ask_helper', 'remember']

        for arguments, result in (('{"key": "dog", "value": "Rex"}', 'saved'), ('{"key": "a b", "value": "x"}', 'ERROR'), ('[', 'ERROR')):
            await provider.send('response.function_call_arguments.done', name='remember', call_id='c1', arguments=arguments)
            item = (await provider.wait('conversation.item.create'))['item']
            assert item['call_id'] == 'c1' and item['output'].startswith(result)
        assert saved == [{'dog': 'Rex'}]
        await page.close()
        await until(lambda: not call_session.active_calls)
    run(monkeypatch, scenario)


def test_role_memory_and_history_get_into_the_call(monkeypatch):
    async def scenario(client, provider):
        conversation = conversation_store.get_conversation(1)
        conversation.set_config_param('system_prompt', 'You are a pirate')
        conversation.set_config_param('memory', True)
        conversation.memory = {'city': 'Limassol'}
        conversation.add_message(MessageRole.USER, 'My ship is called Aurora')
        for kind, params in (('IMAGE', {'image_id': 'abc'}), ('DOCUMENT', {'file_name': 'map.pdf'})):
            conversation.add_message(MessageRole.USER, 'base64', MessageType[kind], **params)
        conversation.add_message(MessageRole.ASSISTANT, 'x' * 15_000)
        page, _ = await start(client)
        prompt = (await provider.wait('session.update'))['session']['instructions']
        assert all(x in prompt for x in ('You are a pirate', 'Limassol', 'Aurora', 'voice call'))
        assert '[photo, image_id: abc' in prompt and '[PDF "map.pdf"' in prompt and 'base64' not in prompt
        await page.close()
        await provider.closed.wait()
        await until(lambda: not call_session.active_calls)
    run(monkeypatch, scenario)


@pytest.mark.parametrize('hang_up', [False, True])
def test_slow_task(monkeypatch, hang_up):
    monkeypatch.setattr(call_session, 'SLOW_TASK', .05)
    ready = []

    async def ask(self, request, context):
        await until(lambda: ready)
        return 'The video is in the chat'
    monkeypatch.setattr(live_call.LiveCall, '_ask_llm', ask)

    async def scenario(client, provider):
        page, _ = await start(client)
        await provider.wait('response.create')
        await provider.send('response.function_call_arguments.done', call_id='c1', arguments='{"request": "video"}')
        item = (await provider.wait('conversation.item.create'))['item']
        assert item['type'] == 'function_call_output' and item['output'] == live_call.SLOW_ANSWER
        if hang_up:
            await page.close()
            await until(lambda: not call_session.active_calls)
        ready.append(True)
        if hang_up:
            await until(lambda: any('The video is in the chat' in x for x in provider.nav.bot.sent))
        else:
            item = (await provider.wait('conversation.item.create'))['item']
            assert 'The video is in the chat' in item['content'][0]['text']
            await page.close()
        await until(lambda: not call_session.active_calls and not call_session.running_tasks)
    run(monkeypatch, scenario)


def test_tools_of_the_helper_are_shown_in_the_chat(monkeypatch):
    monkeypatch.setattr(live_call_chat, 'PHRASE_PAUSE', .1)
    ready = asyncio.Event()

    async def ask(self, request, context):
        await context.status_callback('web_search')
        await ready.wait()
        return 'It is sunny'
    monkeypatch.setattr(live_call.LiveCall, '_ask_llm', ask)

    async def scenario(client, provider):
        bot = provider.nav.bot
        page, _ = await start(client)
        chat = call_session.active_calls[1].chat
        await provider.send('response.function_call_arguments.done', call_id='c1', arguments='{"request": "weather"}')
        await until(lambda: any('web_search' in x for x in bot.drafts))
        sender = chat.sender
        await asyncio.sleep(.3)
        assert chat.sender is sender  # a pause in the speech doesn't close it

        # The status comes back after the words said meanwhile
        await provider.send('response.output_audio_transcript.delta', delta='Let me check')
        await until(lambda: 'Let me check' in bot.sent)
        await until(lambda: chat.sender and chat.sender.status == 'web_search')

        # The draft is closed at once, otherwise it would turn into "Thinking…"
        monkeypatch.setattr(live_call_chat, 'PHRASE_PAUSE', 60)
        ready.set()
        await until(lambda: not chat.status and not chat.sender)
        assert bot.sent == ['Let me check']
        await page.close()
        await until(lambda: not call_session.active_calls)
    run(monkeypatch, scenario)


def test_log(monkeypatch, caplog):
    """Everything what the model does or fails to do can be found in the log"""
    fake_llm(monkeypatch, '')

    async def scenario(client, provider):
        conversation = conversation_store.get_conversation(1)
        conversation.set_config_param('memory', True)
        conversation.memory = {}
        monkeypatch.setattr(conversation, 'save_memory', lambda: None)
        page, _ = await start(client)
        tools = {x['name']: x['description'] for x in (await provider.wait('session.update'))['session']['tools']}
        assert 'for reminders, tasks, notes and lists call ask_helper' in tools['remember']
        for name, arguments in (
            ('remember', '{"key": "task", "value": "fix notes"}'), ('remember', '['), ('ask_helper', '{"request": "add a task"}'), ('ask_helper', '[')
        ):
            await provider.send('response.function_call_arguments.done', name=name, call_id='c1', arguments=arguments)
            output = (await provider.wait('conversation.item.create'))['item']['output']
            assert name == 'ask_helper' or 'ERROR' in output or 'it is not created yet' in output
        await provider.send('response.done', response={'status': 'failed', 'status_details': {'error': 'quota'}})
        await provider.send('some.new.event')
        await until(lambda: call_session.active_calls[1].unhandled)
        await page.close()
        await until(lambda: not call_session.active_calls)
        await asyncio.sleep(.05)
    with caplog.at_level(logging.INFO, logger='bot'):
        run(monkeypatch, scenario)
    for text in (
        'has started', 'saved to the memory: {"key": "task"', 'has not saved to the memory', 'Task of a live call: add a task',
        'has given no answer', 'without a request', 'is failed: {"error": "quota"}', 'the user has hung up', "'some.new.event': 1"
    ):
        assert text in caplog.text, text


def test_secrets_are_masked(monkeypatch, caplog):
    async def ask(call, request, context):
        return 'The network Home has got 12345678' if 'Wi-Fi' in request else 'It is sunny'
    monkeypatch.setattr(live_call.LiveCall, '_ask_llm', ask)
    call = live_call.LiveCall.__new__(live_call.LiveCall)
    with caplog.at_level(logging.INFO, logger='bot'):
        assert '12345678' in asyncio.run(call._do_task('QR code for Wi-Fi Home, 12345678 is the password', ToolContext()))
        asyncio.run(call._do_task('What is the weather?', ToolContext()))
    assert '12345678' not in caplog.text and '*** Wi-Fi *** password ***' in caplog.text
    assert 'What is the weather?' in caplog.text and 'It is sunny' in caplog.text


@pytest.mark.parametrize('text,masked', [
    ('PASSWORD_hunter2', '*** PASSWORD ***'), ('tokenabc123', '*** token ***'), ('homewifi2024', '*** wifi ***'),
    ('ключ123', '*** ключ ***'), ('my pin: 1234', '*** pin ***'),
])
def test_secret_joined_to_the_word_is_masked(text, masked):
    assert mask_secrets(text) == masked


@pytest.mark.parametrize('text', [
    'пароль от вайфая солнце', 'κωδικός: солнце', 'мой пин солнце', 'My PASSWORDS: солнце',
    'пинкод солнце', 'pincode солнце', 'pin_code: солнце', 'db_pwd=солнце',
    json.dumps({'value': 'пароль'}) + ' солнце', json.dumps(json.dumps({'value': 'пароль'})) + ' солнце'
])
def test_words_about_secrets(text):
    assert 'солнце' not in mask_secrets(text) and mask_secrets('Shopping: a monkey') == 'Shopping: a monkey'


def test_long_run_of_backslashes_is_fast():
    started = time.monotonic()
    text = '\\' * 100_000
    assert mask_secrets(text) == text
    assert time.monotonic() - started < 2  # it was 26 seconds


def test_split_update():
    assert live_call.split_update(' short ') == ['short'] and live_call.split_update('') == []
    parts = live_call.split_update('Sentence number one. ' * 200)
    assert len(parts) == live_call.MAX_UPDATES and all(len(x) <= live_call.UPDATE_LENGTH for x in parts)
    assert all(x.endswith('.') for x in parts)


@pytest.mark.parametrize('model', [GEMINI, GROK, GPT])
def test_tapped_circle_drops_the_rest_of_the_answer(monkeypatch, model):
    monkeypatch.setattr(live_call, 'ANSWER_GAP', .3)
    is_gpt = model == GPT
    prefix = 'session' if is_gpt else 'response'

    async def scenario(client, provider):
        async def play(sound):
            await provider.send(f'{prefix}.output_audio.delta', item_id='a', delta=base64.b64encode(sound).decode())

        page, _ = await start(client, model=model)
        if not is_gpt:
            await provider.send('response.created')
            assert (await page.receive_json())['type'] == 'answer'
        await play(AUDIO)
        assert await page.receive_bytes() == AUDIO
        await page.send_str('{"type":"interrupt"}')
        assert (await page.receive_json())['type'] == 'interrupted'
        await play(b'old!')
        await play(b'old!')
        if is_gpt:
            await asyncio.sleep(.4)
        else:
            await provider.send('response.done')
            await provider.send('response.created')
        await play(AUDIO)
        assert (await page.receive_json())['type'] == 'answer'
        assert await page.receive_bytes() == AUDIO
        if not is_gpt:
            # Nothing is being said, so there is nothing to skip in the next answer
            await provider.send('response.done')
            await until(lambda: call_session.active_calls[1].quiet.is_set())
            await page.send_str('{"type":"interrupt"}')
            assert (await page.receive_json())['type'] == 'interrupted'
            await play(AUDIO)
            assert await page.receive_bytes() == AUDIO
        await page.close()
        await until(lambda: not call_session.active_calls)
    run(monkeypatch, scenario)


def test_tap_in_silence_does_not_mute_gpt_live(monkeypatch):
    monkeypatch.setattr(live_call, 'ANSWER_GAP', .3)

    async def scenario(client, provider):
        async def play(sound):
            await provider.send('session.output_audio.delta', delta=base64.b64encode(sound).decode())

        async def tap():
            await page.send_str('{"type":"interrupt"}')
            assert (await page.receive_json())['type'] == 'interrupted'

        page, _ = await start(client, model=GPT)
        await tap()  # nothing has been said yet
        await play(AUDIO)
        assert await page.receive_bytes() == AUDIO
        await asyncio.sleep(.4)
        await tap()
        await play(AUDIO)
        assert await page.receive_bytes() == AUDIO

        # An answer without pauses is not skipped forever
        monkeypatch.setattr(live_call, 'SKIP_LIMIT', .2)
        monkeypatch.setattr(live_call, 'ANSWER_GAP', 10)
        await tap()
        await play(b'old!')
        await asyncio.sleep(.3)
        await play(AUDIO)
        assert (await page.receive_json())['type'] == 'answer'
        assert await page.receive_bytes() == AUDIO
        await page.close()
        await until(lambda: not call_session.active_calls)
    run(monkeypatch, scenario)


def test_tasks_are_limited(monkeypatch):
    ready = []

    async def ask(self, request, context):
        await until(lambda: ready)
        return 'Done'
    monkeypatch.setattr(live_call.LiveCall, '_ask_llm', ask)

    async def scenario(client, provider):
        page, _ = await start(client)
        for number in range(call_session.MAX_TASKS + 1):
            await provider.send('response.function_call_arguments.done', call_id=str(number), arguments='{"request": "x"}')
        item = (await provider.wait('conversation.item.create'))['item']
        assert item['call_id'] == str(call_session.MAX_TASKS) and item['output'] == call_session.TOO_MANY_TASKS
        ready.append(True)
        for _ in range(call_session.MAX_TASKS):
            assert (await provider.wait('conversation.item.create'))['item']['output'] == 'Done'
        await page.close()
        await until(lambda: not call_session.active_calls and not call_session.running_tasks)
    run(monkeypatch, scenario)
