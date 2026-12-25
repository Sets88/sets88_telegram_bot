"""The whole way of a call: the page, the server of the bot and a fake OpenRouter"""
import asyncio
import base64
import json

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import config
import webapp_server
from lib import live_call
from live_call_module import LiveCallWebApp
from test_web_security import make_init_data


AUDIO = b'\x01\x02' * 960
PHOTO = 'data:image/jpeg;base64,' + base64.b64encode(b'\xff\xd8\xff\xe0jpeg').decode()
GEMINI, GPT = live_call.CALL_TYPES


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
        LiveCallWebApp(server.app)
        async with TestServer(app) as upstream, TestClient(TestServer(server.app)) as client:
            monkeypatch.setattr(live_call, 'LIVE_URL', str(upstream.make_url('/realtime')))
            async with asyncio.timeout(10):
                await scenario(client, provider)
        assert not live_call.active_calls
    monkeypatch.setattr(config, 'USER_PERMISSIONS', {'1': {'can_use_live_calls': True}, 'default': {}})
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

    async def ask(self, request):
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
        assert event['photos'] and provider.model == GEMINI
        assert 'Greet' in (await provider.wait('response.create'))['response']['instructions']

        await page.send_bytes(AUDIO)
        assert base64.b64decode((await provider.wait('input_audio_buffer.append'))['audio']) == AUDIO
        await page.send_str('{}')
        await page.send_json({'photo': 'data:image/jpeg;base64,' + base64.b64encode(b'<html>').decode()})
        await page.send_json({'photo': PHOTO})
        item = (await provider.wait('conversation.item.create'))['item']
        assert item['content'] == [{'type': 'input_image', 'image_url': PHOTO}]

        await provider.send('error', error={'code': 'session_option_ignored'})  # not fatal
        await provider.send('response.output_audio.delta', delta=base64.b64encode(AUDIO).decode())
        assert await page.receive_bytes() == AUDIO
        await provider.send('response.created')
        assert (await page.receive_json())['type'] == 'answer'
        await provider.send('input_audio_buffer.speech_started')
        assert (await page.receive_json())['type'] == 'interrupted'
        await provider.send('conversation.item.input_audio_transcription.completed', transcript='Weather?')
        assert await page.receive_json() == {'type': 'transcript', 'speaker': 'user', 'text': 'Weather?'}

        await provider.send('response.function_call_arguments.done', call_id='c1', arguments='{"request": "weather"}')
        assert [(await page.receive_json())['active'] for _ in range(2)] == [True, False]
        item = (await provider.wait('conversation.item.create'))['item']
        assert item == {'type': 'function_call_output', 'call_id': 'c1', 'output': 'It is 14 degrees'}
        assert questions[0][0] == 'weather' and 'Weather?' in questions[0][1][-1][1]

        await page.close()
        await provider.closed.wait()  # otherwise the call would be still paid
        await asyncio.sleep(.05)
    run(monkeypatch, scenario)


def test_gpt_live(monkeypatch):
    fake_llm(monkeypatch, RuntimeError('no llm'))

    async def scenario(client, provider):
        page, event = await start(client, model=GPT)
        assert not event['photos'] and provider.model == GPT
        await page.send_json({'photo': PHOTO})  # is ignored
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
    monkeypatch.setattr(live_call if hasattr(live_call, name) else config, name, value)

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
        models = await (await client.get('/call/api/models')).json()
        assert [x['id'] for x in models] == [GEMINI, GPT] and all(x['voices'] for x in models)
        assert (await client.get('/call/worklet.js')).status == 200
    run(monkeypatch, scenario)


def test_split_update():
    assert live_call.split_update(' short ') == ['short'] and live_call.split_update('') == []
    parts = live_call.split_update('Sentence number one. ' * 200)
    assert len(parts) == live_call.MAX_UPDATES and all(len(x) <= live_call.UPDATE_LENGTH for x in parts)
    assert all(x.endswith('.') for x in parts)
