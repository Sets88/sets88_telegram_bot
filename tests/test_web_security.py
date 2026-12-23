import asyncio
import json
import socket
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import webapp_server
from lib import net_guard, webapp_auth
from telebot_nav import TeleBotNav


APP_ID = '1_aaaa-bbbb'


def make_init_data(user_id=1, name='Bob', age=0):
    params = {
        'auth_date': str(int(time.time()) - age),
        'user': json.dumps({'id': user_id, 'first_name': name}),
    }
    return urlencode({**params, 'hash': webapp_auth._sign(params, webapp_auth.TELEGRAM_KEY)})


def test_init_data():
    assert webapp_auth.validate_init_data(make_init_data())['id'] == 1
    assert webapp_auth.validate_init_data(make_init_data() + '0') is None
    assert webapp_auth.validate_init_data('') is None


def test_user_id_can_not_be_injected_by_name():
    user = webapp_auth.validate_init_data(make_init_data(1, '%22,%22id%22:2,%22a%22:%22'))
    assert user['id'] == 1


def test_credentials_expire():
    assert webapp_auth.validate_init_data(make_init_data(age=webapp_auth.MAX_AUTH_AGE + 10)) is None
    assert webapp_auth.validate_init_data(make_init_data(age=-3600)) is None


def test_app_token_is_not_init_data():
    token = webapp_auth.create_app_token(make_init_data(), APP_ID)
    user, app_id = webapp_auth.validate_app_token(token)
    assert (user['id'], app_id) == (1, APP_ID)
    assert webapp_auth.validate_init_data(token) is None
    assert webapp_auth.validate_app_token(make_init_data()) is None


def run_with_client(tmp_path, scenario):
    async def main():
        server = webapp_server.WebAppServer(None)
        server.apps_path = tmp_path
        (tmp_path / APP_ID).mkdir()
        (tmp_path / APP_ID / 'index.html').write_text('<!DOCTYPE html><html><head></head><body>app</body></html>')
        async with TestClient(TestServer(server.app)) as client:
            await scenario(client)
    asyncio.run(main())


def auth(user_id=1, app_id=APP_ID):
    return {'X-Telegram-Init-Data': webapp_auth.create_app_token(make_init_data(user_id), app_id)}


def test_app_settings(tmp_path):
    async def scenario(client):
        url = f'/api/settings/set?app_id={APP_ID}'
        body = {'key': 'note', 'value': 'private'}
        assert (await client.post(url, json=body, headers=auth())).status == 200

        response = await client.get(f'/api/settings/get?app_id={APP_ID}', headers=auth())
        assert await response.json() == {'note': 'private'}

        # Not available as a file, to other apps, users and by raw initData
        assert (await client.get(f'/apps/{APP_ID}/1.json')).status == 404
        assert (await client.get(f'/api/settings/get?app_id={APP_ID}', headers=auth(app_id='1_other'))).status == 403
        assert (await client.post(url, json=body, headers=auth(999))).status == 403
        raw = {'X-Telegram-Init-Data': make_init_data()}
        assert (await client.post(url, json=body, headers=raw)).status == 401

    run_with_client(tmp_path, scenario)


def test_app_is_sandboxed(tmp_path):
    async def scenario(client):
        host = await client.get(f'/apps/{APP_ID}/index.html')
        assert host.status == 200 and 'iframe' in await host.text()

        frame = await client.get(f'/apps/{APP_ID}/frame')
        text = await frame.text()
        policy = frame.headers['Content-Security-Policy']
        assert 'sandbox allow-scripts' in policy and 'allow-same-origin' not in policy
        assert text.startswith('<!DOCTYPE html><html><head><script>') and 'app</body>' in text
        assert (await client.get('/apps/1_missing/index.html')).status == 404

    run_with_client(tmp_path, scenario)


def test_empty_allowlist_means_open_bot(monkeypatch):
    assert not webapp_auth.is_user_allowed(999)
    monkeypatch.setattr(webapp_auth.config, 'ALLOWED_USER_IDS', {})
    assert webapp_auth.is_user_allowed(999)


def test_handler_error_is_readable_by_sandboxed_app(tmp_path):
    async def scenario(client):
        # A JSON list has no .get(), so the handler crashes
        response = await client.post('/api/llm', json=[1], headers=auth())
        assert response.status == 500
        assert response.headers['Access-Control-Allow-Origin'] == '*'
        assert await response.json() == {'error': 'Internal server error'}

    run_with_client(tmp_path, scenario)


@pytest.mark.parametrize('system,expected', [
    ('', webapp_server.DEFAULT_SYSTEM_PROMPT), (None, webapp_server.DEFAULT_SYSTEM_PROMPT), ('Custom', 'Custom'),
])
def test_user_system_prompt_is_not_exposed(monkeypatch, system, expected):
    params = {'system_prompt': 'private'}

    class Conversation:
        def invoke_subagent(self):
            return self

        def set_config_param(self, name, value):
            params[name] = value

        def add_message(self, *args, **kwargs):
            pass

        async def make_request(self, **kwargs):
            yield 'ok'

    monkeypatch.setitem(sys.modules, 'llm_module', SimpleNamespace(
        conversations={1: Conversation()}, AVAILABLE_LLM_MODELS={}
    ))
    # The real modules need API keys from the config
    monkeypatch.setitem(sys.modules, 'lib.llm', SimpleNamespace(
        MessageRole=SimpleNamespace(USER='user', ASSISTANT='assistant')
    ))
    monkeypatch.setitem(sys.modules, 'lib.permissions', SimpleNamespace(is_llm_model_allowed=None))
    messages = [{'role': 'user', 'content': 'Hi'}]
    assert asyncio.run(webapp_server._llm_complete(None, 1, messages, system)) == 'ok'
    assert params['system_prompt'] == expected


@pytest.mark.parametrize('address,public', [
    ('8.8.8.8', True), ('2606:4700:4700::1111', True),
    ('127.0.0.1', False), ('10.0.0.1', False), ('172.17.0.1', False), ('169.254.169.254', False),
    ('0.0.0.0', False), ('::1', False), ('::ffff:127.0.0.1', False), ('64:ff9b::7f00:1', False),
    ('fe80::1%en0', False), ('224.0.0.1', False),
])
def test_is_public_ip(address, public):
    assert net_guard.is_public_ip(address) is public


@pytest.mark.parametrize('url', [
    'http://127.0.0.1:{port}/', 'http://localhost:{port}/', 'http://[::1]:{port}/',
    'http://127.1:{port}/', 'http://2130706433:{port}/', 'file:///etc/passwd',
])
def test_internal_urls_are_refused(url):
    async def main():
        hits = []

        async def handler(request):
            hits.append(request.path)
            return web.Response(text='internal')

        app = web.Application()
        app.router.add_get('/', handler)
        async with TestServer(app) as server:
            with pytest.raises(Exception):
                await net_guard.fetch_public_url(url.format(port=server.port))
        assert not hits
    asyncio.run(main())


def test_redirect_and_size_limit(monkeypatch):
    async def main():
        async def redirect(request):
            raise web.HTTPFound('http://169.254.169.254/latest/')

        async def big(request):
            return web.Response(body=b'x' * 2000)

        app = web.Application()
        app.router.add_get('/redirect', redirect)
        app.router.add_get('/big', big)
        async with TestServer(app) as server:
            real = net_guard.is_public_ip
            monkeypatch.setattr(net_guard, 'is_public_ip', lambda x: x == '127.0.0.1' or real(x))
            base = f'http://127.0.0.1:{server.port}'
            with pytest.raises(net_guard.BlockedAddressError):
                await net_guard.fetch_public_url(base + '/redirect')
            with pytest.raises(ValueError):
                await net_guard.fetch_public_url(base + '/big', max_size=1000)
            assert await net_guard.fetch_public_url(base + '/big') == (200, b'x' * 2000)
    asyncio.run(main())


def test_blocking_guard():
    assert socket.getaddrinfo('127.0.0.1', 80)
    with net_guard.public_addresses_only():
        with pytest.raises(socket.gaierror):
            socket.getaddrinfo('127.0.0.1', 80)
    assert socket.getaddrinfo('127.0.0.1', 80)


def test_buttons_check_access():
    pressed = []

    class Bot:
        def __getattr__(self, name):
            async def call(*args, **kwargs):
                pass
            return call

        def retrieve_data(self, *args):
            class Data:
                async def __aenter__(self):
                    return {}

                async def __aexit__(self, *args):
                    pass
            return Data()

    async def handler(botnav, message):
        pressed.append(botnav.get_user(message).id)

    async def main():
        nav = TeleBotNav('1:dummy', access_checker=lambda user_id: user_id == 1)
        nav.bot = Bot()
        nav.buttons['key'] = handler
        for user_id in (999, 1):
            await nav.callback_query_handler(SimpleNamespace(
                id='1', data='key', from_user=SimpleNamespace(id=user_id),
                message=SimpleNamespace(chat=SimpleNamespace(id=-5))
            ))
    asyncio.run(main())
    assert pressed == [1]
