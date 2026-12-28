"""The agent of Interests: the token, the reference of the API and the requests"""
import asyncio
import functools
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

import config
from lib import interests, user_settings
from lib.interests import (
    ALLOWED_PATH_RE, InterestsReadTool, InterestsWriteTool, SubAgentInterestsTool, build_reference, get_token
)
from lib.llm import ConversationManager
from lib.structs import ToolError
from llm_module import LLMRouter
from telebot_nav import TeleBotNav
from test_user_roles import Chat
from lib.tool_context import ToolContext


TOKEN = 'int_' + 'a' * 43
OPENAPI = {
    'paths': {
        '/api/links/{link_id}': {'put': {
            'description': 'Change it.\n\nDetails', 'parameters': [
                {'name': 'link_id', 'in': 'path', 'schema': {'type': 'integer'}},
                {'name': 'tag', 'in': 'query', 'schema': {'type': 'array', 'items': {'type': 'string'}, 'default': []}}
            ],
            'requestBody': {'content': {'application/json': {'schema': {'$ref': '#/components/schemas/Link'}}}}
        }},
        '/api/tokens': {'get': {}}, '/api/notes/reveal': {'post': {}}
    },
    'components': {'schemas': {'Link': {'required': ['url'], 'properties': {
        'url': {'type': 'string'}, 'title': {'anyOf': [{'type': 'string'}, {'type': 'null'}]}
    }}}}
}


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(user_settings, 'SETTINGS_PATH', str(tmp_path))
    monkeypatch.setattr(user_settings, '_cache', {})
    monkeypatch.setattr(interests, '_reference', None)
    requests = []

    async def handle(request):
        requests.append((request.method, request.path_qs, await request.text()))
        if request.headers['Authorization'] != f'Bearer {TOKEN}':
            return web.json_response({'detail': 'no'}, status=401)
        if request.path == '/api/links/1':
            return web.HTTPFound('/api/links/2')
        if request.path == '/api/links/3':
            return web.Response(status=204)
        return web.json_response({'/api/auth/me': {'username': 'max'}, '/api/openapi.json': OPENAPI}.get(request.path, {}))

    def run(func):
        """Everything is done in one loop with the server"""
        async def scenario():
            application = web.Application()
            application.router.add_route('*', '/{path:.*}', handle)
            async with TestServer(application) as server:
                monkeypatch.setattr(config, 'INTERESTS_BASE_URL', str(server.make_url('')) , raising=False)
                return await func()
        return asyncio.run(scenario())
    return SimpleNamespace(run=run, requests=requests)


def test_paths():
    for path in ('/api/games/list', '/api/books/openlibrary/OL1W', '/api/notes/5/archive', '/api/config', '/api/notes'):
        assert ALLOWED_PATH_RE.fullmatch(path)
    for path in (
        '/api/tokens', '/api/admin/users', '/api/auth/password', '/api/notes/reveal', '/api/notes/vault/reset',
        '/api/notes/./reveal', '/api/notes/./vault/reset', '/api/games/../tokens', '/api/games/.',
        '/api/games/%2e%2e/tokens', '/api/games?x=1', '//evil.com/api/games', '/api/games@evil.com', '/api/gamesx'
    ):
        assert not ALLOWED_PATH_RE.fullmatch(path)


def test_reference():
    assert build_reference(OPENAPI) == (
        'PUT /api/links/{link_id}\n  Change it.\n  query: tag?: [string]\n  body: {url: string, title?: string|null}'
    )


def test_requests(app):
    user_settings.set_setting(1, 'interests_token', TOKEN)
    read, write = (
        lambda params, tool=tool: tool.execute(None, params, ToolContext(user_id=1))
        for tool in (InterestsReadTool(), InterestsWriteTool())
    )

    async def scenario():
        query = {'archived': True, 'tag': ['a', 'b'], 'q': None}
        await read({'path': '/api/notes/list', 'query': query})
        assert await write({'method': 'put', 'path': '/api/links/3', 'body': {'title': 'я'}}) == 'done'
        await write({'method': 'PUT', 'path': '/api/links/3', 'query': {'tag': ['a']}, 'body': {}})
        for params, error in (
            ({'path': '/api/games/../tokens'}, 'not available'), ({'path': '/api/games', 'query': 'x'}, 'JSON objects'),
            ({'path': '/api/links/1'}, 'answered 302')  # the token is not sent anywhere else
        ):
            with pytest.raises(ToolError, match=error):
                await read(params)
        with pytest.raises(ToolError, match='method'):
            await write({'method': 'GET', 'path': '/api/games'})
        user_settings.set_setting(1, 'interests_token', 'int_old')
        with pytest.raises(ToolError, match='does not accept the token'):
            await read({'path': '/api/games/list'})
    app.run(scenario)
    assert app.requests[0][1] == '/api/notes/list?archived=true&tag=a&tag=b' and len(app.requests) == 5
    assert app.requests[2][:2] == ('PUT', '/api/links/3?tag=a')


def test_agent_knows_the_api(app):
    tool, manager = SubAgentInterestsTool(), ConversationManager()
    params = ToolContext(user_id=1)
    assert not tool.is_enabled(manager, params)
    user_settings.set_setting(1, 'interests_token', TOKEN)
    assert tool.is_enabled(manager, params) and not tool.is_enabled(manager, ToolContext(user_id=2))
    prompt = app.run(lambda: tool.get_system_prompt(params))
    assert 'PUT /api/links/{link_id}' in prompt and '{url}' not in prompt and TOKEN not in prompt
    assert 'yearly' in prompt and '/api/notes/calendar' in prompt and 'anchor_at' in prompt  # periodic tasks
    assert ALLOWED_PATH_RE.fullmatch('/api/notes/calendar')


def test_connecting(app):
    chat = Chat()
    chat.set_next_handler = functools.partial(TeleBotNav.set_next_handler, chat)
    message = chat.make_message(True)

    async def press(title):
        await next(y for x, y in chat.buttons.items() if title in x)(chat, chat.make_message(True))

    async def send(text):
        await chat.state.pop('next_handler')(chat, chat.make_message(False, text=text))

    async def scenario():
        await LLMRouter.show_chat_options(chat, message)
        await press('Capabilities')
        await press('Interests ❌')
        await press('token')
        await LLMRouter.show_chat_options(chat, message)  # the user has changed their mind
        assert 'next_handler' not in chat.state
        await press('Capabilities')
        await press('Interests ❌')
        await press('token')
        # After a mistake the next message is still a secret
        for text, answer in (('hello', 'not a token'), (TOKEN + 'b', 'does not accept'), (TOKEN, 'Connected as max')):
            assert chat.state['is_next_secret']
            await send(text)
            assert answer in chat.text and 'int_a' not in chat.text
        assert 'next_handler' not in chat.state
        assert len([x for x in chat.bot.sent if x[0] == 'delete_message']) == 3
        await press('Back')
        assert any('Interests ✅' in x for x in chat.buttons)
        user_settings._cache.clear()
        assert get_token(1) == TOKEN  # it is saved
        tool, manager = SubAgentInterestsTool(), ConversationManager()
        await press('Interests')
        await press('Switch off')
        assert 'switched off' in chat.text and get_token(1) == TOKEN
        assert not tool.is_enabled(manager, ToolContext(user_id=1))
        await press('Back')
        assert any('Interests ❌' in x for x in chat.buttons)
        user_settings._cache.clear()
        await press('Interests')
        await press('Switch on')
        assert 'Status: connected' in chat.text and tool.is_enabled(manager, ToolContext(user_id=1))
        await press('Switch off')
        await press('token')
        await send(TOKEN)
        assert tool.is_enabled(manager, ToolContext(user_id=1))  # a new token is meant to be used
        await press('Remove token')
        assert not get_token(1) and not tool.is_enabled(manager, ToolContext(user_id=1))
        assert not any('Switch' in title and handler for title, handler in chat.buttons.items())
    app.run(scenario)
