"""Real telebot client talks to a local server instead of api.telegram.org"""
import asyncio
import json
import random
import re
import zlib
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from telebot import asyncio_helper
from telebot.async_telebot import AsyncTeleBot

from lib import telegram_reply, user_settings
from lib.agents import ShowChartAgentTool, ShowWidgetAgentTool
from lib.structs import ToolError
from lib.telegram_format import close_fence, get_open_fence, prepare_rich_markdown, split_text
from lib.telegram_reply import ReplySender, stop_generation
from lib import widgets
from lib.widgets import CHART_TYPES, check_widget_html, prepare_chart


class Telegram:
    def __init__(self):
        self.calls = []
        self.errors = {}  # method -> list of answers, the last one is repeated

    async def handle(self, request):
        method = request.match_info['method']
        data = dict(await request.post()) or dict(request.query)
        if isinstance(data.get('rich_message'), str):
            data['rich_message'] = json.loads(data['rich_message'])
        if 'photo' in data:
            data['photo'] = data['photo'].file.read()
        self.calls.append((method, data))
        errors = self.errors.get(method)
        if errors:
            error = errors.pop(0) if len(errors) > 1 else errors[0]
            if error:
                return web.json_response({'ok': False, **error})
        if method.endswith('Draft'):
            return web.json_response({'ok': True, 'result': True})
        return web.json_response({'ok': True, 'result': {
            'message_id': len(self.calls), 'date': 0, 'chat': {'id': 1, 'type': 'private'}, 'text': 'x'
        }})

    def get(self, method):
        return [data for name, data in self.calls if name == method]


NOT_ALLOWED = {'error_code': 400, 'description': 'Bad Request: INPUT_MEDIA_WIDGET_NOT_ALLOWED'}
BAD_REQUEST = {'error_code': 400, 'description': 'Bad Request: can not parse'}
TOO_MANY = {'error_code': 429, 'description': 'Too Many Requests', 'parameters': {'retry_after': 0}}


@pytest.fixture
def telegram(monkeypatch):
    monkeypatch.setattr(widgets, '_blocked_until', 0.0)
    server = Telegram()

    def run(scenario):
        async def main():
            app = web.Application()
            app.router.add_route('*', '/bot{token}/{method}', server.handle)
            async with TestServer(app) as test_server:
                url = str(test_server.make_url('/')).rstrip('/')
                monkeypatch.setattr(asyncio_helper, 'API_URL', url + '/bot{0}/{1}')
                bot = AsyncTeleBot('1:dummy')
                try:
                    return await scenario(bot)
                finally:
                    await bot.close_session()
        return asyncio.run(main())

    server.run = run
    return server


def settings(**kwargs):
    return {**user_settings.DEFAULT_SETTINGS, 'draft_interval': 0.05, **kwargs}


def test_streaming_with_rich_messages(telegram):
    async def scenario(bot):
        async with ReplySender(bot, 1, settings()) as sender:
            await asyncio.sleep(0.1)
            await sender.feed('# Title\n\n```python\nx = 1')
            await asyncio.sleep(0.15)
            await sender.set_status('show_chart')
            await asyncio.sleep(0.15)
            await sender.feed('\n```\n<div> ![a](https://evil/?q=1)')
            await sender.finish()
        count = len(telegram.calls)
        await asyncio.sleep(0.2)
        assert len(telegram.calls) == count

    telegram.run(scenario)
    drafts = telegram.get('sendRichMessageDraft')
    assert 'tg-thinking' in drafts[0]['rich_message']['html']
    assert drafts[1]['rich_message']['markdown'] == '# Title\n\n```python\nx = 1\n```'
    assert 'show_chart' in drafts[-1]['rich_message']['markdown']
    assert len({x['draft_id'] for x in drafts}) == 1 and drafts[0]['can_stop'] == 'True'
    final = telegram.get('sendRichMessage')
    assert [x['rich_message']['markdown'] for x in final] == [
        '# Title\n\n```python\nx = 1\n```\n&lt;div> [a](https://evil/?q=1)'
    ]
    assert telegram.calls[-1][0] == 'sendRichMessage'
    assert not telegram_reply._active


@pytest.mark.parametrize('kwargs,is_private,draft', [
    ({'streaming': False}, True, None), ({}, False, None), ({'rich_messages': False}, True, 'sendMessageDraft'),
])
def test_features_can_be_disabled(telegram, kwargs, is_private, draft):
    async def scenario(bot):
        async with ReplySender(bot, 1, settings(**kwargs), is_private=is_private) as sender:
            await sender.feed('**hi**')
            await asyncio.sleep(0.1)
            await sender.finish()

    telegram.run(scenario)
    assert {x for x, _ in telegram.calls if x.endswith('Draft')} == ({draft} if draft else set())
    if 'rich_messages' in kwargs:
        assert telegram.get('sendMessage')[0]['parse_mode'] == 'MarkdownV2'
        assert not telegram.get('sendRichMessage')


def test_fallbacks(telegram):
    telegram.errors = {
        'sendRichMessage': [TOO_MANY, BAD_REQUEST], 'sendMessage': [BAD_REQUEST, None],
        'sendRichMessageDraft': [BAD_REQUEST], 'sendMessageDraft': [BAD_REQUEST]
    }

    async def scenario(bot):
        async with ReplySender(bot, 1, settings()) as sender:
            await sender.feed('**text**')
            await asyncio.sleep(0.4)
            assert not sender.shows_progress
            await sender.finish()

    telegram.run(scenario)
    assert len(telegram.get('sendRichMessage')) == 2
    assert [x.get('parse_mode') for x in telegram.get('sendMessage')] == ['MarkdownV2', None]
    drafts = [x for x, _ in telegram.calls if x.endswith('Draft')]
    assert drafts == ['sendRichMessageDraft', 'sendMessageDraft', 'sendMessageDraft']


def test_stop_button_keeps_partial_answer(telegram):
    async def scenario(bot):
        async with ReplySender(bot, 1, settings()) as sender:
            async def generate():
                await sender.feed('partial')
                await asyncio.sleep(30)

            async def press():
                await asyncio.sleep(0.1)
                assert not stop_generation(2, sender._draft_id)
                assert stop_generation(1, sender._draft_id)

            await asyncio.gather(sender.run(generate()), press())
            await sender.finish()
            assert sender.stopped

    telegram.run(scenario)
    assert telegram.get('sendRichMessage')[0]['rich_message']['markdown'] == 'partial'


def test_long_text_is_split_without_losses(telegram):
    code = '\n'.join(f'line {x}' for x in range(1000))
    text = f'intro\n\n```python\n{code}\n```\n\nend'

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(streaming=False), prettify=False) as sender:
            for position in range(0, len(text), 7):
                await sender.feed(text[position:position + 7])
            await sender.finish()

    telegram.run(scenario)
    parts = [x['text'] for x in telegram.get('sendMessage')]
    assert len(parts) > 2 and all(len(x) <= 4096 and get_open_fence(x) is None for x in parts)
    assert re.findall(r'line \d+', '\n'.join(parts)) == code.split('\n')


@pytest.mark.parametrize('text', ['```' + 'a' * 5000, '`' * 5000, 'word ' * 3000, '\n' * 5000, '```x\n' * 2000])
def test_split_always_finishes(text):
    assert len(split_text(text, 200)) < 400


def test_format_helpers():
    assert close_fence('a') == 'a' and close_fence('~~~\nx') == '~~~\nx\n~~~'
    source = 'a < b, x<sub>2</sub> `<div>` <img src="x"> <https://a.b>\n```\n<div> ![x](y)\n```'
    assert prepare_rich_markdown(source) == source.replace('<img', '&lt;img')


@pytest.mark.parametrize('chart_type', CHART_TYPES)
def test_chart(telegram, chart_type):
    params = {
        'chart_type': chart_type, 'title': '</script><b>', 'labels': ['a', 'b', 'c'], 'series': '{"S": [1, 2.5, 3]}',
        'user_id': 1
    }

    async def scenario(bot):
        return await ShowChartAgentTool().execute(None, {**params, 'botnav': SimpleNamespace(bot=bot)})

    telegram.run(scenario)
    html = telegram.get('sendWidget')[0]['html']
    assert len(zlib.compress(html.encode(), 9)) < 4096
    assert html.count('</script>') == 1 and '/*@' not in html and '__' not in html


@pytest.mark.parametrize('chart_type', CHART_TYPES)
def test_chart_is_a_picture_while_widgets_are_blocked(telegram, chart_type):
    telegram.errors = {'sendWidget': [NOT_ALLOWED]}
    params = {
        'chart_type': chart_type, 'title': 'Цена в $ и $', 'labels': ['a', 'b', 'c'], 'series': {'S': [1, None, 3e6]},
        'unit': '$', 'user_id': 1, 'features': {'charts', 'widgets'}
    }

    async def scenario(bot):
        params['botnav'] = SimpleNamespace(bot=bot)
        assert ShowWidgetAgentTool().is_enabled(None, params)
        for _ in range(2):
            assert 'picture' in await ShowChartAgentTool().execute(None, params)
        assert ShowChartAgentTool().is_enabled(None, params) and not ShowWidgetAgentTool().is_enabled(None, params)

    telegram.run(scenario)
    # The second time Telegram is not asked
    assert [x for x, _ in telegram.calls] == ['sendWidget', 'sendPhoto', 'sendPhoto']
    assert telegram.get('sendPhoto')[0]['photo'].startswith(b'\x89PNG')


@pytest.mark.parametrize('args,error', [
    (('line', ['a', 'b'], '{"S": [1]}'), '1 values'), (('line', ['a'], '{"S": ["1"]}'), 'not a number'),
    (('line', ['a'], '{'), 'valid JSON'), (('radar', ['a'], '{"S": [1]}'), 'chart_type'),
    (('pie', ['a'], '{"S": [0]}'), 'positive sum'), (('bar', [], '{}'), 'labels'),
])
def test_chart_errors_explain_the_problem(args, error):
    with pytest.raises(ToolError, match=error):
        prepare_chart(*args)


def test_widget_errors(telegram):
    with pytest.raises(ToolError, match='after zlib'):
        check_widget_html(random.Random(1).randbytes(6000).hex())
    telegram.errors = {'sendWidget': [BAD_REQUEST]}

    async def scenario(bot):
        with pytest.raises(ToolError, match='can not parse'):
            await ShowWidgetAgentTool().execute(None, {
                'html': '<p>x</p>', 'user_id': 1, 'botnav': SimpleNamespace(bot=bot)
            })
    telegram.run(scenario)


def test_settings_are_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(user_settings, 'SETTINGS_PATH', str(tmp_path / 'settings'))
    monkeypatch.setattr(user_settings, '_cache', {})
    assert user_settings.get_settings(5)['streaming'] is True
    user_settings.set_setting(5, 'streaming', False)
    user_settings._cache.clear()
    assert user_settings.get_settings(5)['streaming'] is False
    (tmp_path / 'settings' / '6.json').write_text('{"streaming": "yes", "draft_interval": 9.0, "x": 1}')
    assert user_settings.get_settings(6) == user_settings.DEFAULT_SETTINGS
