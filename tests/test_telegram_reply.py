"""Real telebot client talks to a local server instead of api.telegram.org"""
import asyncio
import json
import random
import re
import zlib
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image
from aiohttp import web
from aiohttp.test_utils import TestServer
from aiohttp import ClientConnectorError
from telebot import asyncio_helper
from telebot.async_telebot import AsyncTeleBot

from lib import telegram_reply, user_settings
from lib.agents import ShowChartAgentTool, ShowWidgetAgentTool
from lib.llm import ConversationManager
from lib.structs import ToolError
from lib.telegram_format import (
    MAX_INLINE_IMAGES,
    close_fence, get_open_fence, prepare_draft_images, prepare_rich_markdown, prepare_rich_message, replace_web_images,
    split_head, split_text
)
from lib.telegram_reply import ReplySender, stop_generation
from lib import widgets
from lib.widgets import CHART_TYPES, check_widget_html, prepare_chart
from lib.tool_context import ToolContext
from tool_helpers import split


class Telegram:
    def __init__(self):
        self.calls = []
        self.errors = {}  # method -> list of answers, the last one is repeated

    async def handle(self, request):
        method = request.match_info['method']
        data = dict(await request.post()) or dict(request.query)
        if isinstance(data.get('rich_message'), str):
            data['rich_message'] = json.loads(data['rich_message'])
        data = {key: value.file.read() if hasattr(value, 'file') else value for key, value in data.items()}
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


def make_picture():
    file = BytesIO()
    Image.new('RGB', (10, 10)).save(file, 'PNG')
    return file.getvalue()


def test_pictures_inside_of_the_text(telegram):
    conversation = ConversationManager()
    picture = make_picture()
    old, new, forgotten, audio = (conversation.cache_data(x) for x in (picture, picture, picture, b'ID3 audio'))
    text = (
        f'One\n![A "cat"](image:{new})\nTwo\n\n![](image:{old})\n\n![sound](image:{audio})\n![no](image:{"0" * 32})\n'
        f'inside ![text](image:{old}) ![bad](https://evil/?q=1)\n```\n![code](image:{old})\n```'
    )

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(), get_image=conversation.get_cached_data) as sender:
            sender.pending_images.update({new: picture, forgotten: picture})
            await sender.feed(f'One\n![A "cat"](image:{new[:5]}')
            await asyncio.sleep(0.1)
            sender.buffer = ''
            await sender.feed(text)
            await asyncio.sleep(0.1)
            await sender.finish()
            assert not sender.pending_images

    telegram.run(scenario)
    drafts = [x['rich_message'].get('markdown', '') for x in telegram.get('sendRichMessageDraft')]
    assert 'One\n' in drafts and any('🖼 A "cat"' in x for x in drafts) and not any('tg://' in x for x in drafts)
    message, = telegram.get('sendRichMessage')
    assert message['rich_message']['markdown'] == (
        f'One\n\n![](tg://photo?id={new} "A cat")\n\nTwo\n\n\n![](tg://photo?id={old})\n\n\nsound\nno\n'
        f'inside text [bad](https://evil/?q=1)\n```\n![code](image:{old})\n```'
    )
    media = message['rich_message']['media']
    assert [x['id'] for x in media] == [new, old]
    for item in media:
        assert message[item['media']['media'].removeprefix('attach://')] == picture
    # The model has not used it, but the user gets it anyway
    assert [x['photo'] for x in telegram.get('sendPhoto')] == [picture]


def test_pictures_written_by_address(telegram):
    """The model has not loaded them, the user must get pictures and not links"""
    picture, requests = make_picture(), []
    good, bad = 'https://a.test/cat_(1).jpg', 'https://a.test/no.png'

    async def load_images(urls):
        requests.append(urls)
        return {good: picture}

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(streaming=False), load_images=load_images) as sender:
            await sender.feed(f'One\n\n![Cat]({good} "x")\n\n![Dog]({bad})\n`![code]({good})`')
            await sender.finish()
            await sender.feed(f'- [Cat]({good})')
            await sender.finish()
            assert not sender.pending_images

    telegram.run(scenario)
    assert requests == [[good, bad]]
    first, second = telegram.get('sendRichMessage')
    image_id = first['rich_message']['media'][0]['id']
    assert first['rich_message']['markdown'] == (
        f'One\n\n\n![](tg://photo?id={image_id} "Cat")\n\n\n[Dog]({bad})\n`![code]({good})`'
    )
    assert second['rich_message']['markdown'].startswith(f'- [Cat]({good})\n')
    assert [x['id'] for x in second['rich_message']['media']] == [image_id]
    assert not telegram.get('sendPhoto')


def test_answer_survives_failed_loading_of_pictures(telegram):
    async def load_images(urls):
        raise RuntimeError

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(streaming=False), load_images=load_images) as sender:
            await sender.feed('![Cat](https://a.test/cat.jpg)')
            await sender.finish()

    telegram.run(scenario)
    assert telegram.get('sendRichMessage')[0]['rich_message'] == {'markdown': '[Cat](https://a.test/cat.jpg)'}


def test_links_which_are_not_pictures():
    text = (
        '[Page](https://a.test/page)\nSee https://a.test/cat.jpg here\n```\nhttps://a.test/cat.jpg\n![a](https://a.test/b)\n```'
    )
    assert replace_web_images(text, lambda url: 'a' * 32, with_links=True) == text
    link = 'https://a.test/cat.JPG?w=1'
    assert replace_web_images(link, lambda url: 'a' * 32) == link
    assert replace_web_images(link, lambda url: 'a' * 32, with_links=True) == f'{link}\n\n![](image:{"a" * 32})\n'


def test_pictures_are_sent_separately_when_not_accepted(telegram):
    conversation = ConversationManager()
    image_id = conversation.cache_data(make_picture())
    telegram.errors = {'sendRichMessage': [TOO_MANY, BAD_REQUEST, None]}

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(streaming=False), get_image=conversation.get_cached_data) as sender:
            await sender.feed(f'One\n\n![Cat](image:{image_id})\n\nTwo')
            await sender.finish()

    telegram.run(scenario)
    assert [x for x, _ in telegram.calls] == ['sendRichMessage'] * 3 + ['sendPhoto']
    message = telegram.get('sendRichMessage')[-1]['rich_message']
    assert message == {'markdown': 'One\n\nCat\n\nTwo'}


SERVER_ERROR = {'error_code': 502, 'description': 'Bad Gateway'}


def test_illustrated_message_survives_errors_of_telegram(telegram):
    telegram.errors = {'sendRichMessage': [SERVER_ERROR, None]}
    picture = make_picture()

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(streaming=False)) as sender:
            sender.pending_images['a' * 32] = picture
            await sender.feed(f'One\n\n![Cat](image:{"a" * 32})')
            await sender.finish()
            assert not sender.pending_images

    telegram.run(scenario)
    assert telegram.get('sendRichMessage')[-1]['rich_message'] == {'markdown': 'One\n\nCat'}
    assert [x['photo'] for x in telegram.get('sendPhoto')] == [picture]


def test_text_is_sent_again_after_an_error(telegram):
    telegram.errors = {'sendRichMessage': [SERVER_ERROR, SERVER_ERROR, None]}

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(streaming=False)) as sender:
            sender.pending_images['a' * 32] = make_picture()
            await sender.feed('text')
            with pytest.raises(Exception, match='Bad Gateway'):
                await sender.flush()
            # Pictures are sent even if the text is not
            with pytest.raises(Exception, match='Bad Gateway'):
                await sender.finish()
            assert len(telegram.get('sendPhoto')) == 1
            await sender.finish()

    telegram.run(scenario)
    assert telegram.get('sendRichMessage')[-1]['rich_message'] == {'markdown': 'text'}
    assert len(telegram.get('sendPhoto')) == 1


@pytest.mark.parametrize('error,documents,notices', [(SERVER_ERROR, 0, 1), (BAD_REQUEST, 2, 0)])
def test_user_knows_about_lost_pictures(telegram, error, documents, notices):
    telegram.errors = {'sendPhoto': [error]}

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(streaming=False)) as sender:
            sender.pending_images.update({'a' * 32: make_picture(), 'b' * 32: make_picture()})
            await sender.finish()

    telegram.run(scenario)
    assert len(telegram.get('sendPhoto')) == 2 and len(telegram.get('sendDocument')) == documents
    assert len(telegram.get('sendMessage')) == notices


@pytest.mark.parametrize('code', [False, True])
def test_delivered_beginning_is_not_sent_again(telegram, code):
    # Rich message is refused, the third part of its text fails once
    telegram.errors = {'sendRichMessage': [BAD_REQUEST], 'sendMessage': [None, None, SERVER_ERROR, None]}
    conversation = ConversationManager()
    image_id = conversation.cache_data(make_picture())
    words = [f'word{x}' for x in range(2000)]
    # Long lines: the error has to happen in the middle of a part, not at its start
    text = '\n'.join(' '.join(words[x:x + 10]) for x in range(0, len(words), 10))
    text = f'```python\n{text}\n```' if code else text

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(streaming=False), get_image=conversation.get_cached_data) as sender:
            with pytest.raises(Exception, match='Bad Gateway'):
                await sender.feed(f'![Cat](image:{image_id})\n\n{text}')
            await sender.finish()

    telegram.run(scenario)
    sent = [x['text'] for x in telegram.get('sendMessage')]
    del sent[2]
    assert re.findall(r'word\d+', '\n'.join(sent)) == words
    # The markup is already lost, but not the picture
    assert len(telegram.get('sendPhoto')) == 1


@pytest.mark.parametrize('rich', [True, False])
@pytest.mark.parametrize('illustrated', [True, False])
@pytest.mark.parametrize('connected', [True, False])
def test_message_is_not_repeated_after_a_timeout(telegram, rich, illustrated, connected):
    async def scenario(bot):
        name = 'send_rich_message' if rich else 'send_message'
        send = getattr(bot, name)
        attempts = []

        async def timeout_once(*args, **kwargs):
            attempts.append(args)
            if len(attempts) == 1:
                cause = asyncio.TimeoutError() if connected else ClientConnectorError(None, OSError())
                raise asyncio_helper.RequestTimeout('Request timeout') from cause
            return await send(*args, **kwargs)

        setattr(bot, name, timeout_once)
        async with ReplySender(bot, 1, settings(streaming=False, rich_messages=rich)) as sender:
            if illustrated and rich:
                sender.pending_images[A] = make_picture()
            await sender.feed(f'answer\n\n![Cat](image:{A})' if illustrated else 'answer')
            try:
                await sender.finish()
            except asyncio_helper.RequestTimeout:
                assert not connected
                await sender.finish()
            assert not sender.pending_images

    telegram.run(scenario)
    sent = json.dumps([x['rich_message'] for x in telegram.get('sendRichMessage')]) + str(telegram.get('sendMessage'))
    assert sent.count('did not confirm') == connected
    assert ("answer" in sent.replace('this answer', '')) != connected


def test_pictures_over_the_limit_are_sent_separately(telegram):
    conversation = ConversationManager()
    ids = [conversation.cache_data(make_picture()) for _ in range(MAX_INLINE_IMAGES + 2)]

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(streaming=False), get_image=conversation.get_cached_data) as sender:
            await sender.feed('\n\n'.join(f'![Photo](image:{x})' for x in ids + ids[-1:]))
            await sender.finish()

    telegram.run(scenario)
    message, = telegram.get('sendRichMessage')
    assert [x['id'] for x in message['rich_message']['media']] == ids[:-2]
    assert [x for x, _ in telegram.calls] == ['sendRichMessage', 'sendPhoto', 'sendPhoto']


def test_user_knows_about_pictures_which_left_the_cache(telegram):
    conversation = ConversationManager()
    audio = conversation.cache_data(b'ID3 audio')

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(streaming=False), get_image=conversation.get_cached_data) as sender:
            await sender.feed(f'![Photo](image:{A})\n![Photo](image:{A})\n![sound](image:{audio})')
            await sender.finish()
            await sender.finish()

    telegram.run(scenario)
    notice, = telegram.get('sendMessage')
    assert '(1) are not available anymore' in notice['text']


def test_ready_part_is_sent_when_time_is_over(telegram):
    async def scenario(bot):
        async def answer():
            async with ReplySender(bot, 1, settings(streaming=False)) as sender:
                async def generate():
                    sender.pending_images['a' * 32] = make_picture()
                    await sender.feed('partial')
                    await asyncio.sleep(30)
                await sender.run(generate())

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(answer(), timeout=0.1)

    telegram.run(scenario)
    assert telegram.get('sendRichMessage')[0]['rich_message']['markdown'] == 'partial'
    assert len(telegram.get('sendPhoto')) == 1


def test_picture_on_its_way_is_not_sent_twice(telegram):
    async def scenario(bot):
        send = bot.send_rich_message

        async def slow_send(*args, **kwargs):
            await asyncio.sleep(0.2)
            return await send(*args, **kwargs)

        bot.send_rich_message = slow_send
        async with ReplySender(bot, 1, settings(streaming=False)) as sender:
            async def generate():
                sender.pending_images['a' * 32] = make_picture()
                await sender.feed(f'![Cat](image:{"a" * 32})')
                await sender.flush()

            async def press():
                await asyncio.sleep(0.1)
                sender.stop()

            await asyncio.gather(sender.run(generate()), press())
            await sender.finish()

    telegram.run(scenario)
    assert [x for x, _ in telegram.calls] == ['sendRichMessage']


A, B = 'a' * 32, 'b' * 32


@pytest.mark.parametrize('text,expected', [
    (f'![A](image:{A}) ![B](image:{B})', '![](A "A")\n\n\n![](B "B")'),
    (f'- ![A](image:{A}), ![no](image:{"0" * 32})', '![](A "A")\n\nno'),
    (f'Look: ![A](image:{A}) here\nand there\n\nend', 'Look: A here\nand there\n\n![](A "A")\n\n\nend'),
    (f'|x|y|\n|-|-|\n|![A](image:{A})|![B](image:{B})|', '|x|y|\n|-|-|\n|A|B|\n\n![](A "A")\n\n\n![](B "B")'),
    (f'![Chart [2025]](image:{A})', '![](A "Chart [2025]")'),
    (f'![[1] a] b](image:{A} "title")', '![](A "[1] a] b")'),
    (f'![x](https://evil/) ![A](image:{A})', '[x](https://evil/) A\n\n![](A "A")'),
    (f'`![A](image:{A})`', None),
])
def test_place_of_pictures(text, expected):
    markdown, images, _ = prepare_rich_message(text, lambda x: x in (A, B))
    if expected is None:
        assert not images
        return
    assert markdown.replace(f'tg://photo?id={A}', 'A').replace(f'tg://photo?id={B}', 'B') == expected
    assert images == [x for x in (A, B) if f'image:{x}' in text]


@pytest.mark.parametrize('text,expected', [
    (f'One\n![Cat](image:{A})\nTwo', ['One\nCat\nTwo']), (f'![](image:{A})', []),
])
def test_markup_of_pictures_is_not_spoken(telegram, text, expected):
    spoken = []

    async def speak(part):
        spoken.append(part)

    async def scenario(bot):
        async with ReplySender(bot, 1, settings(), speech_callback=speak) as sender:
            await sender.feed(text)
            await sender.finish()

    telegram.run(scenario)
    assert spoken == expected and not telegram.calls


def test_unfinished_picture_is_hidden_in_a_draft():
    text = f'![Chart [2025] x](image:{A})'
    assert all(prepare_draft_images('a ' + text[:x]) == 'a ' for x in range(2, len(text)))
    assert prepare_draft_images(text) == '🖼 Chart [2025] x'
    prepare_draft_images('![' + '[a' * 5000)


def test_chart_for_the_text(telegram):
    conversation, tool = ConversationManager(), ShowChartAgentTool()
    params = {
        'chart_type': 'bar', 'title': 'T', 'labels': ['a'], 'series': '{"S": [1]}', 'user_id': 1, 'in_text': True
    }
    assert 'in_text' not in tool.for_request(conversation, ToolContext(inline_images=None)).schema
    assert 'in_text' in tool.for_request(conversation, ToolContext(inline_images={})).schema and 'in_text' not in tool.schema

    async def scenario(bot):
        images = {}
        params['botnav'] = SimpleNamespace(bot=bot)
        result = json.loads(await tool.execute(conversation, *split({**params, 'inline_images': images})))
        assert result['image_ids'] == list(images) and not telegram.calls
        # There is no text which could have it
        await tool.execute(conversation, *split({**params, 'inline_images': None}))
        assert telegram.calls

    telegram.run(scenario)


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


def test_markup_of_a_picture_is_not_split():
    image = f'![A nice caption here](image:{A})'
    for size in range(100, 200):
        for finished in (image, image[:-10]):
            text = 'word ' * (size // 5) + 'x' * (size % 5) + finished
            head, tail = split_head(text, 170)
            assert finished in (head + tail) and (finished in head or finished in tail or not tail)
    # A code block and a caption which is longer than a message
    for text in (f'```\n{image * 50}\n```', f'![{"a " * 500}](image:{A})', image * 50):
        assert len(split_text(text, 60)) < 200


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
        return await ShowChartAgentTool().execute(None, *split({**params, 'botnav': SimpleNamespace(bot=bot)}))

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
        assert ShowWidgetAgentTool().is_enabled(None, split(params)[1])
        for _ in range(2):
            assert 'picture' in await ShowChartAgentTool().execute(None, *split(params))
        assert ShowChartAgentTool().is_enabled(None, split(params)[1]) and not ShowWidgetAgentTool().is_enabled(None, split(params)[1])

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
            await ShowWidgetAgentTool().execute(None, *split({
                'html': '<p>x</p>', 'user_id': 1, 'botnav': SimpleNamespace(bot=bot)
            }))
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
