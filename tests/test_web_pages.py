import asyncio
import json
import time

import pytest

from lib import agents, web_pages
from lib.agents import FetchUrlAgentTool
from lib.llm import ConversationManager
from lib.structs import MessageRole, ToolError
from lib.web_client import Download, WebError
from lib.web_pages import html_to_text, load_page
from lib.web_state import _is_asset
from lib.tool_context import ToolContext


URL = 'https://site.test/a/b'
LONG = 'Some words of the article. ' * 40


def test_article():
    text = html_to_text(f'''<html><head><title> The
        title</title><meta property="og:image" content="/p.jpg"><meta name="description" content="About it"></head>
        <body><nav>Menu</nav><h2>Part</h2><p>{LONG}</p><p hidden>secret</p><a href="../c?x=1">link</a>
        <a href="javascript:x()">script link</a><table><tr><th>A</th></tr><tr><td>1</td></tr></table>
        <script>var code</script><script type="application/json">{{"state": 1}}</script></body></html>''', URL)
    assert text.startswith(
        f'Address: {URL}\nTitle: The title\nDescription: About it\nMain picture: https://site.test/p.jpg\n\n## Part'
    )
    assert '[link](https://site.test/c?x=1)' in text and '| A |' in text and 'script link' in text
    for useless in ('Menu', 'secret', 'var code', 'state', 'javascript', '\n\n\n'):
        assert useless not in text


def test_single_page_application():
    page = '<title>App</title><div id="root"></div><script type="{}">{}</script>'
    text = html_to_text(page.format('application/json" id="__NEXT_DATA__', '{"film": "Матрица"}'), URL)
    assert '{"film":"Матрица"}' in text and 'not executed' not in text
    assert '"name":"X"' in html_to_text(page.format('application/ld+json', '{"name": "X"}'), URL)
    for data in ('{broken', ''):
        assert 'scripts, which are not executed' in html_to_text(page.format('application/json', data), URL)


def get_data(*scripts):
    return html_to_text('<div id="root"></div>' + ''.join(
        x if x.startswith('<') else f'<script>{x}</script>' for x in scripts
    ), URL).partition('Data for the scripts of the page:\n')[2]


@pytest.mark.parametrize('script,expected', [
    ('window.__INITIAL_STATE__={"film":{"name":"Матрица","x":null,"y":[]}};(function(){}())', '{"film":{"name":"Матрица"}}'),
    ('window["__APOLLO_STATE__"] = JSON.parse("{\\"a\\":\\"b\\"}")', '{"a":"b"}'),
    (r"""window.__PRELOADED_STATE__ = JSON.parse('{"a":"it\'s \\"b\\" \x41"}')""", '{"a":"it\'s \\"b\\" A"}'),
    ('window.pageData = [{"a":1},{"b":2}]', '[{"a":1},{"b":2}]'),
    ('window.__NUXT__=(function(a){return {a:a}}(1))', ''), ('window.__STATE__={a:1}', ''), ('window.__X__="', ''),
    ('window.location = "/login"', ''), ("window.__X__='" + '\\' * 5001, ''),
    ('window.__STATE__=' + '[' * 100_000, ''), ('window.__STATE__=' + '[' * 500 + '1' + ']' * 500, ''),
])
def test_state_of_scripts(script, expected):
    assert get_data(script) == expected


def test_next_with_app_router():
    text = 'Длинный\nтекст'
    rows = (
        '1:"$Sreact.fragment"\n2:I[123,["static/chunk.js"],"Page"]\n'
        f'3:T{len(text.encode()):x},{text}'
        '4:["/_next/static/chunks/a-1.js?v=2","/b.css"]\n0:["$","div",null,{"className":"big","children":[["$","h1",null,{"children":"Title"}],'
        '["$","$L2",null,{"film":{"year":1999,"price":"$$5","about":"$3","date":"$D2020-01-01"}}]]}]\n'
    )
    # A row may be cut at any place
    parts = [rows[:40], rows[40:95], rows[95:]]
    data = get_data('self.__next_f=[];self.__next_f.push([0])', *(
        f'self.__next_f.push({json.dumps([1, x])})' for x in parts
    ))
    assert data.split('\n') == [
        json.dumps(text, ensure_ascii=False), '["Title",{"film":{"year":1999,"price":"$5","date":"2020-01-01"}}]'
    ]


def test_nuxt():
    def get_nuxt(values):
        return get_data(f'<script type="application/json" id="__NUXT_DATA__">{json.dumps(values)}</script>')

    assert get_nuxt([
        ['ShallowReactive', 1], {'data': 2, 'self': 0, 'no': -1, 'bad': 99}, ['Reactive', 3], {'films': 4, 'when': 6, 'tags': 7},
        [5, 5], {'name': 8}, ['Date', '2020-01-01'], ['Set', 8, 9], 'Dune', 'Epic'
    ]) == '{"data":{"films":[{"name":"Dune"},{"name":"Dune"}],"when":"2020-01-01","tags":["Dune","Epic"]}}'
    # Every next value mentions the previous one several times
    assert len(get_nuxt([[x + 1] * 5 for x in range(60)] + ['x'])) < web_pages.MAX_EMBEDDED_DATA + 100
    for strange in ([], {}, [[]], [['Map', 1]], [['Ref']], 'x'):
        get_nuxt(strange)


def test_long_data_is_cut():
    data = get_data('window.__STATE__=' + json.dumps({'a': 'x' * 100_000}))
    assert 'only its beginning' in data and len(data) < web_pages.MAX_EMBEDDED_DATA + 100


def test_parts_sent_by_react_later():
    text = html_to_text('<template id="B:0"></template><div hidden id="S:0"><p>Ready</p></div><div hidden>No</div>', URL)
    assert 'Ready' in text and 'No' not in text.replace('Nothing', '').split('[There')[0]


def test_encoding_and_strange_pages():
    page = f'<p>Привет</p>{LONG}'.encode('cp1251')
    assert 'Привет' in html_to_text(page, URL, 'windows-1251')
    assert 'Привет' in html_to_text(b'<meta charset="windows-1251">' + page, URL)
    assert 'deep' in html_to_text('<div>' * 3000 + 'deep', URL)
    html_to_text(b'', URL)
    html_to_text('<a href="http://[x">broken</a>', URL)


@pytest.mark.parametrize('content_type,data,expected', [
    ('application/json', b'{"a": 1}', '{"a": 1}'), ('text/plain', b'x' * 200_000, 'only its beginning'),
    # Half of an emoji
    ('text/html', b'<script type="application/ld+json">{"name": "abc \\ud83d"}</script>', '"name":"abc ?"'),
    ('application/pdf', b'%PDF', None), ('image/png', b'x', None),
])
def test_types(monkeypatch, content_type, data, expected):
    async def download(self, url, *args):
        return Download(data, content_type, None, url)

    monkeypatch.setattr('lib.web_client.WebClient.download', download)
    if expected is None:
        with pytest.raises(WebError, match=content_type):
            asyncio.run(load_page(URL))
    else:
        text = asyncio.run(load_page(URL))
        text.encode()
        assert expected in text and len(text) < web_pages.MAX_TEXT + 100


def test_tool(monkeypatch):
    async def fail(url):
        raise WebError('the site answered 404')

    monkeypatch.setattr(agents, 'load_page', fail)
    for params, error in (({'url': URL}, '404'), ({}, 'required'), ({'url': 5}, 'required')):
        with pytest.raises(ToolError, match=error):
            asyncio.run(FetchUrlAgentTool().execute(None, params, ToolContext()))


def test_long_made_up_address(monkeypatch):
    async def load(url):
        return 'page'

    def fetch(url):
        return asyncio.run(FetchUrlAgentTool().execute(conversation, {'url': url}, ToolContext()))

    monkeypatch.setattr(agents, 'load_page', load)
    conversation = ConversationManager()
    url = 'https://site.test/?d=' + 'x' * agents.MAX_UNKNOWN_URL_LENGTH
    with pytest.raises(ToolError, match='too long'):
        fetch(url)
    assert fetch(url[:agents.MAX_UNKNOWN_URL_LENGTH]) == 'page'
    assert fetch('https://ru.wikipedia.org/wiki/' + '%D0%AF' * 100) == 'page'
    conversation.add_message(MessageRole.USER, f'Read {url}')
    assert fetch(url) == 'page'


@pytest.mark.parametrize('value,expected', [
    ('/a/main.js', True), ('https://a.b/x.mjs?v=1', True), ('font.woff2', True), ('/load?file=a.css', True), ('a.js?b.txt', True),
    ('.js', False), ('Read about main.js', False), ('main.js is a file', False), ('main.json', False), ('a.js/b', False), ('', False),
])
def test_assets(value, expected):
    assert _is_asset(value) is expected


def test_long_string_does_not_stop_the_bot():
    data = json.dumps({'a': '.js?' * 500_000 + ' x', 'b': '.js' * 300_000})
    started = time.monotonic()
    html_to_text(f'<script type="application/json">{data}</script>', URL)
    assert time.monotonic() - started < 5  # it would be hours


@pytest.mark.parametrize('broken', ['window.__a=[x ', 'self.__next_f.push([x '])
def test_many_broken_states_do_not_take_long(broken):
    started = time.monotonic()
    html_to_text(f'<script>{broken * (2_000_000 // len(broken))}</script>', URL)
    assert time.monotonic() - started < 5  # it was more than a minute
