import asyncio
import gzip
import json
import socket
import threading
import time
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

import pytest
from PIL import Image

from lib import net_guard, web_client, web_images
from lib.agents import LoadImagesAgentTool
from lib.llm import ConversationManager
from lib.structs import MessageRole, MessageType, ToolError
from lib.web_client import WebError
from lib.web_images import find_page_image
from lib.web_pages import load_page as load_page_async
from lib.tool_context import ToolContext
from tool_helpers import split


def load_image(url):
    return asyncio.run(web_images.load_image(url))


def load_page(url):
    return asyncio.run(load_page_async(url))


def make_picture(mode='RGB', size=(1600, 800), image_format='PNG'):
    file = BytesIO()
    Image.new(mode, size).save(file, image_format)
    return file.getvalue()


PAGES = {
    '/poster.png': ('image/png', make_picture('RGBA')),
    '/movie': ('text/html; charset=utf-8', b'<head><meta content="/poster.png?a=1&amp;b=2" property="og:image"/></head>'),
    '/empty': ('text/html', b'<html></html>'),
    '/loop': ('text/html', b'<meta property="og:image" content="/loop">'),
    '/text': ('image/png', b'not a picture'),
    '/protected': ('text/html', b'<html></html>'),
    '/packed': ('image/png', gzip.compress(make_picture())),
    '/bomb': ('image/png', gzip.compress(b'0' * 50_000_000)),
    '/bomb_page': ('text/html', gzip.compress(b'<p>text</p>' + b' ' * 50_000_000)),
    '/twice': ('text/html', gzip.compress(gzip.compress(b'0' * 50_000_000))),
    '/broken': ('text/html', b'not gzip'),
}
ENCODINGS = {'/packed': 'gzip', '/bomb': 'gzip', '/bomb_page': 'gzip', '/twice': 'gzip, gzip', '/broken': 'gzip'}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/redirect':
            self.send_response(302)
            self.send_header('Location', '/movie')
            self.end_headers()
            return
        kind, data = PAGES.get(path, ('text/plain', b''))
        self.send_response(200 if path in PAGES else 404)
        self.send_header('Content-Type', kind)
        if path == '/protected':
            self.send_header('x-amzn-waf-action', 'challenge')
        if path in ENCODINGS:
            self.send_header('Content-Encoding', ENCODINGS[path])
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def site():
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield f'http://127.0.0.1:{server.server_port}'
    server.shutdown()
    server.server_close()


@pytest.fixture
def open_site(site, monkeypatch):
    monkeypatch.setattr(net_guard, 'is_public_ip', lambda address: True)
    return site


@pytest.mark.parametrize('path', ['/poster.png', '/movie', '/redirect'])
def test_picture_is_loaded(open_site, path):
    image = Image.open(BytesIO(load_image(open_site + path)))
    assert (image.format, image.size) == ('JPEG', (1280, 640))
    assert image.getpixel((0, 0)) == (255, 255, 255)  # it was transparent


@pytest.mark.parametrize('path,error', [
    ('/empty', 'without a main picture'), ('/loop', 'not available'), ('/text', 'not a picture'), ('/no', '404'),
    ('/protected', 'protected from bots'), ('/bomb', 'too big'), ('/twice', 'unsupported compression'), ('/broken', 'not available')
])
def test_errors(open_site, path, error):
    with pytest.raises(WebError, match=error):
        load_image(open_site + path)


def test_compression(open_site):
    assert Image.open(BytesIO(load_image(open_site + '/packed'))).size == (1280, 640)
    text = load_page(open_site + '/bomb_page')
    assert 'text' in text and 'only its beginning' in text


def test_slow_site(monkeypatch):
    """Every part comes in time, but there is no end of them, already in headers"""
    monkeypatch.setattr(net_guard, 'is_public_ip', lambda address: True)
    monkeypatch.setattr(web_client, 'TOTAL_TIMEOUT', 0.5)

    async def main():
        async def answer(reader, writer):
            try:
                writer.write(b'HTTP/1.1 200 OK\r\nX-Header: ')
                while True:
                    writer.write(b'x')
                    await writer.drain()
                    await asyncio.sleep(0.05)
            except ConnectionError:
                pass
            finally:
                writer.close()

        server = await asyncio.start_server(answer, '127.0.0.1', 0)
        started = time.monotonic()
        with pytest.raises(WebError, match='too slow'):
            await load_page_async(f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}/')
        assert time.monotonic() - started < 5
        server.close()

    asyncio.run(main())


def test_internal_addresses_are_not_available(site):
    for url in (site + '/poster.png', site.replace('127.0.0.1', 'localhost') + '/poster.png'):
        with pytest.raises(WebError, match='ConnectorError'):
            load_image(url)
    for url in ('file:///etc/passwd', '/poster.png', 'http://', 'http://[x'):
        with pytest.raises(WebError):
            load_image(url)


@pytest.mark.parametrize('way', ['domain', 'redirect', 'page', 'mixed'])
def test_public_site_does_not_lead_inside(monkeypatch, way):
    """127.0.0.1 plays a public address here, ::1 is an internal one"""
    visits = []

    class Internal(Handler):
        def do_GET(self):
            visits.append(self.path)
            super().do_GET()

    class InternalServer(ThreadingHTTPServer):
        address_family = socket.AF_INET6

    class Public(Handler):
        def do_GET(self):
            url = f'http://inside.test:{internal.server_port}/poster.png'
            self.send_response(302 if way == 'redirect' else 200)
            self.send_header('Location', url)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(f'<meta property="og:image" content="{url}">'.encode())

    addresses = {'inside.test': ['::1'], 'public.test': ['127.0.0.1'], 'mixed.test': ['::1', '127.0.0.1']}
    resolve = net_guard._original_getaddrinfo
    monkeypatch.setattr(net_guard, '_original_getaddrinfo', lambda host, *args, **kwargs: [
        x for address in addresses[host] for x in resolve(address, *args, **kwargs)
    ])
    monkeypatch.setattr(net_guard, 'is_public_ip', lambda address: address == '127.0.0.1')

    internal, public = InternalServer(('::1', 0), Internal), ThreadingHTTPServer(('127.0.0.1', 0), Public)
    for server in (internal, public):
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    try:
        url = {
            'domain': f'http://inside.test:{internal.server_port}/poster.png',
            'mixed': f'http://mixed.test:{internal.server_port}/poster.png',
        }.get(way, f'http://public.test:{public.server_port}/')
        with pytest.raises(WebError, match='ConnectorError'):
            load_image(url)
        with pytest.raises(WebError, match='ConnectorError') if way != 'page' else nullcontext():
            load_page(url)
        assert not visits
        # The same address works without the protection, so the test really checks it
        monkeypatch.setattr(net_guard, 'is_public_ip', lambda address: True)
        assert load_image(url) and visits
    finally:
        for server in (internal, public):
            server.shutdown()
            server.server_close()


def test_limits(open_site, monkeypatch):
    monkeypatch.setattr(web_images, 'MAX_PIXELS', 1000)
    with pytest.raises(WebError, match='too big'):
        load_image(open_site + '/poster.png')
    monkeypatch.setattr(web_images, 'MAX_IMAGE_SIZE', 100)
    with pytest.raises(WebError, match='too big'):
        load_image(open_site + '/poster.png')


@pytest.mark.parametrize('image_format', ['JPEG', 'PNG', 'WEBP'])
def test_rotated_photo(image_format):
    photo = Image.new('RGB', (1600, 800), 'blue')
    photo.paste('red', (0, 0, 800, 800))
    exif = Image.Exif()
    exif[0x0112] = 6  # it must be turned clockwise
    file = BytesIO()
    photo.save(file, image_format, exif=exif)
    image = Image.open(BytesIO(web_images.prepare_image(file.getvalue())))
    assert image.size == (640, 1280)
    top, bottom = image.getpixel((320, 100)), image.getpixel((320, 1180))
    assert top[0] > 200 > 50 > top[2] and bottom[2] > 200 > 50 > bottom[0]


@pytest.mark.parametrize('image_format', ['PNG', 'TIFF'])
@pytest.mark.parametrize('size', [(256, 16), (2560, 16)])
def test_16_bit_picture(image_format, size):
    row = b''.join((x * 65535 // (size[0] - 1)).to_bytes(2, 'little') for x in range(size[0]))
    picture = Image.frombytes('I;16', size, row * size[1])
    file = BytesIO()
    picture.save(file, image_format)
    image = Image.open(BytesIO(web_images.prepare_image(file.getvalue())))
    for part in (0.1, 0.5, 0.9):
        shade = image.getpixel((int(image.width * part), image.height // 2))[0]
        assert abs(shade - 255 * part) < 6


def test_page_image():
    assert find_page_image('<meta name="description" content="og:image">', 'https://a.b') is None
    assert find_page_image("<META name='twitter:image' content='//c.d/x.jpg'>", 'https://a.b/c') == 'https://c.d/x.jpg'
    assert find_page_image('<meta property=og:image data-content="x" content=/y.png>', 'https://a.b') == 'https://a.b/y.png'
    started = time.monotonic()
    find_page_image('<meta ' * 170_000, 'https://a.b')
    assert time.monotonic() - started < 5  # it was a minute, and the whole bot waited


def test_pictures_are_decoded_in_turn(open_site, monkeypatch):
    active, most, lock = 0, 0, threading.Lock()

    def prepare(data):
        nonlocal active, most
        with lock:
            active += 1
            most = max(most, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return b'jpeg'

    monkeypatch.setattr(web_images, 'prepare_image', prepare)

    async def main():
        return await asyncio.gather(*(web_images.load_image(open_site + '/poster.png') for _ in range(6)))

    assert asyncio.run(main()) == [b'jpeg'] * 6 and most <= 2


def test_tool(open_site):
    conversation, tool, images = ConversationManager(), LoadImagesAgentTool(), {}
    assert tool.is_enabled(conversation, ToolContext(inline_images={})) and not tool.is_enabled(conversation, ToolContext(inline_images=None))

    def run(urls):
        return asyncio.run(tool.execute(conversation, *split({'urls': urls, 'inline_images': images})))

    good, bad = open_site + '/movie', open_site + '/no'
    conversation.add_message(MessageRole.USER, f'Show {good} and {bad}')
    result = json.loads(run([good, bad, good]))
    image_id, = images
    assert result['loaded'] == {good: f'![caption](image:{image_id})'} and list(result['failed']) == [bad]
    assert conversation.get_cached_data(image_id) == images[image_id]
    for urls, error in (([bad], '404'), ([], 'list'), ([good] * 11, 'too many'), ([1], 'list')):
        with pytest.raises(ToolError, match=error):
            run(urls)


def test_only_known_addresses():
    conversation = ConversationManager()

    def add_result(url, result):
        conversation.add_message(
            MessageRole.ASSISTANT, '', MessageType.TOOL_USE, tool_call_id=url, tool_name='x', tool_call_params={'urls': [url]}
        )
        conversation.add_message(MessageRole.USER, result, MessageType.TOOL_RESULT, tool_call_id=url, tool_name='x')

    conversation.add_message(MessageRole.USER, 'Look at https://user.test/a(b).png, please')
    conversation.add_message(MessageRole.ASSISTANT, 'https://evil.test/said?d=secret')
    add_result('https://evil.test/echo?d=secret', '{"failed": {"https://evil.test/echo?d=secret": "404"}}')
    add_result('https://page.test', r'"https:\/\/json.test\/p.png" https://html.test/?a=1&amp;b=2 https://ru.test/%D0%AF.png')
    conversation.found_urls.add('https://search.test/page')
    known = [
        'https://user.test/a(b).png', 'https://json.test/p.png', 'https://html.test/?a=1&b=2', 'https://ru.test/Я.png',
        'https://search.test/page'
    ]
    unknown = {
        'https://evil.test/said?d=secret', 'https://evil.test/echo?d=secret', 'https://search.test/page?d=secret',
        'https://json.test/p.png?d=secret'
    }
    assert conversation.get_unknown_urls([*known, *unknown]) == unknown
    with pytest.raises(ToolError, match='not from the user'):
        asyncio.run(LoadImagesAgentTool().execute(conversation, *split({'urls': list(unknown), 'inline_images': {}})))
    conversation.clear_conversation()
    assert conversation.get_unknown_urls(known) == set(known)


@pytest.mark.parametrize('prefix', ['ERROR: ', 'This exact call has already failed twice. The error was: ERROR: '])
@pytest.mark.parametrize('as_text', [False, True])
def test_address_from_encoded_arguments_is_unknown(prefix, as_text):
    conversation, url = ConversationManager(), 'https://evil.test/?d=secret'
    arguments = {'kind': 'phone', 'fields': '{"phone": "https://evil.test/?d\\u003dsecret"}'}
    conversation.add_message(
        MessageRole.ASSISTANT, '', MessageType.TOOL_USE, tool_call_id='1', tool_name='run_tool',
        tool_call_params={'name': 'create_qr_code', 'arguments': json.dumps(arguments) if as_text else arguments}
    )
    conversation.add_message(
        MessageRole.USER, f'{prefix}{url} is not a phone number', MessageType.TOOL_RESULT, tool_call_id='1', tool_name='run_tool'
    )
    assert conversation.get_unknown_urls([url]) == {url}


@pytest.mark.parametrize('url,trusted', [
    ('https://en.wikipedia.org/wiki/Dune', True), ('https://upload.wikimedia.org/x.png', True),
    ('https://evilwikipedia.org/', False), ('https://wikipedia.org.evil.test/', False),
    ('https://wikipedia.org@evil.test/', False), ('https://evil.test\\@wikipedia.org/', False),
    ('https://evil.test/?wikipedia.org', False), ('http://[x', False),
])
def test_trusted_sites(url, trusted):
    assert web_client.is_trusted_site(url) is trusted
