"""Downloading by addresses chosen by a model or a user: internal addresses are never opened"""
import asyncio
import re
import socket
import zlib
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncGenerator

import aiohttp
from yarl import URL

from lib import net_guard


REQUEST_TIMEOUT = 10  # to connect or to get the next part
TOTAL_TIMEOUT = 30  # for everything together: redirects, headers and all files
MAX_HEADER_SIZE = 64 * 1024
CHUNK_SIZE = 64 * 1024
# Their owners do not give the addresses requested there to anybody, so a deceived model can't send data to an attacker
TRUSTED_SITES = ('wikipedia.org', 'wikimedia.org', 'store.steampowered.com', 'steamstatic.com')


class WebError(Exception):
    """The text is shown to the model"""


@dataclass
class Download:
    data: bytes
    content_type: str
    charset: str | None
    url: str  # after redirects
    is_cut: bool = False

    @property
    def is_html(self) -> bool:
        return 'html' in self.content_type


def is_trusted_site(url: str) -> bool:
    try:
        host = URL(url).host or ''  # the same parser as aiohttp has
    except ValueError:
        return False
    return any(host == x or host.endswith(f'.{x}') for x in TRUSTED_SITES)


def _create_public_socket(address: tuple) -> socket.socket:
    """Called with the final address of every connection, so neither DNS nor redirects can lead inside"""
    family, kind, protocol, _, target = address
    if not net_guard.is_public_ip(target[0]):
        raise OSError(f'Address {target[0]} is not allowed')
    return socket.socket(family, kind, protocol)


class WebClient:
    def __init__(self, session: aiohttp.ClientSession) -> None:
        self.session = session

    async def download(self, url: str, max_size: int, max_html_size: int) -> Download:
        """Too long HTML is cut, its beginning is still useful"""
        if not re.match(r'https?://', url, re.IGNORECASE):
            raise WebError('it is not a full http or https address')
        async with self.session.get(url, max_redirects=5) as response:
            if 'x-amzn-waf-action' in response.headers or 'cf-mitigated' in response.headers:
                raise WebError('the site is protected from bots, use another one')
            if not 200 <= response.status < 300:
                raise WebError(f'the site answered {response.status}')
            encoding = response.headers.get('Content-Encoding', '').strip().lower()
            if encoding not in ('', 'identity', 'gzip', 'x-gzip'):
                raise WebError(f'the site uses an unsupported compression {encoding[:50]}')

            result = Download(
                b'', response.headers.get('Content-Type', '').split(';')[0].strip().lower(), response.charset,
                str(response.url)
            )
            limit = max_html_size if result.is_html else max_size
            # A few kilobytes can be unpacked into gigabytes, so never more than the limit is
            unpacker = zlib.decompressobj(wbits=31) if 'gzip' in encoding else None
            data = bytearray()
            async for chunk in response.content.iter_chunked(CHUNK_SIZE):
                data += unpacker.decompress(chunk, limit + 1 - len(data)) if unpacker else chunk
                if len(data) > limit:
                    if not result.is_html:
                        raise WebError('the file is too big')
                    result.is_cut = True
                    break
            result.data = bytes(data)
            return result


@asynccontextmanager
async def open_web_client(accept: str) -> AsyncGenerator[WebClient, None]:
    try:
        # Proxies from the environment are not used by default: they would resolve addresses without the protection
        async with asyncio.timeout(TOTAL_TIMEOUT), aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(socket_factory=_create_public_socket),
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=REQUEST_TIMEOUT, sock_read=REQUEST_TIMEOUT),
            max_line_size=MAX_HEADER_SIZE, max_field_size=MAX_HEADER_SIZE, auto_decompress=False,
            headers={
                'User-Agent': 'Mozilla/5.0 (compatible; ChatAssistantBot/1.0)', 'Accept': accept, 'Accept-Encoding': 'gzip'
            }
        ) as session:
            yield WebClient(session)
    except TimeoutError as exc:
        raise WebError('the site is too slow') from exc
    except (aiohttp.ClientError, OSError, ValueError, zlib.error) as exc:
        raise WebError(f'the address is not available ({type(exc).__name__})') from exc
