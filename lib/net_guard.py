"""Protection from requests to internal addresses by user supplied urls (SSRF)"""
import ipaddress
import socket
import threading
from contextlib import contextmanager

import aiohttp
from aiohttp.abc import AbstractResolver
from aiohttp.resolver import ThreadedResolver
from yarl import URL


MAX_RESPONSE_SIZE = 5 * 1024 * 1024
MAX_REDIRECTS = 5
REQUEST_TIMEOUT = 30


class BlockedAddressError(OSError):
    pass


def is_public_ip(address: str) -> bool:
    ip = ipaddress.ip_address(address.split('%')[0])
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = ip.ipv4_mapped or ip.sixtofour
        if embedded:
            ip = embedded
        elif ip in ipaddress.ip_network('64:ff9b::/96'):
            ip = ipaddress.IPv4Address(int(ip) & 0xffffffff)
    return ip.is_global and not ip.is_multicast


class PublicOnlyResolver(AbstractResolver):
    """The addresses checked here are exactly the ones connected to, so DNS rebinding doesn't help"""

    def __init__(self) -> None:
        self._resolver = ThreadedResolver()

    async def resolve(self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET):
        results = await self._resolver.resolve(host, port, family)
        results = [x for x in results if is_public_ip(x['host'])]
        if not results:
            raise BlockedAddressError(f'Address of {host} is not allowed')
        return results

    async def close(self) -> None:
        await self._resolver.close()


def _check_url(url: URL) -> None:
    if url.scheme not in ('http', 'https') or not url.host:
        raise BlockedAddressError('Only http and https urls are allowed')
    try:
        # aiohttp doesn't call resolver for literal addresses
        allowed = is_public_ip(url.host)
    except ValueError:
        return
    if not allowed:
        raise BlockedAddressError(f'Address {url.host} is not allowed')


async def fetch_public_url(url: str, max_size: int = MAX_RESPONSE_SIZE) -> tuple[int, bytes]:
    """GET url, return (status, body). Internal addresses are refused, on redirects as well"""
    current = URL(url)
    connector = aiohttp.TCPConnector(resolver=PublicOnlyResolver())
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        for _ in range(MAX_REDIRECTS + 1):
            _check_url(current)
            async with session.get(current, allow_redirects=False) as resp:
                if resp.status in (301, 302, 303, 307, 308) and 'Location' in resp.headers:
                    current = current.join(URL(resp.headers['Location']))
                    continue

                body = bytearray()
                async for chunk in resp.content.iter_chunked(64 * 1024):
                    body += chunk
                    if len(body) > max_size:
                        raise ValueError(f'Response is bigger than {max_size} bytes')
                return resp.status, bytes(body)

    raise ValueError('Too many redirects')


_guard = threading.local()
_original_getaddrinfo = socket.getaddrinfo


def _guarded_getaddrinfo(host, *args, **kwargs):
    results = _original_getaddrinfo(host, *args, **kwargs)
    if not getattr(_guard, 'enabled', False):
        return results

    results = [x for x in results if is_public_ip(x[4][0])]
    if not results:
        raise socket.gaierror(socket.EAI_NONAME, f'Address of {host} is not allowed')
    return results


# For blocking libraries which make requests on their own, has no effect outside of public_addresses_only
socket.getaddrinfo = _guarded_getaddrinfo


@contextmanager
def public_addresses_only():
    """Refuse connections to internal addresses made by the current thread"""
    previous = getattr(_guard, 'enabled', False)
    _guard.enabled = True
    try:
        yield
    finally:
        _guard.enabled = previous
