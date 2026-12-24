"""Protection from requests to internal addresses by user supplied urls (SSRF)"""
import ipaddress
import socket
import threading
from contextlib import contextmanager


def is_public_ip(address: str) -> bool:
    ip = ipaddress.ip_address(address.split('%')[0])
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = ip.ipv4_mapped or ip.sixtofour
        if embedded:
            ip = embedded
        elif ip in ipaddress.ip_network('64:ff9b::/96'):
            ip = ipaddress.IPv4Address(int(ip) & 0xffffffff)
    return ip.is_global and not ip.is_multicast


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
