"""Temporary public links to files for services which accept only urls"""
import secrets
import time
from urllib.parse import urlparse

import config


LINK_LIFETIME = 3600
PUBLIC_PATH = '/api/media/'

_files: dict[str, tuple[float, bytes]] = {}


def is_available() -> bool:
    """The address has to be reachable from the internet"""
    url = urlparse(getattr(config, 'WEBAPP_BASE_URL', '') or '')
    is_served = bool(getattr(config, 'GREEK_LEARNING_WEBAPP_URL', ''))  # the web server is started only with it
    return is_served and url.scheme in ('http', 'https') and url.hostname not in (None, 'localhost', '127.0.0.1', '::1')


def _remove_expired() -> None:
    for name in [x for x, (expires, _) in _files.items() if expires < time.monotonic()]:
        del _files[name]


def publish(data: bytes, extension: str) -> str:
    _remove_expired()
    name = f'{secrets.token_urlsafe(32)}.{extension}'
    _files[name] = (time.monotonic() + LINK_LIFETIME, data)
    return f"{config.WEBAPP_BASE_URL.rstrip('/')}{PUBLIC_PATH}{name}"


def unpublish(url: str) -> None:
    _files.pop(url.rsplit('/', 1)[-1], None)


def get_file(name: str) -> bytes | None:
    _remove_expired()
    return _files[name][1] if name in _files else None
