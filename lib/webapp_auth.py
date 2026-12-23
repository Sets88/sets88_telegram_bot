"""
Authentication for web apps.

Two kinds of credentials are used:
- Telegram initData: signed by Telegram, identifies the user for the whole bot
- app token: signed by us, identifies the user for ONE user-generated app only.
  User-generated apps are untrusted code, so they never get to see the real initData.
  The token has the same format as initData, so telegram-web-app.js can parse it.
"""
import hashlib
import hmac
import json
import re
import time
from typing import Any
from urllib.parse import parse_qsl, urlencode

import config
from logger import logger


MAX_AUTH_AGE = 24 * 3600
MAX_CLOCK_SKEW = 300

TELEGRAM_KEY = b'WebAppData'
APP_TOKEN_KEY = b'GptchatBotAppToken'

APP_ID_RE = re.compile(r'(?:\d+|anon)_[0-9A-Za-z-]+')


def is_valid_app_id(app_id: str) -> bool:
    return bool(APP_ID_RE.fullmatch(app_id))


def is_user_allowed(user_id: int | str) -> bool:
    """Empty ALLOWED_USER_IDS means the bot is open to everyone"""
    return not config.ALLOWED_USER_IDS or str(user_id) in config.ALLOWED_USER_IDS


def _sign(params: dict[str, str], key: bytes) -> str:
    data_check_string = '\n'.join(f'{k}={v}' for k, v in sorted(params.items()))
    secret_key = hmac.new(key, config.TELEGRAM_TOKEN.encode(), hashlib.sha256).digest()
    return hmac.new(secret_key, data_check_string.encode(), hashlib.sha256).hexdigest()


def _validate(raw: str, key: bytes) -> dict[str, str] | None:
    """Check signature and age, return signed params"""
    try:
        # parse_qsl already decodes values, they must not be decoded again
        params = dict(parse_qsl(raw, keep_blank_values=True))
        received_hash = params.pop('hash', '')

        if not hmac.compare_digest(_sign(params, key).encode(), received_hash.encode()):
            return None

        age = time.time() - int(params['auth_date'])
        if age > MAX_AUTH_AGE or age < -MAX_CLOCK_SKEW:
            logger.info('Web app credentials expired')
            return None

        return params
    except (KeyError, ValueError) as exc:
        logger.error(f'Malformed web app credentials: {type(exc).__name__}')
        return None


def _get_user(params: dict[str, str]) -> dict[str, Any] | None:
    try:
        user = json.loads(params['user'])
        user['id'] = int(user['id'])
        return user
    except (KeyError, TypeError, ValueError):
        return None


def validate_init_data(init_data: str) -> dict[str, Any] | None:
    """Validate Telegram initData, return the Telegram user or None"""
    params = _validate(init_data, TELEGRAM_KEY)
    return _get_user(params) if params else None


def create_app_token(init_data: str, app_id: str) -> str | None:
    """Exchange valid initData for a token which works only for the given app"""
    params = _validate(init_data, TELEGRAM_KEY)
    if not params or not _get_user(params):
        return None

    # auth_date is inherited, so a token never outlives the initData it was made from
    token_params = {
        'app_id': app_id,
        'auth_date': params['auth_date'],
        'user': params['user'],
    }
    return urlencode({**token_params, 'hash': _sign(token_params, APP_TOKEN_KEY)})


def validate_app_token(token: str) -> tuple[dict[str, Any], str] | None:
    """Validate app token, return (user, app_id) or None"""
    params = _validate(token, APP_TOKEN_KEY)
    if not params or 'app_id' not in params:
        return None

    user = _get_user(params)
    return (user, params['app_id']) if user else None
