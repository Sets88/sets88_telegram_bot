"""How many paid media every user makes in a day, kept between restarts"""
import json
import os
from datetime import date
from typing import Any

import config
from lib import user_settings
from lib.media_models import InputError
from lib.permissions import get_permission
from lib.storage import write_json
from logger import logger


# Runs a day. Changed by MEDIA_DAILY_LIMITS in the config and by `media_daily_limits` in the permissions of a user,
# admins have no limit
DEFAULT_LIMITS = {'image': 100, 'video': 10, 'music': 20, 'speech': 200}

_usage: dict[str, Any] | None = None


class MediaLimitError(InputError):
    """The text is shown to the user or to LLM"""


def get_path() -> str:
    # This directory is already kept outside of the container
    return os.path.join(user_settings.SETTINGS_PATH, 'media_usage.json')


def get_limit(user_id: int, kind: str) -> int | None:
    if get_permission(user_id, 'is_admin'):
        return None
    limits = {
        **DEFAULT_LIMITS, **(getattr(config, 'MEDIA_DAILY_LIMITS', None) or {}),
        **(get_permission(user_id, 'media_daily_limits') or {})
    }
    return limits[kind]


def _get_today() -> dict[str, dict[str, int]]:
    global _usage
    if _usage is None:
        try:
            with open(get_path(), encoding='utf-8') as fh:
                _usage = json.load(fh)
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            logger.error(f'Failed to load the usage of media: {exc}')
    today = date.today().isoformat()
    if not isinstance(_usage, dict) or _usage.get('date') != today or not isinstance(_usage.get('users'), dict):
        _usage = {'date': today, 'users': {}}
    return _usage['users']


def _change(user_id: int, kind: str, change: int) -> None:
    counts = _get_today().setdefault(str(user_id), {})
    counts[kind] = max(counts.get(kind, 0) + change, 0)
    try:
        write_json(get_path(), _usage)
    except OSError as exc:
        logger.error(f'Failed to save the usage of media: {exc}')


def reserve(user_id: int, kind: str) -> None:
    """Before the run, so that several ones started at once can't exceed the limit"""
    limit = get_limit(user_id, kind)
    if limit is not None and _get_today().get(str(user_id), {}).get(kind, 0) >= limit:
        raise MediaLimitError(f'The daily limit is reached: {limit} for {kind}. Try again tomorrow')
    _change(user_id, kind, 1)


def refund(user_id: int, kind: str) -> None:
    _change(user_id, kind, -1)
