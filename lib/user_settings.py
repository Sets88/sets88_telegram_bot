"""Settings of every user, kept between restarts"""
import json
import os
from typing import Any

from lib.languages import STUDY_LANGUAGES
from lib.storage import write_json
from logger import logger


SETTINGS_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'user_settings'))

DEFAULT_SETTINGS: dict[str, Any] = {
    'streaming': True,
    'stop_button': True,
    'tool_status': True,
    'draft_interval': 1.0,
    'rich_messages': True,
    'charts': True,
    'widgets': True,
    'reply_context': True,  # the model sees the message the user replies to
    # What the model can do, see Capabilities in the options. Interests has its own switch below
    'web_pages': True,
    'web_apps': True,
    'images': True,
    'video': True,
    'music': True,
    'memory': True,
    # Media models used by LLM when the user has not named another one
    'drawing_model': 'flux-3.1-image',
    'video_model': 'gemini-omni-1.2-flash',
    'music_model': 'lyria-4',
    'tts_model': 'speech-2.8-turbo',  # also reads aloud in the Greek app
    'stt_model': 'whisper-1',  # recognizes voice messages
    # In calls with the model of the chat, speed is the most important there
    'call_tts_model': 'or/eleven-flash-v2.5',
    'call_stt_model': 'or/scribe-v3',
    'interests_token': '',  # gives access to the account of the user in Interests
    'interests_enabled': True,  # can be switched off without removing the token
    'greek_level': 'A2',
    'greek_language': 'ru',  # Greek words are translated into it
}

DRAFT_INTERVALS = (0.5, 1.0, 2.0, 4.0)
GREEK_LEVELS = ('A1', 'A2', 'B1', 'B2', 'C1', 'C2')

_cache: dict[int, dict[str, Any]] = {}


def _get_path(user_id: int) -> str:
    return os.path.join(SETTINGS_PATH, f'{int(user_id)}.json')


def get_settings(user_id: int) -> dict[str, Any]:
    if user_id not in _cache:
        saved: dict[str, Any] = {}
        try:
            with open(_get_path(user_id), encoding='utf-8') as fh:
                saved = json.load(fh)
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            logger.error(f'Failed to load settings: {exc}')

        settings = dict(DEFAULT_SETTINGS)
        if isinstance(saved, dict):
            settings.update({
                key: value for key, value in saved.items()
                if key in DEFAULT_SETTINGS and type(value) is type(DEFAULT_SETTINGS[key])
            })
        if settings['draft_interval'] not in DRAFT_INTERVALS:
            settings['draft_interval'] = DEFAULT_SETTINGS['draft_interval']
        if settings['greek_level'] not in GREEK_LEVELS:
            settings['greek_level'] = DEFAULT_SETTINGS['greek_level']
        if settings['greek_language'] not in STUDY_LANGUAGES:
            settings['greek_language'] = DEFAULT_SETTINGS['greek_language']
        _cache[user_id] = settings
    return _cache[user_id]


def is_capability_on(user_id: int | None, name: str) -> bool:
    return not user_id or get_settings(user_id)[name]


def set_setting(user_id: int, key: str, value: Any) -> None:
    if key not in DEFAULT_SETTINGS:
        raise KeyError(key)
    settings = get_settings(user_id)
    settings[key] = value
    try:
        write_json(_get_path(user_id), settings)
    except OSError as exc:
        logger.error(f'Failed to save settings: {exc}')


def get_enabled_features(user_id: int, is_private: bool) -> set[str]:
    """Tools which show something in the chat, Telegram allows widgets only in private chats"""
    settings = get_settings(user_id)
    return {name for name in ('charts', 'widgets') if settings[name] and is_private}
