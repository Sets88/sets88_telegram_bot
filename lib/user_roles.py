"""Roles created by the users, they are kept next to the settings"""
import json
import os
from typing import Any, Iterable

from lib import user_settings
from lib.storage import write_json


MAX_ROLES = 50
MAX_NAME = 32
MAX_PROMPT = 50000
MAX_TURN_PROMPT = 2000  # Jev reads it after every pause and has to be fast

# `model` is a key of AVAILABLE_LLM_MODELS, None is the default model of the bot
# `turn_prompt` and `max_pause` are for calls: what Jev has to know about the speech of the user, and how many seconds
# an unfinished phrase is waited for, None is the default
DEFAULT_ROLE_PARAMS: dict[str, Any] = {
    'system_prompt': '', 'model': None, 'one_off': False, 'thinking': True, 'turn_prompt': '', 'max_pause': None
}


class RoleError(Exception):
    """The text is shown to the user"""


def _get_path(user_id: int) -> str:
    return os.path.join(user_settings.SETTINGS_PATH, f'{int(user_id)}_roles.json')


def get_user_roles(user_id: int) -> dict[str, dict[str, Any]]:
    # A broken file is an error: if it was taken for an empty one, the next change would erase all the roles
    try:
        with open(_get_path(user_id), encoding='utf-8') as fh:
            return {name: DEFAULT_ROLE_PARAMS | role for name, role in json.load(fh).items()}
    except FileNotFoundError:
        return {}


def _save(user_id: int, roles: dict[str, dict[str, Any]]) -> None:
    write_json(_get_path(user_id), roles, ensure_ascii=False, indent=2)


def check_name(user_id: int, name: str | None, reserved: Iterable[str], old_name: str | None = None) -> str:
    name = (name or '').strip()
    if not name or len(name) > MAX_NAME or '\n' in name or name.startswith('/'):
        raise RoleError(f'The name must be a single line up to {MAX_NAME} characters and can not start with "/"')
    taken = {x.lower() for x in (*reserved, *get_user_roles(user_id)) if x != old_name}
    if name.lower() in taken:
        raise RoleError(f'The role "{name}" already exists, choose another name')
    return name


def check_prompt(prompt: str | None, limit: int = MAX_PROMPT) -> str:
    prompt = (prompt or '').strip()
    if not prompt:
        raise RoleError('The prompt must be a text')
    if len(prompt) > limit:
        raise RoleError(f'The prompt is too long, the limit is {limit} characters')
    return prompt


def add_role(user_id: int, name: str, prompt: str) -> None:
    roles = get_user_roles(user_id)
    if len(roles) >= MAX_ROLES:
        raise RoleError(f'You already have {MAX_ROLES} roles, delete some of them first')
    roles[name] = DEFAULT_ROLE_PARAMS | {'system_prompt': prompt}
    _save(user_id, roles)


def update_role(user_id: int, name: str, **params: Any) -> None:
    roles = get_user_roles(user_id)
    if name in roles:
        roles[name].update(params)
        _save(user_id, roles)


def rename_role(user_id: int, name: str, new_name: str) -> None:
    _save(user_id, {new_name if x == name else x: role for x, role in get_user_roles(user_id).items()})


def delete_role(user_id: int, name: str) -> None:
    roles = get_user_roles(user_id)
    if roles.pop(name, None):
        _save(user_id, roles)
