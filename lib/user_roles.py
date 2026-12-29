"""Roles created by the users, they are kept next to the settings"""
import json
import os
import unicodedata
from typing import Any, Collection, Iterable

from lib import user_settings
from lib.storage import write_json


MAX_ROLES = 50
MAX_NAME = 32
MAX_PROMPT = 50000
MAX_TURN_PROMPT = 2000  # Jev reads it after every pause and has to be fast
MAX_FILE_SIZE = MAX_PROMPT * 5  # bytes, a prompt or an exported role
LONGEST_PAUSE = 60  # seconds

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
    has_control = any(unicodedata.category(x) == 'Cc' for x in name)  # line breaks too, but not the joiners of emojis
    if not name or len(name) > MAX_NAME or has_control or name.startswith('/'):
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
    save_role(user_id, name, DEFAULT_ROLE_PARAMS | {'system_prompt': prompt})


def export_role(name: str, role: dict[str, Any]) -> str:
    return json.dumps({'name': name} | role, ensure_ascii=False, indent=2)


def parse_role(user_id: int, text: str, reserved: Iterable[str], models: Collection[str]) -> tuple[str, dict[str, Any], str]:
    """Name, parameters and a note for the user. The file may be changed by hand, so everything is checked"""
    try:
        data = json.loads(text)
        json.dumps(data, ensure_ascii=False).encode()  # a broken Unicode can't be saved
    except (ValueError, RecursionError):
        raise RoleError('This is not a correct JSON') from None
    if not isinstance(data, dict) or not all(isinstance(data.get(x), str) for x in ('name', 'system_prompt')):
        raise RoleError('There is no role in this file, it must have "name" and "system_prompt"')

    # Names can not differ only in case, so "pirate" from the file is the same role as "Pirate"
    name = data['name'].strip()
    known_name = next((x for x in get_user_roles(user_id) if x.lower() == name.lower()), None)
    name = check_name(user_id, known_name or name, reserved, known_name)

    role = DEFAULT_ROLE_PARAMS | {key: value for key, value in data.items() if key in DEFAULT_ROLE_PARAMS}
    role['system_prompt'] = check_prompt(role['system_prompt'])
    if not isinstance(role['turn_prompt'], str):
        raise RoleError('turn_prompt must be a text')
    role['turn_prompt'] = role['turn_prompt'].strip()
    if role['turn_prompt']:
        role['turn_prompt'] = check_prompt(role['turn_prompt'], MAX_TURN_PROMPT)
    if not all(isinstance(role[x], bool) for x in ('one_off', 'thinking')):
        raise RoleError('one_off and thinking must be true or false')
    pause = role['max_pause']
    if pause is not None and (type(pause) not in (int, float) or not 1 <= pause <= LONGEST_PAUSE):
        raise RoleError(f'max_pause must be null or from 1 to {LONGEST_PAUSE} seconds')
    note = ''
    if role['model'] is not None and (not isinstance(role['model'], str) or role['model'] not in models):
        note = f'The model "{str(role["model"])[:100]}" is not available, the default one is used'
        role['model'] = None
    return name, role, note


def save_role(user_id: int, name: str, role: dict[str, Any]) -> None:
    """A new one or instead of the role with this name"""
    roles = get_user_roles(user_id)
    if name not in roles and len(roles) >= MAX_ROLES:
        raise RoleError(f'You already have {MAX_ROLES} roles, delete some of them first')
    roles[name] = role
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
