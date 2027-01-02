"""Conversations of the users: one for every chat, the private one is also for calls and web apps.

They live in the memory until a restart
"""
import os
from typing import Any, Collection, Type

import config
from lib import user_roles
from lib.agents import (
    AgentTool, AntropicWebSearchAgentTool, CreateQrCodeAgentTool, FetchUrlAgentTool, GetCurrentTimeAgentTool,
    ImageGenerationAgentTool, LoadImagesAgentTool, MemoryAgentTool, OpenAiWebSearchAgentTool, ReplicateAgentTool,
    ShowChartAgentTool, ShowWidgetAgentTool, SubAgentWebAppTool
)
from lib.chat_roles import get_chat_roles
from lib.interests import SubAgentInterestsTool
from lib.llm import ConversationManager
from lib.llm_models import AVAILABLE_LLM_MODELS
from lib.permissions import is_llm_model_allowed, is_permitted
from lib.storage import PROJECT_PATH, write_json
from lib.structs import LLMModel
from lib.user_helpers import get_user_display_name
from lib.user_settings import get_settings
from lib.utils import ConvEncoder


CONV_PATH = os.path.join(PROJECT_PATH, 'conv')

CHAT_ROLES = get_chat_roles(AVAILABLE_LLM_MODELS, config.DEFAULT_LLM_MODEL)
DEFAULT_ROLE = 'Assistant'
DEFAULT_MAX_TOKENS = 32768

DEFAULT_TOOLS: list[Type[AgentTool]] = [
    OpenAiWebSearchAgentTool, AntropicWebSearchAgentTool,
    MemoryAgentTool, FetchUrlAgentTool, ImageGenerationAgentTool, GetCurrentTimeAgentTool,
    ReplicateAgentTool, ShowChartAgentTool, CreateQrCodeAgentTool, ShowWidgetAgentTool, SubAgentWebAppTool,
    SubAgentInterestsTool, LoadImagesAgentTool
]

# Settings of the user which are also in the config of a conversation
MEDIA_SETTINGS = (
    'drawing_model', 'video_model', 'music_model', 'tts_model', 'stt_model', 'call_tts_model', 'call_stt_model'
)

# What the user has changed by hand in a chat doesn't follow its role anymore, together with what depends on it:
# pauses are for the prompt, and thinking is for the model
ROLE_PARAMS = {
    'system_prompt': ('system_prompt', 'turn_prompt', 'max_pause'),
    'model': ('model', 'thinking'),
    'one_off': ('one_off',)
}

# The key is the id of the user for the private chat, and (user id, chat id) for groups
conversations: dict[int | tuple[int, int], ConversationManager] = {}


def _get_key(user_id: int, chat_id: int | None) -> int | tuple[int, int]:
    # A private chat has the id of its user
    return user_id if chat_id is None or chat_id == user_id else (user_id, chat_id)


def has_conversation(user_id: int, chat_id: int | None = None) -> bool:
    return _get_key(user_id, chat_id) in conversations


def get_user_conversations(user_id: int) -> list[ConversationManager]:
    """In all chats, the private one is the first"""
    private = [conversations[user_id]] if user_id in conversations else []
    return private + [x for key, x in conversations.items() if isinstance(key, tuple) and key[0] == user_id]


def set_user_param(user_id: int, name: str, value: Any) -> None:
    """For settings of the user, they are the same in all chats"""
    for conversation in get_user_conversations(user_id):
        conversation.set_config_param(name, value)


def get_role(user_id: int, name: str) -> dict[str, Any] | None:
    if name in CHAT_ROLES:
        return CHAT_ROLES[name]
    role = user_roles.get_user_roles(user_id).get(name)
    if role:
        # The model may have been removed from the bot since then
        model = AVAILABLE_LLM_MODELS.get(role['model']) or AVAILABLE_LLM_MODELS[config.DEFAULT_LLM_MODEL]
        return role | {'model': model}
    return None


def get_role_params(user_id: int, name: str) -> dict[str, Any]:
    """Parameters of a conversation with this role, of the default one if there is no such role"""
    role = get_role(user_id, name) or CHAT_ROLES[DEFAULT_ROLE]
    model: LLMModel | None = role.get('model')
    if not model or not is_llm_model_allowed(user_id, model):
        model = AVAILABLE_LLM_MODELS[config.DEFAULT_LLM_MODEL]
    params = {
        'system_prompt': role['system_prompt'], 'turn_prompt': role.get('turn_prompt'), 'max_pause': role.get('max_pause'),
        'model': model
    }
    return params | {x: role[x] for x in ('one_off', 'thinking') if x in role}


def _set_role_params(conversation: ConversationManager, params: dict[str, Any], names: Collection[str]) -> None:
    if 'model' in names:
        conversation.set_model(params['model'])
        names = {*names, 'thinking'}  # the model turns it on
    for name in names:
        if name != 'model' and name in params:
            conversation.set_config_param(name, params[name])


def apply_role(user_id: int, conversation: ConversationManager, name: str) -> None:
    """The default one if there is no such role"""
    params = get_role_params(user_id, name)
    _set_role_params(conversation, params, params)
    conversation.role_name = name if get_role(user_id, name) else DEFAULT_ROLE


def update_role_in_chats(
    user_id: int, chat_id: int, name: str, old_params: dict[str, Any], changed: Collection[str] | None = None
) -> None:
    """After a change of the role, `old_params` are from `get_role_params` before it, without `changed` it is everything.

    The chat where the role is changed gets the new values anyway, the others keep what was set in them by hand
    """
    is_deleted = get_role(user_id, name) is None
    params = get_role_params(user_id, name)
    names = set(params) if changed is None or is_deleted else set(changed)
    current = conversations.get(_get_key(user_id, chat_id))
    for conversation in get_user_conversations(user_id):
        if conversation.role_name != name:
            continue
        kept: set[str] = set()
        if conversation is not current:
            for main, group in ROLE_PARAMS.items():
                if main in old_params and getattr(conversation.config, main) != old_params[main]:
                    kept.update(group)
        _set_role_params(conversation, params, names - kept)
        if is_deleted:
            conversation.role_name = DEFAULT_ROLE


def start_conversation(user_id: int, chat_id: int | None = None) -> ConversationManager:
    """A new one instead of the previous one in this chat"""
    manager = ConversationManager()

    apply_role(user_id, manager, DEFAULT_ROLE)
    manager.set_config_param('max_tokens', DEFAULT_MAX_TOKENS)

    if is_permitted(user_id, 'can_use_tools'):
        tools = [x() for x in DEFAULT_TOOLS]
        manager.set_config_param('tools', tools)

    if is_permitted(user_id, 'can_use_memory_tool') and get_settings(user_id)['memory']:
        manager.set_config_param('memory', True)

    manager.set_user_id(user_id)
    manager.group_id = None if chat_id == user_id else chat_id
    for name in MEDIA_SETTINGS:
        manager.set_config_param(name, get_settings(user_id)[name])

    # All conversations have the same object, otherwise they would overwrite the changes of each other in the file.
    # It is taken from the previous one too: a call or an answer may still use it
    known = get_user_conversations(user_id)
    if known:
        manager.memory = known[0].memory
    else:
        manager.load_memory()

    conversations.pop(_get_key(user_id, chat_id), None)
    conversations[_get_key(user_id, chat_id)] = manager
    return manager


def get_conversation(user_id: int, chat_id: int | None = None) -> ConversationManager:
    return conversations.get(_get_key(user_id, chat_id)) or start_conversation(user_id, chat_id)


def save_conversation(user_id: int, conversation: ConversationManager) -> None:
    # Conversations of different chats may have the same id, it is the time in seconds
    group = f'_{conversation.group_id}' if conversation.group_id is not None else ''
    name = f'{user_id}_{get_user_display_name(user_id)}_{conversation.id}{group}.json'
    write_json(os.path.join(CONV_PATH, name), conversation.dump(), cls=ConvEncoder)
