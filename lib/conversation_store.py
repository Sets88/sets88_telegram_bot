"""Conversations of the users: one for the chat, calls and web apps. They live in the memory until a restart"""
import os
from typing import Any, Type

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

conversations: dict[int, ConversationManager] = {}


def get_role(user_id: int, name: str) -> dict[str, Any] | None:
    if name in CHAT_ROLES:
        return CHAT_ROLES[name]
    role = user_roles.get_user_roles(user_id).get(name)
    if role:
        # The model may have been removed from the bot since then
        model = AVAILABLE_LLM_MODELS.get(role['model']) or AVAILABLE_LLM_MODELS[config.DEFAULT_LLM_MODEL]
        return role | {'model': model}
    return None


def apply_role(user_id: int, conversation: ConversationManager, name: str) -> str:
    """Returns the name of the role which is really applied"""
    role = get_role(user_id, name)
    if not role:
        name = DEFAULT_ROLE
        role = CHAT_ROLES[name]

    conversation.set_config_param('system_prompt', role['system_prompt'])
    if 'one_off' in role:
        conversation.set_config_param('one_off', role['one_off'])
    conversation.set_config_param('turn_prompt', role.get('turn_prompt'))
    conversation.set_config_param('max_pause', role.get('max_pause'))

    model: LLMModel | None = role.get('model')
    if not model or not is_llm_model_allowed(user_id, model):
        model = AVAILABLE_LLM_MODELS[config.DEFAULT_LLM_MODEL]
    conversation.set_model(model)
    # After the model: it turns thinking on
    if 'thinking' in role:
        conversation.set_config_param('thinking', role['thinking'])
    return name


def start_conversation(user_id: int) -> ConversationManager:
    """A new one instead of the previous one"""
    manager = ConversationManager()

    apply_role(user_id, manager, DEFAULT_ROLE)
    manager.set_config_param('max_tokens', DEFAULT_MAX_TOKENS)

    if is_permitted(user_id, 'can_use_tools'):
        tools = [x() for x in DEFAULT_TOOLS]
        manager.set_config_param('tools', tools)

    if is_permitted(user_id, 'can_use_memory_tool') and get_settings(user_id)['memory']:
        manager.set_config_param('memory', True)

    manager.set_user_id(user_id)
    for name in MEDIA_SETTINGS:
        manager.set_config_param(name, get_settings(user_id)[name])

    conversations[user_id] = manager
    return manager


def get_conversation(user_id: int) -> ConversationManager:
    return conversations.get(user_id) or start_conversation(user_id)


def save_conversation(user_id: int, conversation: ConversationManager) -> None:
    name = f'{user_id}_{get_user_display_name(user_id)}_{conversation.id}.json'
    write_json(os.path.join(CONV_PATH, name), conversation.dump(), cls=ConvEncoder)
