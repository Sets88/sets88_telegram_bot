"""What is common for all providers"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Literal, get_args

from lib.structs import AIProvider, UniversalMessage

if TYPE_CHECKING:
    from lib.agents import AgentTool
    from lib.llm.conversation import ConversationManager


LLM_RESPONSE_TIMEOUT = 5000


def get_type_data(ptype: type) -> tuple[str, tuple[str] | None]:
    if ptype == str:
        return "string", None
    elif ptype == int:
        return "integer", None
    elif ptype == float:
        return "number", None
    elif ptype == bool:
        return "boolean", None
    elif ptype == list[str]:
        return "array", None
    elif ptype == dict:
        return "object", None
    elif hasattr(ptype, '__origin__') and ptype.__origin__ == Literal:
        return 'string', list(get_args(ptype))


def get_tool_parameters(tool: AgentTool, describe_enum: bool = False) -> dict[str, Any]:
    """JSON schema of the tool's arguments"""
    properties: dict[str, Any] = {}

    for key, value in (tool.schema or {}).items():
        ptype, enum_list = get_type_data(value.ptype)
        properties[key] = {'type': ptype, 'description': value.description}
        if ptype == 'array':
            properties[key]['items'] = {'type': 'string'}
        if ptype == 'object':
            properties[key]['additionalProperties'] = True
        if enum_list:
            properties[key]['enum'] = enum_list
            if describe_enum:
                properties[key]['description'] = f"{value.description} Possible values: {', '.join(enum_list)}"

    return {
        'type': 'object',
        'properties': properties,
        'required': [key for key, value in (tool.schema or {}).items() if value.required]
    }


class RequestDataConverter(ABC):
    tools_provider: AIProvider  # whose tools the provider understands

    def __init__(self, conversation_manager: 'ConversationManager') -> None:
        self.conversation_manager = conversation_manager

    @abstractmethod
    def messages_to_provider_format(
        self,
        messages: list[UniversalMessage]
    ) -> list[dict[str, Any]]:
        pass

    @abstractmethod
    def format_tool(self, tool: AgentTool) -> dict[str, Any]:
        pass

    def get_tools(self, extra_params: dict[str, Any]) -> list[dict[str, Any]]:
        conversation = self.conversation_manager
        return [
            self.format_tool(tool.for_request(conversation, extra_params)) for tool in conversation.config.tools or []
            if self.tools_provider in tool.providers and tool.is_enabled(conversation, extra_params)
        ]

    @abstractmethod
    def get_request_parameters(self, extra_params: dict[str, Any]) -> dict[str, Any]:
        pass
