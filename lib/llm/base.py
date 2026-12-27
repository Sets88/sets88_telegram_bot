"""What is common for all providers"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from lib.structs import AIProvider, UniversalMessage
from lib.tool_catalog import add_catalog, get_tool_parameters  # noqa: F401

if TYPE_CHECKING:
    from lib.agents import AgentTool
    from lib.llm.conversation import ConversationManager


LLM_RESPONSE_TIMEOUT = 5000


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
        tools = [
            tool for tool in conversation.config.tools or []
            if self.tools_provider in tool.providers and tool.is_enabled(conversation, extra_params)
        ]
        return [
            self.format_tool(tool.for_request(conversation, extra_params))
            for tool in add_catalog(tools, conversation, extra_params)
        ]

    @abstractmethod
    def get_request_parameters(self, extra_params: dict[str, Any]) -> dict[str, Any]:
        pass
