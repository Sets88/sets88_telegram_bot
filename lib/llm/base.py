"""What is common for all providers"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from lib.structs import AIProvider, UniversalMessage
from lib.tool_catalog import add_catalog, get_tool_parameters  # noqa: F401
from lib.tool_context import ToolContext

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

    def get_tools(self, context: ToolContext) -> list[dict[str, Any]]:
        conversation = self.conversation_manager
        tools = [
            tool for tool in conversation.config.tools or []
            if self.tools_provider in tool.providers and tool.is_enabled(conversation, context)
        ]
        return [
            self.format_tool(tool.for_request(conversation, context))
            for tool in add_catalog(tools, conversation, context)
        ]

    @abstractmethod
    def get_request_parameters(self, context: ToolContext) -> dict[str, Any]:
        pass
