from __future__ import annotations
from datetime import datetime
from typing import Any
from enum import Enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lib.agents import AgentTool


class ToolError(Exception):
    """Tool failed. The text is shown to the model, so it has to explain what to do about it"""


class ToolTargetError(ToolError):
    """Only what was asked for is not available, like one site. The tool itself works and stays enabled"""


class AIProvider(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    OPENROUTER = "openrouter"


class MessageRole(Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class MessageType(Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    DOCUMENT = "document"
    TOOL_USE = "tool_use"
    TOOL_RESULT = "tool_result"


@dataclass
class LLMModel:
    provider: AIProvider
    name: str
    title: str | None = None
    thinking: bool = True
    tool_calling: bool = True
    vision: bool = True
    audio: bool = False  # listens to recordings itself, only OpenAI and OpenRouter providers support it
    documents: bool = False  # reads PDF itself, Ollama does not support it


@dataclass
class ToolParameter:
    name: str
    description: str
    ptype: type
    required: bool


@dataclass
class UniversalMessage:
    id: str
    role: MessageRole
    content: Any
    content_type: MessageType = MessageType.TEXT
    timestamp: datetime = field(default_factory=datetime.now)
    tool_name: str | None = None
    tool_call_id: str | None = None
    tool_call_params: dict[str, Any] | None = None
    image_id: str | None = None
    file_name: str | None = None
    file_ids: list[str] = field(default_factory=list)  # files of Telegram whose content is in the message


@dataclass
class ConversationConfig:
    model: LLMModel | None = None
    max_tokens: int | None = None
    system_prompt: str | None = None
    one_off: bool = False
    thinking: bool = False
    effort: str | None = None  # of the reasoning when thinking is off, None leaves it to the model
    tools: list['AgentTool'] | None = None
    memory: bool = False
    drawing_model: str | None = None
    video_model: str | None = None
    music_model: str | None = None
    tts_model: str | None = None
    stt_model: str | None = None
    call_tts_model: str | None = None
    call_stt_model: str | None = None
    turn_prompt: str | None = None  # for Jev, which finds the end of a phrase in calls
    max_pause: float | None = None  # seconds in calls, None is the default
    output_hint: str | None = None  # how to format the answer, depends on where it is shown
