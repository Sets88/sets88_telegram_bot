import asyncio
import json
import os
import uuid
from collections import OrderedDict
from contextlib import aclosing, contextmanager
from dataclasses import replace
from datetime import datetime
from html import unescape
from time import time
from typing import Any, AsyncGenerator, Iterator
from urllib.parse import unquote

from lib.agent_loop import run_agent_loop
from lib.agents import AgentTool
from lib.audio import MAX_LLM_AUDIO_SIZE
from lib.incoming import IncomingMessages
from lib.llm.anthropic_provider import AnthropicConverter, ClaudeInstance, claude_instance
from lib.llm.base import RequestDataConverter
from lib.llm.ollama_provider import OllamaConverter, OllamaInstance, ollama_instance
from lib.llm.openai_provider import (
    OpenAIConverter, OpenAIInstance, OpenRouterConverter, OpenRouterInstance, openai_instance, openrouter_instance
)
from lib.storage import PROJECT_PATH, write_json
from lib.structs import AIProvider, ConversationConfig, LLMModel, MessageRole, MessageType, UniversalMessage
from lib.tool_catalog import CATALOG_TOOLS
from lib.tool_context import ToolContext
from logger import logger


MAX_CACHED_IMAGES = 50
MAX_LLM_DOCUMENTS_SIZE = 21 * 1024 * 1024  # Claude accepts requests up to 32 MB, base64 is a third bigger
QUESTION_TYPES = (MessageType.TEXT, MessageType.IMAGE, MessageType.AUDIO, MessageType.DOCUMENT)
AUDIO_IS_NOT_HEARD = (
    '[You can not hear the recording sent here. If its content is needed, recognize it by audio_id with a tool '
    'or ask the user, do not guess]'
)
DOCUMENT_IS_NOT_READ = (
    '[The user sent a PDF file "{}", but you can not read it. Say so in your answer and do not guess what is in it, '
    'the user can choose a model with 📄 in the options]'
)


def _normalize_urls(text: str) -> str:
    """The same address looks different in HTML, JSON and plain text"""
    return unquote(unescape(text.replace('\\/', '/')))


def _get_strings(value: Any) -> Iterator[str]:
    """All strings of tool arguments. Some of them are JSON, tools decode it, so its strings are needed too"""
    if isinstance(value, dict):
        value = [*value.keys(), *value.values()]
    if isinstance(value, list):
        for item in value:
            yield from _get_strings(item)
    elif isinstance(value, str):
        yield value
        try:
            decoded = json.loads(value, strict=False)
        except (ValueError, RecursionError):
            return
        yield from _get_strings(decoded)


class ConversationManager:
    def __init__(self):
        self.parent_manager: 'ConversationManager | None' = None
        self.id = round(time())
        self.converters: dict[AIProvider, RequestDataConverter] = {
            AIProvider.OPENAI: OpenAIConverter(self),
            AIProvider.ANTHROPIC: AnthropicConverter(self),
            AIProvider.OLLAMA: OllamaConverter(self),
            AIProvider.OPENROUTER: OpenRouterConverter(self),
        }
        self.messages: list[UniversalMessage] = []
        self.config: ConversationConfig = ConversationConfig()
        self.user_id: int | None = None
        self.group_id: int | None = None  # None is for the private chat
        self.role_name: str | None = None
        self.memory: dict[str, Any] | None = None
        self.data_cache: OrderedDict[str, str | bytes] = OrderedDict()
        self.found_urls: set[str] = set()  # by the web search of providers, it is not stored in messages
        self.lock = asyncio.Lock()  # one answer at a time
        self.incoming = IncomingMessages()
        self.postponed_ids: set[str] = set()  # not answered questions which are before the dialog of a call
        self.openai_instance: OpenAIInstance = openai_instance
        self.claude_instance: ClaudeInstance = claude_instance
        self.ollama_instance: OllamaInstance = ollama_instance
        self.openrouter_instance: OpenRouterInstance = openrouter_instance
        self.last_message_time: float = time()

    def refresh_last_message_time(self) -> None:
        self.last_message_time = time()

    def is_old_conversation(self, threshold_seconds: int) -> bool:
        if self.messages and (self.last_message_time + threshold_seconds < time()):
            return True
        return False

    def invoke_subagent(self) -> 'ConversationManager':
        """Creates a new ConversationManager that copies the configuration, has shared memory and a cache"""
        sub_conversation = ConversationManager()
        sub_conversation.parent_manager = self
        sub_conversation.user_id = self.user_id
        sub_conversation.config = replace(self.config, one_off=False, output_hint=None)
        sub_conversation.memory = self.memory
        sub_conversation.data_cache = self.data_cache
        return sub_conversation

    def set_user_id(self, user_id: int | None):
        self.user_id = user_id

    def cache_data(self, data: str | bytes) -> str:
        data_id = uuid.uuid4().hex
        self.data_cache[data_id] = data
        while len(self.data_cache) > MAX_CACHED_IMAGES:
            self.data_cache.popitem(last=False)
        return data_id

    def get_cached_data(self, data_id: str) -> str | bytes | None:
        return self.data_cache.get(data_id)

    def set_model(self, model: LLMModel):
        self.config = replace(self.config, model=model)
        if model.thinking:
            self.set_config_param('thinking', True)

    def set_config_param(self, param: str, value: Any):
        self.config = replace(self.config, **{param: value})

    def get_system_prompt(self) -> str:
        prompt = "You are a helpful assistant"
        if self.config.system_prompt:
            prompt = self.config.system_prompt

        if self.memory is None and self.config.memory:
            self.load_memory()

        if self.memory and self.config.memory:
            prompt += "\n\nYour memory:\n"
            for key, value in self.memory.items():
                prompt += f"- {key}: {value}\n"

        if self.config.output_hint:
            prompt += f"\n\n{self.config.output_hint}"

        return prompt

    def get_memory_path(self) -> str:
        return os.path.join(PROJECT_PATH, 'memory', os.path.basename(f'{self.user_id}_memory.json'))

    def load_memory(self) -> None:
        if not self.user_id:
            return

        full_path = self.get_memory_path()

        # The same object is used by sub-agents and conversations of the user in other chats
        if self.memory is None:
            self.memory = {}
        self.memory.clear()

        if not os.path.exists(full_path):
            return

        try:
            with open(full_path, 'r') as f:
                for key, value in json.load(f).items():
                    self.memory[key] = value
        except (FileNotFoundError, json.JSONDecodeError):
            return
        except Exception as exc:
            logger.error(f"Error loading memory: {exc}")

    def save_memory(self) -> None:
        if self.memory is None:
            self.load_memory()

        if not self.user_id:
            return

        full_path = self.get_memory_path()

        try:
            write_json(full_path, self.memory)
        except Exception as exc:
            logger.error(f"Error saving memory: {exc}")

    def add_memory(self, key: str, value: Any) -> None:
        if not self.user_id:
            return

        self.memory[key] = value
        self.save_memory()

    def delete_memory(self, key: str) -> None:
        if not self.user_id:
            return

        if key in self.memory:
            del self.memory[key]
            self.save_memory()

    def add_message(
        self,
        role: MessageRole,
        content: str,
        content_type: MessageType = MessageType.TEXT,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        tool_call_params: dict[str, Any] | None = None,
        image_id: str | None = None,
        file_name: str | None = None,
        file_ids: list[str] | None = None,
        is_continued: bool = False
    ) -> UniversalMessage:
        """`is_continued` is for a late part of the previous question, "One Off" mode keeps what it belongs to"""
        self.last_message_time = time()

        # Only a new question starts from scratch: a photo and its caption are two messages of one question,
        # and calls of the tools are parts of one answer
        is_question = role == MessageRole.USER and content_type in QUESTION_TYPES
        if self.config.one_off is True and is_question and not is_continued and not self.has_unanswered_question():
            self.messages.clear()

        message = UniversalMessage(
            id=str(uuid.uuid4()),
            role=role,
            content=content,
            content_type=content_type,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            tool_call_params=tool_call_params,
            image_id=image_id,
            file_name=file_name,
            file_ids=file_ids or []
        )

        self.messages.append(message)
        return message

    def _renew_id(self) -> None:
        # It is the name of the file, so it must differ even within one second
        self.id = max(round(time()), self.id + 1)

    def clear_conversation(self, older_than: int | None = None) -> None:
        # regernerate id to keep previous conversation saved
        self._renew_id()

        if older_than is None:
            self.messages.clear()
            self.found_urls.clear()
            return

        current_time = datetime.now()
        self.messages = [
            msg for msg in self.messages
            if (current_time - msg.timestamp).total_seconds() < older_than
        ]

    def has_unanswered_question(self) -> bool:
        if not self.messages:
            return False
        last = self.messages[-1]
        return last.role == MessageRole.USER and last.content_type in QUESTION_TYPES

    def _get_open_question(self) -> list[UniversalMessage]:
        """All the last messages without an answer"""
        start = len(self.messages)
        while start and self.messages[start - 1].role == MessageRole.USER \
                and self.messages[start - 1].content_type in QUESTION_TYPES:
            start -= 1
        return self.messages[start:]

    @contextmanager
    def add_finished_dialog(self, phrases: list[tuple[MessageRole, str]]) -> Iterator[None]:
        """Wraps saving of the conversation with the dialog of a call, in "One Off" mode it is not needed after that.

        Questions which are about to be answered stay the last ones, otherwise they would look answered. Nothing waits for
        the others, and they could have been discussed in the call, so they are before it. See also `resume_question`
        """
        question = self._get_open_question()
        waiting_ids = self.incoming.get_waiting_ids()
        start = next((i for i, x in enumerate(question) if x.id in waiting_ids), len(question))
        postponed, waiting = question[:start], question[start:]
        history = self.messages[:len(self.messages) - len(question)]
        if self.config.one_off:
            # There could be several calls in a row
            history = [x for x in history if x.id in self.postponed_ids]
        self.postponed_ids = self.postponed_ids | {x.id for x in postponed}

        self.messages = [*history, *postponed]
        for role, text in phrases:
            self.add_message(role, text, is_continued=True)
        self.messages.extend(waiting)
        try:
            yield
        finally:
            if self.config.one_off:
                # The next answer must not overwrite the file with the call
                self._renew_id()
                if waiting:
                    self.messages = waiting

    def resume_question(self) -> None:
        """The user has requested the answer with a button, but there was a call after the question"""
        if self.has_unanswered_question():
            return
        question = [x for x in self.messages if x.id in self.postponed_ids]
        if question:
            others = [x for x in self.messages if x.id not in self.postponed_ids]
            self.messages = question if self.config.one_off else [*others, *question]

    def get_valid_messages(self) -> list[UniversalMessage]:
        """Messages which the current model accepts: without tool calls which lost their pair and extra recordings"""
        calls = {x.tool_call_id for x in self.messages if x.content_type == MessageType.TOOL_USE}
        results = {x.tool_call_id for x in self.messages if x.content_type == MessageType.TOOL_RESULT}
        paired = calls & results
        return [
            x for x in self._replace_unreadable_files()
            if x.content_type not in (MessageType.TOOL_USE, MessageType.TOOL_RESULT) or x.tool_call_id in paired
        ]

    def _replace_unreadable_files(self) -> list[UniversalMessage]:
        """The model may have been switched to another one, others limit the total size, so the newest are kept"""
        model = self.config.model
        available = {
            MessageType.AUDIO: MAX_LLM_AUDIO_SIZE if model and model.audio else 0,
            MessageType.DOCUMENT: MAX_LLM_DOCUMENTS_SIZE if model and model.documents else 0
        }
        messages: list[UniversalMessage] = []
        for message in reversed(self.messages):
            kind = message.content_type
            if kind in available:
                size = len(message.content) * 3 // 4  # base64
                # An older file must not be seen instead of a newer one which doesn't fit
                if size <= available[kind]:
                    available[kind] -= size
                else:
                    available[kind] = 0
                    note = AUDIO_IS_NOT_HEARD
                    if kind == MessageType.DOCUMENT:
                        note = DOCUMENT_IS_NOT_READ.format(message.file_name)
                    message = replace(message, content=note, content_type=MessageType.TEXT, file_ids=[])
            messages.append(message)
        return messages[::-1]

    def has_file(self, file_id: str) -> bool:
        """The current model sees this file and will see it in the next question"""
        return not self.config.one_off and any(file_id in x.file_ids for x in self.get_valid_messages())

    def remove_document(self, file_id: str) -> None:
        """Before the same PDF is added again"""
        self.messages = [
            x for x in self.messages if x.content_type != MessageType.DOCUMENT or file_id not in x.file_ids
        ]

    def remove_documents(self) -> bool:
        """A file refused by the model would break all next answers"""
        count = len(self.messages)
        self.messages = [x for x in self.messages if x.content_type != MessageType.DOCUMENT]
        return len(self.messages) < count

    def get_unknown_urls(self, urls: list[str]) -> set[str]:
        """
        Addresses which the model has not got from the user, tools or search. It could make them up on demand of a page
        it has read, to send private data to somebody. A part of a known address is known too, there is nothing new in it
        """
        calls = {
            x.tool_call_id: '\n'.join(map(_normalize_urls, _get_strings(x.tool_call_params)))
            for x in self.messages if x.content_type == MessageType.TOOL_USE
        }
        # Text and what the model wrote itself to get it: a tool can repeat its arguments, for example in an error
        sources = [(_normalize_urls(x), '') for x in self.found_urls]
        for message in self.messages:
            if message.content_type == MessageType.TOOL_RESULT:
                if message.content.startswith('ERROR: '):
                    continue  # it is about the arguments, there is nothing found in it
                sources.append((_normalize_urls(message.content), calls.get(message.tool_call_id, '')))
            elif message.content_type == MessageType.TEXT and message.role == MessageRole.USER:
                sources.append((_normalize_urls(message.content), ''))

        def is_known(url: str) -> bool:
            url = _normalize_urls(url)
            return any(url in text and url not in arguments for text, arguments in sources)

        return {x for x in urls if not is_known(x)}

    def get_tool(self, tool_name: str) -> AgentTool | None:
        for tool in self.config.tools or []:
            if tool.type == 'function' and tool.name == tool_name:
                return tool
        return CATALOG_TOOLS.get(tool_name)

    def get_tool_names(self) -> list[str]:
        return [tool.name for tool in self.config.tools or [] if tool.type == 'function']

    def dump(self) -> dict[str, Any]:
        return {
            'messages': [msg for msg in self.messages],
            'config': self.config,
        }

    async def make_request(
        self,
        context: ToolContext
    ) -> AsyncGenerator[str|None, None]:
        if not self.config.model:
            raise ValueError("Model is not set for the conversation.")

        provider = self.config.model.provider
        instances = {
            AIProvider.OPENAI: self.openai_instance,
            AIProvider.ANTHROPIC: self.claude_instance,
            AIProvider.OLLAMA: self.ollama_instance,
            AIProvider.OPENROUTER: self.openrouter_instance,
        }
        # System prompt and tools are fixed for the whole turn, reasoning is only valid with the same ones
        request_data = self.converters[provider].get_request_parameters(context)
        turn = instances[provider].start_turn(request_data)

        async with aclosing(run_agent_loop(self, turn, context)) as answer:
            async for chunk in answer:
                yield chunk
