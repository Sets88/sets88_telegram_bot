"""OpenAI Responses API, OpenRouter supports it as well"""
import base64
import json
from hashlib import md5
from typing import Any, AsyncGenerator, BinaryIO

from openai import AsyncOpenAI

import config
from lib.agent_loop import ProviderTurn, StepResult, ToolCall, ToolResult, parse_arguments
from lib.agents import AgentTool
from lib.llm.base import LLM_RESPONSE_TIMEOUT, RequestDataConverter, get_tool_parameters
from lib.structs import AIProvider, MessageRole, MessageType, UniversalMessage
from lib.tool_context import ToolContext


class OpenAIConverter(RequestDataConverter):
    tools_provider = AIProvider.OPENAI

    def messages_to_provider_format(
        self,
        messages: list[UniversalMessage]
    ) -> list[dict[str, Any]]:
        result_message: list[dict[str, Any]] = []

        system_prompt = self.conversation_manager.get_system_prompt()
        model = self.conversation_manager.config.model

        result_message.append({
            "role": MessageRole.SYSTEM.value,
            "content": system_prompt or "You are a helpful assistant"
        })

        for msg in messages:
            message: dict[str, Any] | None = None

            if msg.content_type == MessageType.TEXT:
                message = {
                    "role": msg.role.value,
                    "content": msg.content
                }

            elif msg.content_type == MessageType.IMAGE:
                if model.vision:
                    message = {
                        "role": msg.role.value,
                        "content": [
                            {
                                "type": "input_text",
                                "text": f"uploaded file with image_id: {msg.image_id} use it as reference"
                            },
                            {
                                "type": "input_image",
                                "image_url": msg.content
                            }
                        ]
                    }
                else:
                    message = {
                        "role": msg.role.value,
                        "content": [
                            {
                                "type": "input_text",
                                "text": f"image been provided, image_id: {msg.image_id} use it as reference"
                            },
                        ]
                    }

            elif msg.content_type == MessageType.AUDIO:
                message = {
                    "role": msg.role.value,
                    "content": [{"type": "input_audio", "audio_url": msg.content}]
                }

            elif msg.content_type == MessageType.DOCUMENT:
                message = {
                    "role": msg.role.value,
                    "content": [{"type": "input_file", "filename": msg.file_name, "file_data": msg.content}]
                }

            elif msg.content_type == MessageType.TOOL_USE and model.tool_calling:
                message = {
                    "type": "function_call",
                    "call_id": msg.tool_call_id,
                    "name": msg.tool_name,
                    "arguments": json.dumps(msg.tool_call_params)
                }

            if msg.content_type == MessageType.TOOL_RESULT and model.tool_calling:
                message = {
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id,
                    "output": msg.content
                }

            if message:
                result_message.append(message)

        return result_message

    def format_tool(self, tool: AgentTool) -> dict[str, Any]:
        tool_data: dict[str, Any] = {'type': tool.type}
        if tool.type == 'function':
            tool_data['name'] = tool.name
            tool_data['description'] = tool.description
            tool_data['parameters'] = get_tool_parameters(tool) if tool.schema else {}
            if any(x.ptype is dict for x in (tool.schema or {}).values()):
                # The API makes schemas strict by default, an object with free fields would become always empty
                tool_data['strict'] = False
        tool_data.update(tool.params or {})
        return tool_data
    def get_request_parameters(self, context: ToolContext) -> dict[str, Any]:
        conversation = self.conversation_manager
        model = conversation.config.model

        provider_messages: list[dict[str, Any]] = self.messages_to_provider_format(
            conversation.get_valid_messages()
        )

        request_data: dict[str, Any] = {
            "model": model.name,
            "input": provider_messages,
            "max_output_tokens": conversation.config.max_tokens,
        }

        if model.tool_calling:
            tools = self.get_tools(context)
            if tools:
                request_data["tools"] = tools

        if conversation.user_id:
            request_data["user"] = md5(f'aaa-{conversation.user_id}-bbb'.encode('utf-8')).hexdigest()

        if conversation.config.thinking and model.thinking:
            request_data['reasoning'] = {'effort': 'medium'}
            # Lets the model continue its reasoning after a tool call
            request_data['include'] = ['reasoning.encrypted_content']
        elif conversation.config.effort and model.thinking:
            request_data['reasoning'] = {'effort': conversation.config.effort}

        if any(x['type'] == 'web_search' for x in request_data.get('tools', [])):
            request_data['include'] = [*request_data.get('include', []), 'web_search_call.action.sources']

        return request_data


class OpenAITurn(ProviderTurn):
    def __init__(self, client: AsyncOpenAI, request_data: dict[str, Any]) -> None:
        self.client = client
        self.request_data = request_data

    async def step(self, allow_tools: bool) -> AsyncGenerator[str, None]:
        self.result = StepResult()
        request_data = dict(self.request_data)
        if not allow_tools and 'tools' in request_data:
            request_data['tool_choice'] = 'none'

        items: list[Any] = []
        async with await self.client.responses.create(**request_data, stream=True) as stream:
            async for event in stream:
                if event.type in ('response.output_text.delta', 'response.refusal.delta'):
                    yield event.delta
                    continue
                if event.type == 'response.output_item.done':
                    items.append(event.item)
                elif event.type == 'response.incomplete':
                    details = event.response.incomplete_details
                    self.result.notice = f'The answer is incomplete: {details.reason if details else "unknown reason"}'
                elif event.type == 'response.failed':
                    error = event.response.error
                    raise RuntimeError(f'Response failed: {error.message if error else "unknown error"}')
                yield ''

        self.request_data['input'] = [
            *self.request_data['input'], *(
                # Sources of the search are only for us
                item.model_dump(mode='json', exclude_none=True, exclude={'action': {'sources'}}) for item in items
            )
        ]
        for item in items:
            if item.type == 'function_call':
                arguments, error = parse_arguments(item.arguments)
                self.result.tool_calls.append(ToolCall(item.call_id, item.name, arguments, error))
            elif item.type == 'web_search_call' and item.action and item.action.type == 'search':
                self.result.found_urls.extend(x.url for x in item.action.sources or [] if getattr(x, 'url', None))

    def add_tool_results(self, results: list[tuple[ToolCall, ToolResult]]) -> None:
        self.request_data['input'] = [*self.request_data['input'], *(
            {'type': 'function_call_output', 'call_id': call.id, 'output': result.content} for call, result in results
        )]


class OpenAIInstance:
    def __init__(self):
        self.client = AsyncOpenAI(api_key=config.OPENAI_API_KEY, timeout=LLM_RESPONSE_TIMEOUT)

    def start_turn(self, request_data: dict[str, Any]) -> ProviderTurn:
        return OpenAITurn(self.client, request_data)

    async def whisper_transcribe(self, audio: BinaryIO, language: str | None = None) -> str:
        response = await self.client.audio.transcriptions.create(
            model='whisper-1',
            file=audio,
            **({'language': language} if language else {}),
        )

        return response.text

    async def image_generate(self, image_model: str, prompt: str, images: list[BinaryIO]) -> list[str]:
        if images:
            response = await self.client.images.edit(
                model=image_model,
                image=images,
                prompt=prompt
            )
        else:
            response = await self.client.images.generate(
                model=image_model,
                prompt=prompt
            )

        result_images = []

        for image_data in response.data:
            image_base64 = image_data.b64_json
            result_images.append(base64.b64decode(image_base64))

        return result_images


class OpenRouterConverter(OpenAIConverter):
    def get_request_parameters(self, context: ToolContext) -> dict[str, Any]:
        request_data = super().get_request_parameters(context)
        settings = self.conversation_manager.config
        if settings.model.name.lstrip('~').startswith('anthropic/') and not settings.one_off:
            # Other models are cached by themselves
            request_data['extra_body'] = {'cache_control': {'type': 'ephemeral'}}
        return request_data


class OpenRouterInstance(OpenAIInstance):
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=config.OPENROUTER_API_KEY,
            base_url="https://openrouter.ai/api/v1",
            timeout=LLM_RESPONSE_TIMEOUT
        )


openai_instance = OpenAIInstance()
openrouter_instance = OpenRouterInstance()
