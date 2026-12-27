from typing import Any, AsyncGenerator

import anthropic

import config
from logger import logger
from lib.agent_loop import ProviderTurn, StepResult, ToolCall, ToolResult
from lib.agents import AgentTool
from lib.documents import PDF_PREFIX
from lib.llm.base import LLM_RESPONSE_TIMEOUT, RequestDataConverter, get_tool_parameters
from lib.structs import AIProvider, MessageRole, MessageType, UniversalMessage
from lib.tool_context import ToolContext


ASK_MAX_TOKENS = 64000  # Reasoning is counted too


class AnthropicConverter(RequestDataConverter):
    tools_provider = AIProvider.ANTHROPIC

    def messages_to_provider_format(
        self,
        messages: list[UniversalMessage]
    ) -> list[dict[str, Any]]:
        model = self.conversation_manager.config.model

        result_messages: list[dict[str, Any]] = []

        for msg in messages:
            if msg.content_type == MessageType.TEXT:
                result_messages.append({
                    "role": msg.role.value,
                    "content": msg.content
                })
            elif msg.content_type == MessageType.IMAGE and model.vision:
                # Remove the "data:image/jpeg;base64," prefix if present
                image = msg.content[msg.content.index(',') +1 :]
                result_messages.append({
                    "role": msg.role.value,
                    "content": [
                        {
                            'type': 'text',
                            'text': f"uploaded file with image_id: {msg.image_id} use it as reference"
                        },
                        {
                            'type': 'image',
                            'source': {
                                'type': 'base64',
                                'media_type': 'image/jpeg',
                                'data': image
                            }
                        }
                    ]
                })
            elif msg.content_type == MessageType.DOCUMENT:
                result_messages.append({
                    "role": msg.role.value,
                    "content": [
                        {
                            'type': 'document',
                            'title': msg.file_name,
                            'source': {
                                'type': 'base64',
                                'media_type': 'application/pdf',
                                'data': msg.content.removeprefix(PDF_PREFIX)
                            }
                        }
                    ]
                })
            elif msg.content_type == MessageType.TOOL_USE and model.tool_calling:
                result_messages.append({
                    "role": MessageRole.ASSISTANT.value,
                    "content": [
                        {
                            "id": msg.tool_call_id,
                            "input": msg.tool_call_params or {},
                            "name": msg.tool_name,
                            "type": "tool_use"
                        }
                    ]
                })
            elif msg.content_type == MessageType.TOOL_RESULT and model.tool_calling:
                result_messages.append({
                    "role": MessageRole.USER.value,
                    "content": [
                        {
                            "tool_use_id": msg.tool_call_id,
                            "content": msg.content,
                            "type": "tool_result"
                        }
                    ]
                })

        return self.merge_messages(result_messages)

    @staticmethod
    def merge_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Results of parallel tool calls must be in one message right after the calls"""
        merged: list[dict[str, Any]] = []
        for message in messages:
            content = message['content']
            if isinstance(content, str):
                content = [{'type': 'text', 'text': content}]
            if merged and merged[-1]['role'] == message['role']:
                merged[-1]['content'].extend(content)
            else:
                merged.append({'role': message['role'], 'content': list(content)})
        return merged

    def format_tool(self, tool: AgentTool) -> dict[str, Any]:
        tool_data: dict[str, Any] = {'name': tool.name}
        if tool.type == 'function':
            tool_data['description'] = tool.description
            tool_data['input_schema'] = get_tool_parameters(tool)
        else:
            tool_data['type'] = tool.type
        tool_data.update(tool.params or {})
        return tool_data

    def get_request_parameters(self, context: ToolContext) -> dict[str, Any]:
        conversation = self.conversation_manager
        model = conversation.config.model

        provider_messages: list[dict[str, Any]] = self.messages_to_provider_format(
            conversation.get_valid_messages()
        )

        max_tokens = conversation.config.max_tokens or 4096

        request_data: dict[str, Any] = {
            "max_tokens": max_tokens,
            "messages": provider_messages,
            "model": model.name,
            "system": conversation.get_system_prompt(),
        }

        if not conversation.config.one_off:
            # Others do it without being asked. Without a history there is nothing to read it for
            request_data['cache_control'] = {'type': 'ephemeral'}

        if model.tool_calling:
            tools = self.get_tools(context)
            if tools:
                request_data["tools"] = tools

        if conversation.config.thinking and model.thinking:
            request_data['thinking'] = {'type': 'adaptive'}

        return request_data


class ClaudeTurn(ProviderTurn):
    def __init__(self, client: anthropic.AsyncAnthropic, request_data: dict[str, Any]) -> None:
        self.client = client
        self.request_data = request_data

    async def step(self, allow_tools: bool) -> AsyncGenerator[str, None]:
        self.result = StepResult()
        request_data = dict(self.request_data)
        if not allow_tools and 'tools' in request_data:
            # Tools themselves have to stay, reasoning of the previous steps is bound to them
            request_data['tool_choice'] = {'type': 'none'}

        async with self.client.messages.stream(**request_data) as stream:
            async for event in stream:
                yield event.text if event.type == 'text' else ''
            message = await stream.get_final_message()

        if message.stop_reason == 'pause_turn':
            self.result.paused = True
        elif message.stop_reason not in ('end_turn', 'tool_use', 'stop_sequence'):
            self.result.notice = f'The answer is incomplete: {message.stop_reason}'

        if message.content:
            self.request_data['messages'] = [
                *self.request_data['messages'], {'role': 'assistant', 'content': message.content}
            ]
        for block in message.content:
            if block.type == 'tool_use':
                self.result.tool_calls.append(ToolCall(block.id, block.name, dict(block.input or {})))
            elif block.type == 'web_search_tool_result' and isinstance(block.content, list):  # not an error
                self.result.found_urls.extend(x.url for x in block.content)

    def add_tool_results(self, results: list[tuple[ToolCall, ToolResult]]) -> None:
        # Nothing except tool results is allowed in this message
        self.request_data['messages'] = [*self.request_data['messages'], {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': call.id, 'content': result.content, 'is_error': result.is_error}
            for call, result in results
        ]}]


class ClaudeInstance:
    def __init__(self):
        self.client = anthropic.AsyncAnthropic(api_key=config.ANTHROPIC_API_KEY, timeout=LLM_RESPONSE_TIMEOUT)

    def start_turn(self, request_data: dict[str, Any]) -> ProviderTurn:
        return ClaudeTurn(self.client, request_data)

    async def ask(self, model: str, prompt: str, schema: dict[str, Any] | None = None) -> str:
        """
        One question without a conversation, with little reasoning. `schema` is JSON schema of the answer.
        An answer which is too long comes cut
        """
        output_config: dict[str, Any] = {'effort': 'low'}
        if schema:
            output_config['format'] = {'type': 'json_schema', 'schema': schema}
        async with self.client.beta.messages.stream(
            model=model,
            max_tokens=ASK_MAX_TOKENS,
            messages=[{'role': 'user', 'content': prompt}],
            output_config=output_config,
            # If the safety filter of the model stops a harmless request, another model answers
            betas=['server-side-fallback-2026-07-01'],
            fallbacks='default'
        ) as stream:
            message = await stream.get_final_message()

        if message.stop_reason == 'max_tokens':
            logger.warning(f'{model}: the answer is cut, it is too long')
        elif message.stop_reason != 'end_turn':
            raise ValueError(f'{model} gave no answer: {message.stop_reason}')
        return ''.join(x.text for x in message.content if x.type == 'text')


claude_instance = ClaudeInstance()
