import uuid
from typing import Any, AsyncGenerator

import ollama

import config
from lib.agent_loop import ProviderTurn, StepResult, ToolCall, ToolResult
from lib.agents import AgentTool
from lib.llm.base import LLM_RESPONSE_TIMEOUT, RequestDataConverter, get_tool_parameters
from lib.structs import AIProvider, MessageRole, MessageType, UniversalMessage
from lib.tool_context import ToolContext


class OllamaConverter(RequestDataConverter):
    tools_provider = AIProvider.OLLAMA

    def messages_to_provider_format(
        self,
        messages: list[UniversalMessage]
    ) -> list[dict[str, Any]]:
        result_messages: list[dict[str, Any]] = []

        system_prompt = self.conversation_manager.get_system_prompt()

        model = self.conversation_manager.config.model

        result_messages.append({
            # ASSISTANT role because Qwen models skip SYSTEM messages on the first round for some reason
            "role": MessageRole.ASSISTANT.value,
            "content": system_prompt or "You are a helpful assistant"
        })

        for msg in messages:
            if msg.content_type == MessageType.TEXT:
                result_messages.append({
                    "role": msg.role.value,
                    "content": msg.content
                })

            elif msg.content_type == MessageType.IMAGE:
                if  model.vision:
                    # Remove the "data:image/jpeg;base64," prefix if present
                    image = msg.content[msg.content.index(',') +1 :]
                    result_messages.append({
                        "role": msg.role.value,
                        "content": f"uploaded file with image_id: {msg.image_id} use it as reference"
                    })
                    result_messages.append({
                        "role": msg.role.value,
                        "content": "",
                        "images": [image]
                    })
                else:
                    result_messages.append({
                        "role": msg.role.value,
                        "content": f"image been provided, image_id: {msg.image_id} use it as reference"
                    })

            elif msg.content_type == MessageType.TOOL_USE and model.tool_calling:
                result_messages.append({
                    "role": MessageRole.ASSISTANT.value,
                    "content": "",
                    "tool_calls": [{
                        "function": {
                            "name": msg.tool_name,
                            "arguments": msg.tool_call_params or {}
                        }
                    }]
                })

            elif msg.content_type == MessageType.TOOL_RESULT and model.tool_calling:
                result_messages.append({
                    "role": MessageRole.TOOL.value,
                    "content": msg.content,
                    "tool_name": msg.tool_name,
                })

        return result_messages

    def format_tool(self, tool: AgentTool) -> dict[str, Any]:
        tool_data: dict[str, Any] = {'type': tool.type}
        if tool.type == 'function':
            tool_data['function'] = {
                'name': tool.name,
                'description': tool.description,
                # Local models often ignore enum, so the values are repeated in the description
                'parameters': get_tool_parameters(tool, describe_enum=True) if tool.schema else {}
            }
        return tool_data
    def get_request_parameters(self, context: ToolContext) -> dict[str, Any]:
        conversation = self.conversation_manager
        model = conversation.config.model

        provider_messages: list[dict[str, Any]] = self.messages_to_provider_format(
            conversation.get_valid_messages()
        )

        request_data: dict[str, Any] = {
            "messages": provider_messages,
            "model": model.name,
            "stream": True,
            "options": {"num_ctx": conversation.config.max_tokens}
        }

        if model.tool_calling:
            tools = self.get_tools(context)
            if tools:
                request_data["tools"] = tools

        if conversation.config.thinking and model.thinking:
            request_data['think'] = True
        else:
            request_data['think'] = False

        return request_data


class OllamaTurn(ProviderTurn):
    def __init__(self, client: ollama.AsyncClient, request_data: dict[str, Any]) -> None:
        self.client = client
        self.request_data = request_data

    async def step(self, allow_tools: bool) -> AsyncGenerator[str, None]:
        self.result = StepResult()
        request_data = dict(self.request_data)
        if not allow_tools:
            request_data.pop('tools', None)

        text = ''
        thinking = ''
        function_calls: list[ollama.Message.ToolCall] = []
        async for event in await self.client.chat(**request_data):
            text += event.message.content or ''
            thinking += event.message.thinking or ''
            function_calls.extend(event.message.tool_calls or [])
            yield event.message.content or ''

        message: dict[str, Any] = {'role': MessageRole.ASSISTANT.value, 'content': text}
        if thinking:
            message['thinking'] = thinking
        if function_calls:
            message['tool_calls'] = [x.model_dump() for x in function_calls]
        self.request_data['messages'] = [*self.request_data['messages'], message]

        # Ollama has no ids of the calls
        self.result.tool_calls = [
            ToolCall(uuid.uuid4().hex, x.function.name, dict(x.function.arguments or {})) for x in function_calls
        ]

    def add_tool_results(self, results: list[tuple[ToolCall, ToolResult]]) -> None:
        self.request_data['messages'] = [*self.request_data['messages'], *(
            {'role': MessageRole.TOOL.value, 'content': result.content, 'tool_name': call.name}
            for call, result in results
        )]


class OllamaInstance:
    def __init__(self):
        self.client = ollama.AsyncClient(host=config.OLLAMA_HOST, timeout=LLM_RESPONSE_TIMEOUT)

    def start_turn(self, request_data: dict[str, Any]) -> ProviderTurn:
        return OllamaTurn(self.client, request_data)


ollama_instance = OllamaInstance()
