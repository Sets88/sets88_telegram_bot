"""
Tool calling loop shared by all LLM providers.

A provider only knows how to make one request (ProviderTurn.step), everything else lives here: how many
rounds are allowed, what happens with failed and repeated calls and what is stored in the conversation.
"""
from __future__ import annotations

import abc
import asyncio
import json
import time
from collections import Counter
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, AsyncGenerator

from lib.structs import MessageRole, MessageType, ToolError, ToolTargetError
from lib.tool_catalog import ToolDetailsAgentTool, check_arguments, parse_arguments, unwrap_call
from lib.tool_context import ToolContext
from lib.utils import has_secrets, mask_secrets
from logger import logger

if TYPE_CHECKING:
    from lib.llm import ConversationManager


MAX_TOOL_ROUNDS = 10
MAX_PARALLEL_CALLS = 10
MAX_TOOL_FAILURES = 3  # in a row, for one tool
MAX_REFUSED_CALLS = 2  # after that the model has to answer without tools

LIMIT_REACHED_TEXT = 'I could not finish this task: the tools did not give a usable result. Try to rephrase the request.'
EMPTY_ANSWER_TEXT = 'The model returned an empty answer, try again.'


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    error: str | None = None  # arguments could not be parsed


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    is_tool_broken: bool = True  # only for errors, otherwise they do not count against the tool


@dataclass
class StepResult:
    tool_calls: list[ToolCall] = field(default_factory=list)
    notice: str | None = None  # the answer was cut, the text explains why
    paused: bool = False  # the provider asks to repeat the request to continue
    found_urls: list[str] = field(default_factory=list)  # by the web search of the provider


class ProviderTurn(abc.ABC):
    """
    One answer to the user, may take several requests.

    Keeps messages in the native format of the provider. Reasoning and server side tool calls (web search) have no
    neutral representation, and a model which doesn't see them starts the same work again after every tool call.
    """
    result: StepResult

    @abc.abstractmethod
    def step(self, allow_tools: bool) -> AsyncGenerator[str, None]:
        """Make a request, yield text (empty string for other events) and fill self.result"""

    @abc.abstractmethod
    def add_tool_results(self, results: list[tuple[ToolCall, ToolResult]]) -> None:
        pass


class ToolGuard:
    """Executes tools and doesn't let the model repeat calls which make no sense"""
    def __init__(self) -> None:
        self.finished: dict[tuple[str, str], ToolResult] = {}
        self.attempts: Counter[tuple[str, str]] = Counter()
        self.failures: Counter[str] = Counter()
        self.refused = 0

    @property
    def exhausted(self) -> bool:
        return self.refused >= MAX_REFUSED_CALLS

    def _refuse(self, call: ToolCall, text: str, is_error: bool, is_secret: bool = False) -> ToolResult:
        self.refused += 1
        logger.warning(f'Tool call {call.name} refused: {mask_secrets(text, is_secret)[:200]}')
        return ToolResult(text, is_error)

    async def run(self, conversation: 'ConversationManager', call: ToolCall, context: ToolContext) -> ToolResult:
        original, call = call, unwrap(call)
        tool = conversation.get_tool(call.name)
        # Broken arguments are all empty, only the errors differ
        key = (call.name, json.dumps([call.arguments, call.error], sort_keys=True, default=str))
        previous = self.finished.get(key)
        is_secret = _is_secret(tool, call)

        if not context.budget.take_call():
            return self._refuse(
                call, 'Too many calls of tools for one answer. Do not call them again, answer with what you already have.', True
            )
        if self.failures[call.name] >= MAX_TOOL_FAILURES:
            return self._refuse(
                call, f'{call.name} failed {MAX_TOOL_FAILURES} times in a row and is not available anymore. '
                'Do not call it again, tell the user what went wrong.', True
            )
        if previous and not previous.is_error and not tool.repeatable:
            return self._refuse(
                call, 'This exact call was already executed, do not repeat it, answer the user. '
                f'Its result was: {previous.content}', False, is_secret
            )
        if previous and previous.is_error and self.attempts[key] >= 2:
            return self._refuse(
                call, 'This exact call has already failed twice, do not repeat it. '
                f'The error was: {previous.content}', True, is_secret
            )

        result = await self._execute(conversation, tool, call, context, is_checked=call is original)
        self.attempts[key] += 1
        self.finished[key] = result
        if not result.is_error:
            self.failures[call.name] = 0
        elif result.is_tool_broken:
            self.failures[call.name] += 1
        return result

    async def _execute(
        self, conversation, tool, call: ToolCall, context: ToolContext, is_checked: bool
    ) -> ToolResult:
        if tool is None:
            names = ', '.join(conversation.get_tool_names())
            return ToolResult(f'Unknown tool {call.name}. Available tools: {names}', True)
        if call.error:
            return ToolResult(call.error, True)
        if not tool.is_enabled(conversation, context):
            # The model has seen it in the previous messages
            return ToolResult(f'{call.name} is switched off by the user or not available, do not call it again', True)
        is_secret = _is_secret(tool, call)
        problem = None if is_checked else check_arguments(tool, call.arguments, conversation, context)
        if problem:
            logger.warning(f'Tool {call.name}: {mask_secrets(problem, is_secret)[:200]}')
            return ToolResult(problem, True)

        arguments = 'hidden' if tool.private else mask_secrets(str(call.arguments))[:500]
        logger.info(f'Executing tool {call.name} with arguments {arguments}')
        started = time.monotonic()
        try:
            result = await asyncio.wait_for(
                tool.execute(conversation, call.arguments, context), timeout=tool.timeout
            )
            content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
            text = mask_secrets(content, is_secret)[:300]
            logger.info(f'Tool {call.name} finished in {time.monotonic() - started:.1f}s: {text!r}')
            return ToolResult(content)
        except ToolError as exc:
            logger.warning(f'Tool {call.name} failed: {mask_secrets(str(exc), is_secret)}')
            return ToolResult(f'ERROR: {exc}', True, is_tool_broken=not isinstance(exc, ToolTargetError))
        except TimeoutError:
            logger.warning(f'Tool {call.name} timed out')
            return ToolResult(f'ERROR: {call.name} did not finish in {tool.timeout} seconds', True)
        except Exception as exc:
            logger.exception(exc)
            return ToolResult(f'ERROR: {call.name} failed because of an internal error ({type(exc).__name__})', True)


def _is_secret(tool, call: ToolCall) -> bool:
    """Then its result is secret too, even without words about passwords"""
    return bool(tool and tool.private) or has_secrets(str(call.arguments))


def unwrap(call: ToolCall) -> ToolCall:
    """The conversation keeps the call as the model has made it, everything else works with the real tool"""
    name, arguments, error = unwrap_call(call.name, call.arguments)
    return call if name == call.name else replace(call, name=name, arguments=arguments, error=call.error or error)


def split_calls(conversation: 'ConversationManager', calls: list[ToolCall]) -> list[list[ToolCall]]:
    """Calls of one group are executed at once. The order is kept: a change may be between two reads"""
    groups: list[list[ToolCall]] = []
    can_join = False
    for call in calls:
        tool = conversation.get_tool(unwrap(call).name)
        is_parallel = bool(tool and tool.parallel)
        if is_parallel and can_join and len(groups[-1]) < MAX_PARALLEL_CALLS:
            groups[-1].append(call)
        else:
            groups.append([call])
        can_join = is_parallel
    return groups


async def _notify(callback, *args) -> None:
    """Failed "typing" status is not a reason to lose the answer"""
    if not callback:
        return
    try:
        await callback(*args)
    except Exception as exc:
        logger.warning(f'Progress callback failed: {type(exc).__name__}: {exc}')


async def run_agent_loop(
    conversation: 'ConversationManager',
    turn: ProviderTurn,
    context: ToolContext
) -> AsyncGenerator[str | None, None]:
    """Yield text of the answer, None means that everything yielded before has to be shown to the user"""
    guard = ToolGuard()
    answered = False
    used_tools = False

    for round_number in range(MAX_TOOL_ROUNDS + 1):
        allow_tools = round_number < MAX_TOOL_ROUNDS and not guard.exhausted
        text = ''
        try:
            async with aclosing(turn.step(allow_tools)) as stream:
                async for chunk in stream:
                    await _notify(context.processing_callback)
                    if chunk:
                        text += chunk
                        yield chunk
        finally:
            # Also when the user has stopped the generation: they have seen this text
            if text:
                conversation.add_message(role=MessageRole.ASSISTANT, content=text)

        answered = answered or bool(text)
        result = turn.result
        conversation.found_urls.update(result.found_urls)

        if result.notice:
            logger.info(result.notice)
            yield f'\n\n{result.notice}'
            return

        if result.paused:
            continue

        if not result.tool_calls:
            if not answered and not used_tools:
                yield EMPTY_ANSWER_TEXT
            return

        if not allow_tools:
            break

        if text:
            yield None

        used_tools = True
        results: list[tuple[ToolCall, ToolResult]] = []
        for group in split_calls(conversation, result.tool_calls):
            names = [unwrap(x).name for x in group]
            # Reading of the details is not the work itself
            name = next((x for x in names if x != ToolDetailsAgentTool.name), names[0])
            await _notify(context.status_callback, name)
            group_results = await asyncio.gather(*(guard.run(conversation, x, context) for x in group))
            results.extend(zip(group, group_results))

        # Stored together, a call without a result makes the whole conversation invalid
        for call, _ in results:
            conversation.add_message(
                role=MessageRole.ASSISTANT,
                content='',
                content_type=MessageType.TOOL_USE,
                tool_call_id=call.id,
                tool_name=call.name,
                tool_call_params=call.arguments
            )
        for call, tool_result in results:
            conversation.add_message(
                role=MessageRole.USER,
                content=tool_result.content,
                content_type=MessageType.TOOL_RESULT,
                tool_call_id=call.id,
                tool_name=call.name
            )
        turn.add_tool_results(results)

    logger.warning('Tool calling limit is reached')
    conversation.add_message(role=MessageRole.ASSISTANT, content=LIMIT_REACHED_TEXT)
    yield LIMIT_REACHED_TEXT
