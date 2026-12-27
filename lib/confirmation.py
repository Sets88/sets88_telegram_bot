"""Questions with buttons before a tool does something expensive or irreversible: the model could be deceived by a page"""
import asyncio
import functools
from typing import Any

from lib.structs import ToolError
from lib.tool_context import ToolContext
from logger import logger


CONFIRMATION_TIMEOUT = 300


_closing: set[asyncio.Task] = set()


async def _set_answer(answer: asyncio.Future, user_id: int, is_allowed: bool, botnav: Any, message: Any) -> None:
    # Everybody sees the buttons in a group
    if botnav.get_user(message).id == user_id and not answer.done():
        answer.set_result(is_allowed)


async def confirm(context: ToolContext, question: str) -> None:
    """ToolError if the user has not agreed"""
    if not context.botnav or not context.user_id:
        raise ToolError('this action needs a confirmation of the user, it is not possible here')

    botnav = context.botnav
    answer: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
    set_answer = functools.partial(_set_answer, answer, context.user_id)
    question = question[:1000]
    message = await botnav.print_buttons(
        context.chat_id,
        {'✅ Yes': functools.partial(set_answer, True), '❌ No': functools.partial(set_answer, False)},
        text=question, row_width=2
    )
    result = 'cancelled'
    context.budget.questions += 1
    try:
        async with asyncio.timeout(CONFIRMATION_TIMEOUT):
            is_allowed = await answer
        result = '✅' if is_allowed else '❌'
    except TimeoutError:
        result = 'no answer'
        raise ToolError('the user has not pressed the button in time, nothing is done. Tell them about it, do not try again') from None
    finally:
        context.budget.questions -= 1
        # Without buttons
        task = asyncio.create_task(_close(botnav, context.chat_id, message, f'{question}\n\n{result}'))
        _closing.add(task)
        task.add_done_callback(_closing.discard)
    if not is_allowed:
        raise ToolError('the user has refused, nothing is done. Do not try again')


async def _close(botnav: Any, chat_id: int, message: Any, text: str) -> None:
    try:
        await botnav.bot.edit_message_text(text, chat_id, message.message_id)
    except Exception as exc:
        logger.warning(f'Failed to remove the buttons of a question: {type(exc).__name__}: {exc}')
