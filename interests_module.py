"""Connecting the account of the user in the Interests app"""
import functools
from typing import Any, Callable, Coroutine

from telebot.types import Message

from lib.interests import TOKEN_RE, InterestsError, check_token, get_base_url, get_token
from lib.user_settings import set_setting
from logger import logger
from telebot_nav import TeleBotNav


Handler = Callable[..., Coroutine[Any, Any, Any]]


async def show_interests(back: Handler, botnav: TeleBotNav, message: Message, note: str = '') -> None:
    botnav.clean_next_handler(message)
    is_connected = bool(get_token(botnav.get_user(message).id))
    text = (
        f'Interests ({get_base_url()}) is your tracker of games, movies, books, links and notes. When it is connected, '
        'the model can search, add and change everything there, just ask it in the chat.\n\n'
        f'Status: {"connected" if is_connected else "not connected"}'
    )
    await botnav.print_buttons(
        message.chat.id,
        {
            '🔑 Change the token' if is_connected else '🔑 Set the token': functools.partial(request_token, back),
            '🗑️ Disconnect': functools.partial(remove_token, back) if is_connected else None,
            '⬅️ Back': back,
        },
        f'{note}\n\n{text}'.strip(),
        # The message of the user can't be edited
        message_to_rewrite=message if message.from_user.is_bot else None
    )


async def request_token(back: Handler, botnav: TeleBotNav, message: Message, note: str = '') -> None:
    await botnav.print_buttons(
        message.chat.id,
        {'⬅️ Cancel': functools.partial(show_interests, back)},
        f'{note}\n\nOpen {get_base_url()}/#/settings, make a token in "API tokens" and send it here. '
        'Your message with the token will be deleted from the chat:'.strip(),
        # The message of the user can't be edited
        message_to_rewrite=message if message.from_user.is_bot else None
    )
    botnav.set_next_handler(message, functools.partial(receive_token, back), is_secret=True)


async def receive_token(back: Handler, botnav: TeleBotNav, message: Message) -> None:
    # After a mistake the token is sent again, that message must not get to the log and to the model either
    note = ''
    try:
        await botnav.bot.delete_message(message.chat.id, message.message_id)
    except Exception as exc:
        logger.warning(f'Failed to delete the message with a token: {type(exc).__name__}')
        note = '\nI could not delete your message with the token, delete it yourself'

    token = (message.text or '').strip()
    if not TOKEN_RE.fullmatch(token):
        await request_token(back, botnav, message, f'❌ This is not a token, it starts with int_{note}')
        return
    try:
        username = await check_token(token)
    except InterestsError as exc:
        await request_token(back, botnav, message, f'❌ {exc}{note}')
        return
    set_setting(botnav.get_user(message).id, 'interests_token', token)
    await show_interests(back, botnav, message, f'✅ Connected as {username}{note}')


async def remove_token(back: Handler, botnav: TeleBotNav, message: Message) -> None:
    set_setting(botnav.get_user(message).id, 'interests_token', '')
    await show_interests(back, botnav, message, 'Disconnected. You can also revoke the token in the settings of Interests')
