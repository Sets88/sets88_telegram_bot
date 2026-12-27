import time
import asyncio
import functools
from typing import Optional
from typing import Callable
from typing import Any
from typing import Coroutine

from telebot import ExceptionHandler
from telebot.async_telebot import AsyncTeleBot
from lib.state_storage import SharedStateStorage
from lib.user_helpers import get_user_display_name
from telebot.asyncio_storage import StateStorageBase
from telebot.types import BotCommand
from telebot.types import BotCommandScopeChat
from telebot.types import CallbackQuery
from telebot.types import InlineKeyboardMarkup
from telebot.types import InlineKeyboardButton
from telebot.types import Message
from telebot.types import User
from telebot.types import WebAppInfo

from logger import logger


ACTION_INTERVAL = 4  # seconds, Telegram shows the action for 5


def get_app_page(url: str) -> WebAppInfo | None:
    """Value of a button which opens a Mini App. Telegram refuses the whole menu if the address is not https"""
    return WebAppInfo(url=url) if url.startswith('https://') else None


def throttle(delay: int):
    @functools.lru_cache(1024)
    def run_task(time_arg: float, func: Callable, *args, **kwargs):
        return asyncio.create_task(func(*args, **kwargs))


    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            time_arg = time.monotonic()
            time_arg = time_arg - (time_arg % delay)

            task = run_task(time_arg, func, *args, **kwargs)

            # The task may be shared, so a cancelled caller must not stop it for the others
            return await asyncio.shield(task)

        return wrapper

    return decorator


class TeleBotNav:
    def __init__(
        self,
        token: str,
        exception_handler: Optional[ExceptionHandler] = None,
        state_storage: Optional[StateStorageBase] = None,
        access_checker: Optional[Callable[[int], bool]] = None
    ):
        # Users who don't pass the check can only reach the global default handler
        self.access_checker = access_checker
        self.buttons = {}
        self.commands = {}
        self.handlers = {}
        self.global_default_handler = None
        # Gets messages before default handlers, returns True if the message needs nothing else
        self.interceptor: Optional[Callable[..., Coroutine[Any, Any, bool]]] = None

        if not state_storage:
            state_storage = SharedStateStorage()

        self.bot = AsyncTeleBot(
            token,
            state_storage=state_storage,
            exception_handler=exception_handler
        )

        self.bot.register_callback_query_handler(self.callback_query_handler, func=lambda message: True)
        self.bot.register_message_handler(self.message_handler, content_types=['audio', 'photo', 'voice', 'video', 'document',
            'text', 'location', 'contact', 'sticker'])

    async def set_global_default_handler(self, func: Callable[..., Coroutine[Any, Any, Any]]) -> None:
        self.global_default_handler = func

    def set_default_handler(self, message: Message, func: Callable[..., Coroutine[Any, Any, Any]]) -> None:
        message.state_data['default_handler'] = func

    def set_next_handler(
        self, message: Message, func: Callable[..., Coroutine[Any, Any, Any]], is_secret: bool = False
    ) -> None:
        """The text of a secret message is not written to the log"""
        message.state_data['next_handler'] = func
        message.state_data['is_next_secret'] = is_secret

    def clean_next_handler(self, message: Message) -> None:
        if 'next_handler' in message.state_data:
            del message.state_data['next_handler']

    def clean_default_handler(self, message: Message) -> None:
        if 'default_handler' in message.state_data:
            del message.state_data['default_handler']

    def wipe_commands(self, message: Message, preserve: list[str] | None = None) -> None:
        if not preserve:
            message.state_data['commands'] = {}
            return

        message.state_data['commands'] = {
            x: y for x, y in message.state_data.get('commands', {}).items() if x in preserve
        }

    def add_command(
        self,
        message: Message,
        command: str,
        description: str,
        func: Callable[..., Coroutine[Any, Any, Any]]
    ) -> None:
        message.state_data['commands'][command] = {
            'description': description,
            'func': func,
        }

    async def send_commands(self, message: Message) -> None:
        await self.bot.set_my_commands(
            [
                BotCommand('/' + x, y['description']) for x, y in message.state_data['commands'].items()
            ],
            scope=BotCommandScopeChat(message.chat.id)
        )

    async def send_init_commands(self, commands: dict) -> None:
        await self.bot.set_my_commands([
            BotCommand(x, y) for x, y in commands.items()
        ])

    def has_access(self, user_id: int) -> bool:
        return self.access_checker is None or self.access_checker(user_id)

    async def callback_query_handler(self, call: CallbackQuery) -> None:
        # Buttons sent to a group are visible to all of its members
        if not self.has_access(call.from_user.id):
            logger.info(f"Button press by not allowed user {call.from_user.id} ignored")
            await self.bot.answer_callback_query(call.id, 'Not allowed')
            return

        func_name = 'unknown'
        if call.data in self.buttons:
            if hasattr(self.buttons[call.data], '__name__'):
                func_name = self.buttons[call.data].__name__
            else:
                func_name = str(self.buttons[call.data])

        user_id = call.from_user.id
        display_name = get_user_display_name(user_id)
        logger.info(f"{display_name} (ID: {user_id}) pressed: {call.data}({func_name})")

        # To make data appear
        await self.bot.set_state(call.from_user.id, '', call.message.chat.id)

        async with self.bot.retrieve_data(call.from_user.id, call.message.chat.id) as state_data:
            try:
                call.message.state_data = state_data
                call.message.user = call.from_user
                if call.data in self.buttons:
                    await self.buttons[call.data](self, call.message)
                elif self.global_default_handler:
                    await self.bot.set_state(call.from_user.id, '', call.message.chat.id)
                    await self.global_default_handler(self, call.message)
            except Exception as exc:
                await self.bot.send_message(call.message.chat.id, "Something went wrong, try again later")
                logger.exception(exc)

    async def message_handler(self, message: Message) -> None:
        user = self.get_user(message)
        user_id = user.id
        display_name = get_user_display_name(user_id)

        # To make data appear
        await self.bot.set_state(message.from_user.id, '', message.chat.id)

        async with self.bot.retrieve_data(message.from_user.id, message.chat.id) as state_data:
            try:
                message.state_data = state_data
                is_secret = 'next_handler' in state_data and state_data.get('is_next_secret')
                logger.info(f"{display_name} (ID: {user_id}) sent: {'(secret)' if is_secret else message.text}")

                if not self.has_access(user_id):
                    if self.global_default_handler:
                        await self.global_default_handler(self, message)
                    return

                cmd_name = message.text[1:].split()[0] if (message.content_type == 'text' and message.text and message.text.startswith('/')) else ''
                if cmd_name and 'commands' in state_data and cmd_name in state_data['commands']:
                    await state_data['commands'][cmd_name]['func'](self, message)
                elif state_data and 'next_handler' in state_data:
                    func = state_data.pop('next_handler')
                    await func(self, message)
                elif self.interceptor and await self.interceptor(self, message):
                    pass
                elif state_data and 'default_handler' in state_data:
                    await state_data['default_handler'](self, message)
                elif self.global_default_handler:
                    await self.global_default_handler(self, message)
            except Exception as exc:
                await self.bot.send_message(message.chat.id, "Something went wrong, try again later")
                logger.exception(exc)

    async def print_buttons(
        self,
        chat_id: int,
        buttons: dict[str, Callable[..., Coroutine[Any, Any, Any]] | WebAppInfo | None],
        text: str = " ",
        message_to_rewrite: Message | None = None,
        row_width: int = 1,
        parse_mode: Optional[str] = None
    ) -> Message:
        markup = InlineKeyboardMarkup()
        markup.row_width = row_width

        items: list[InlineKeyboardButton] = []
        for x, y in buttons.items():
            if isinstance(y, WebAppInfo):
                # Telegram opens the app itself, only in private chats
                items.append(InlineKeyboardButton(x, web_app=y))
            elif y:
                self.buttons[str(y.__hash__())] = y
                items.append(InlineKeyboardButton(x, callback_data=f'{y.__hash__()}'))

        markup.add(*items)
        if message_to_rewrite:
            return await self.bot.edit_message_text(
                chat_id=chat_id,
                message_id=message_to_rewrite.message_id,
                text=text,
                reply_markup=markup
            )
        else:
            return await self.bot.send_message(chat_id, text, reply_markup=markup, parse_mode=parse_mode)

    @throttle(1)
    async def send_chat_action(self, chat_id: int, action: str) -> None:
        await self.bot.send_chat_action(chat_id, action)

    async def await_coro_sending_action(
        self,
        chat_id: int,
        coro: Coroutine[Any, Any, Any],
        action: str = 'typing'
    ) -> Any:
        """The status is only a decoration: its failure or delay doesn't touch the work. A cancellation stops the work too"""
        status = asyncio.create_task(self._show_action(chat_id, action))
        try:
            return await coro
        finally:
            status.cancel()

    async def _show_action(self, chat_id: int, action: str) -> None:
        while True:
            try:
                await self.send_chat_action(chat_id, action)
            except Exception as exc:
                logger.warning(f'Failed to send chat action: {type(exc).__name__}: {exc}')
            await asyncio.sleep(ACTION_INTERVAL)

    def get_user(self, message: Message) -> User:
        if hasattr(message ,'user'):
            return message.user

        return message.from_user
