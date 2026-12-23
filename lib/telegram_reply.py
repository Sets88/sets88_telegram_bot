"""
Delivery of an LLM answer to the chat.

Text comes in small pieces. While it is being generated the user sees a draft (sendMessageDraft or
sendRichMessageDraft), complete parts are sent as ordinary messages. Everything here has a fallback:
rich message -> MarkdownV2 -> plain text, and problems with drafts never affect the answer itself.
"""
import asyncio
import random
import time
from typing import Any, Awaitable, Callable

import telegramify_markdown
from telebot.asyncio_helper import ApiTelegramException
from telebot.types import InputRichMessage

from lib.telegram_format import close_fence, prepare_rich_markdown, split_head, split_text
from logger import logger


RICH_LIMIT = 12000  # Telegram allows 32768 characters and 500 blocks
RICH_MAX_LINES = 400
MARKDOWN_LIMIT = 2000  # escaping makes the text longer, Telegram allows 4096
PLAIN_LIMIT = 4000

DRAFT_REFRESH = 20  # a draft disappears after 30 seconds
MAX_DRAFT_FAILURES = 3
MAX_RETRY_AFTER = 60

# Replies which are being generated now, for the "stop" button
_active: dict[tuple[int, int], 'ReplySender'] = {}


def stop_generation(chat_id: int, draft_id: int) -> bool:
    sender = _active.get((chat_id, draft_id))
    if not sender:
        return False
    sender.stop()
    return True


def _get_retry_after(exc: ApiTelegramException) -> int:
    return int((exc.result_json.get('parameters') or {}).get('retry_after', 1))


async def _call_with_retry(func: Callable[..., Awaitable[Any]], *args, **kwargs) -> Any:
    for _ in range(3):
        try:
            return await func(*args, **kwargs)
        except ApiTelegramException as exc:
            retry_after = _get_retry_after(exc)
            if exc.error_code != 429 or retry_after > MAX_RETRY_AFTER:
                raise
            logger.warning(f'Telegram asks to wait for {retry_after} seconds')
            await asyncio.sleep(retry_after)
    return await func(*args, **kwargs)


class ReplySender:
    def __init__(
        self,
        bot: Any,
        chat_id: int,
        settings: dict[str, Any],
        is_private: bool = True,
        prettify: bool = True,
        speech_callback: Callable[[str], Awaitable[None]] | None = None
    ) -> None:
        self.bot = bot
        self.chat_id = chat_id
        self.settings = settings
        self.prettify = prettify
        self.speech_callback = speech_callback
        self.rich = prettify and settings['rich_messages'] and not speech_callback
        # Drafts exist only in private chats
        self.streaming = settings['streaming'] and is_private and not speech_callback

        self.buffer = ''
        self.status = ''
        self.sent_anything = False
        self.stopped = False
        self.task: asyncio.Task | None = None

        self._lock = asyncio.Lock()  # a draft must not appear after the message it belongs to
        self._closed = False
        self._draft_task: asyncio.Task | None = None
        self._draft_id = 0
        self._last_draft: tuple[str, str] | None = None
        self._last_draft_time = 0.0
        self._draft_failures = 0
        self._draft_plain = False
        self._draft_paused_until = 0.0

    async def __aenter__(self) -> 'ReplySender':
        self._new_draft()
        if self.streaming:
            self._draft_task = asyncio.create_task(self._draft_loop())
        return self

    async def __aexit__(self, *args) -> None:
        self._closed = True
        _active.pop((self.chat_id, self._draft_id), None)
        if self._draft_task:
            self._draft_task.cancel()
            await asyncio.gather(self._draft_task, return_exceptions=True)

    # Interface for the generator of the answer

    async def run(self, coro) -> None:
        """Run generation in a way it can be stopped by the user"""
        self.task = asyncio.create_task(coro)
        if self.stopped:
            self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            if not self.stopped:
                self.task.cancel()
                raise

    def stop(self) -> None:
        self.stopped = True
        if self.task:
            self.task.cancel()

    async def feed(self, text: str) -> None:
        self.status = ''
        self.buffer += text
        while self._split()[1]:
            await asyncio.shield(self._send_part())

    async def set_status(self, tool_name: str) -> None:
        if self.settings['tool_status']:
            self.status = tool_name

    async def flush(self) -> None:
        """Send everything collected so far"""
        # "Stop" cancels the generation, but not a message which is already on its way
        await asyncio.shield(self._send_part(everything=True))

    async def finish(self) -> None:
        self._closed = True
        while self.buffer:
            await self.flush()

    @property
    def shows_progress(self) -> bool:
        return self.streaming and self._draft_failures < MAX_DRAFT_FAILURES

    @property
    def limit(self) -> int:
        if self.rich:
            return RICH_LIMIT
        return MARKDOWN_LIMIT if self.prettify or self.speech_callback else PLAIN_LIMIT

    # Messages

    def _split(self) -> tuple[str, str]:
        return split_head(self.buffer, self.limit, RICH_MAX_LINES if self.rich else None)

    async def _send_part(self, everything: bool = False) -> None:
        async with self._lock:
            text, rest = self._split()
            if not rest and not everything:
                return
            self.buffer = rest
            if not text.strip():
                return
            await self._send_message(text)
            self.sent_anything = True
            self._new_draft()

    async def _send_message(self, text: str) -> None:
        if self.speech_callback:
            await self.speech_callback(text)
            return

        if self.rich:
            try:
                await _call_with_retry(
                    self.bot.send_rich_message, self.chat_id, InputRichMessage(markdown=prepare_rich_markdown(text))
                )
                return
            except ApiTelegramException as exc:
                if exc.error_code != 400:
                    raise
                logger.warning(f'Rich message was not accepted: {exc.description}')

        for part in split_text(text, MARKDOWN_LIMIT if self.prettify else PLAIN_LIMIT):
            if not part.strip():
                continue
            if self.prettify and await self._send_markdown(part):
                continue
            await _call_with_retry(self.bot.send_message, self.chat_id, part)

    async def _send_markdown(self, text: str) -> bool:
        try:
            markdown = telegramify_markdown.standardize(text)
        except Exception as exc:
            logger.exception(exc)
            return False
        try:
            await _call_with_retry(self.bot.send_message, self.chat_id, markdown, parse_mode='MarkdownV2')
            return True
        except ApiTelegramException as exc:
            if exc.error_code != 400:
                raise
            logger.warning(f'Formatted message was not accepted: {exc.description}')
            return False

    # Drafts

    def _new_draft(self) -> None:
        _active.pop((self.chat_id, self._draft_id), None)
        self._draft_id = random.randint(1, 2 ** 31 - 1)
        self._last_draft = None
        if self.streaming:
            _active[(self.chat_id, self._draft_id)] = self

    async def _draft_loop(self) -> None:
        while not self._closed and self._draft_failures < MAX_DRAFT_FAILURES:
            try:
                await self._update_draft()
                self._draft_failures = 0
            except ApiTelegramException as exc:
                if exc.error_code == 429:
                    self._draft_paused_until = time.monotonic() + _get_retry_after(exc)
                else:
                    self._draft_failures += 1
                    # Half of a table or a formula may be invalid, plain text is always fine
                    self._draft_plain = self._draft_plain or exc.error_code == 400
                    logger.warning(f'Draft was not accepted: {exc.description}')
            except Exception as exc:
                self._draft_failures += 1
                logger.warning(f'Failed to send a draft: {type(exc).__name__}: {exc}')
            await asyncio.sleep(self.settings['draft_interval'])

    async def _update_draft(self) -> None:
        async with self._lock:
            now = time.monotonic()
            state = (self.buffer, self.status)
            is_fresh = state == self._last_draft and now - self._last_draft_time < DRAFT_REFRESH
            if self._closed or self.stopped or is_fresh or now < self._draft_paused_until:
                return

            options = {'can_stop': True, 'keep_on_stop': True} if self.settings['stop_button'] else {}
            text = close_fence(self.buffer) if self.buffer.strip() else ''
            status = f'🔧 {self.status}…' if self.status else ''

            if self.rich and not self._draft_plain:
                if text:
                    markdown = prepare_rich_markdown(text) + (f'\n\n`{status}`' if status else '')
                    message = InputRichMessage(markdown=markdown)
                else:
                    message = InputRichMessage(html=f'<tg-thinking>{status or "Thinking…"}</tg-thinking>')
                await self.bot.send_rich_message_draft(self.chat_id, self._draft_id, message, **options)
            else:
                # An empty draft is shown as "Thinking…"
                plain = '\n\n'.join(x for x in (text[-PLAIN_LIMIT:], status) if x)
                await self.bot.send_message_draft(self.chat_id, self._draft_id, plain, **options)

            self._last_draft = state
            self._last_draft_time = now
