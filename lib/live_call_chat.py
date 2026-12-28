"""Telegram chat as a part of a live call: everything said in the call appears there as ordinary messages"""
import asyncio
from typing import Any

from lib.telegram_reply import ReplySender
from logger import logger


# Not every model tells that a phrase is over
PHRASE_PAUSE = 4
CLOSE_TIMEOUT = 15


class CallChat:
    """Telegram may be slow, so messages are sent by a separate task and never delay the sound"""
    def __init__(self, bot: Any, chat_id: int, settings: dict[str, Any]) -> None:
        self.bot = bot
        self.chat_id = chat_id
        self.settings = {**settings, 'stop_button': False}
        self.queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self.sender: ReplySender | None = None  # the answer which is being said
        self.heard = ''
        self.status = ''  # the tool which is at work
        self.task = asyncio.create_task(self._work())

    def add_speech(self, speaker: str, text: str) -> None:
        self.queue.put_nowait((speaker, text))

    def end_phrase(self) -> None:
        self.queue.put_nowait(('end', ''))

    def send_text(self, text: str) -> None:
        """A separate message with formatting"""
        self.queue.put_nowait(('message', text))

    def set_status(self, tool_name: str) -> None:
        """Shown as a draft, like in the usual answers, until an empty name comes"""
        # Without a status the draft would be only an endless "Thinking…"
        if self.settings['tool_status'] and self.settings['streaming'] and tool_name != self.status:
            self.status = tool_name
            self.queue.put_nowait(('status', ''))

    async def close(self) -> None:
        self.queue.put_nowait(('close', ''))
        try:
            await asyncio.wait_for(self.task, CLOSE_TIMEOUT)
        except TimeoutError:
            logger.warning('Messages of a live call were not sent in time')

    async def _work(self) -> None:
        while True:
            has_text = self.heard or self.sender and self.sender.buffer
            is_idle = not has_text and (self.status or not self.sender)
            try:
                kind, text = await asyncio.wait_for(self.queue.get(), None if is_idle else PHRASE_PAUSE)
            except TimeoutError:
                kind, text = 'end', ''
            try:
                await self._handle(kind, text)
                if self.status and not self.heard and kind != 'close':
                    await self._show_status()
            except Exception as exc:
                logger.warning(f'Failed to send a message of a live call: {type(exc).__name__}: {exc}')
            if kind == 'close':
                return

    async def _handle(self, kind: str, text: str) -> None:
        if kind == 'status':
            if self.sender and (self.status or self.sender.buffer):
                await self.sender.set_status(self.status)
            elif self.sender:
                await self._finish_answer()  # an empty draft would turn into "Thinking…"
            return
        if kind == 'user':
            await self._finish_answer()
            self.heard += text
            return
        await self._send_heard()
        if kind == 'assistant':
            if not self.sender:
                if not text.strip():
                    return
                await self._open_answer()
            await self.sender.feed(text)
            return
        if kind == 'end' and self.status and self.sender and not self.sender.buffer:
            return  # there is only the status in the draft
        await self._finish_answer()
        if kind == 'message':
            async with ReplySender(self.bot, self.chat_id, self.settings) as sender:
                await sender.feed(text)
                await sender.finish()

    async def _open_answer(self) -> None:
        self.sender = ReplySender(self.bot, self.chat_id, self.settings)
        await self.sender.__aenter__()

    async def _show_status(self) -> None:
        # The words said meanwhile take the status away, and their end closes the draft
        if not self.sender:
            await self._open_answer()
        await self.sender.set_status(self.status)

    async def _send_heard(self) -> None:
        text, self.heard = self.heard.strip(), ''
        if text:
            await self.bot.send_message(self.chat_id, f'🎤 {text}'[:4096])

    async def _finish_answer(self) -> None:
        sender, self.sender = self.sender, None
        if sender:
            try:
                await sender.finish()
            finally:
                await sender.__aexit__(None, None, None)
