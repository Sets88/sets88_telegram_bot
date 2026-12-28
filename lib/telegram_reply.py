"""
Delivery of an LLM answer to the chat.

Text comes in small pieces. While it is being generated the user sees a draft (sendMessageDraft or
sendRichMessageDraft), complete parts are sent as ordinary messages. Everything here has a fallback:
rich message -> MarkdownV2 -> plain text, and problems with drafts never affect the answer itself.
"""
import asyncio
import random
import time
from hashlib import md5
from io import BytesIO
from typing import Any, Awaitable, Callable

import telegramify_markdown
from aiohttp import ClientConnectorError
from PIL import Image
from telebot.asyncio_helper import ApiTelegramException, RequestTimeout
from telebot.types import InputFile, InputMediaPhoto, InputRichMessage, InputRichMessageMedia

from lib.telegram_format import (
    IMAGE_RE, MAX_INLINE_IMAGES, close_fence, prepare_draft_images, prepare_rich_markdown, prepare_rich_message,
    replace_web_images, split_head, strip_images
)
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


def _may_be_delivered(exc: Exception) -> bool:
    """There was no answer from Telegram, but it could have got the message"""
    return isinstance(exc, RequestTimeout) and not isinstance(exc.__cause__, ClientConnectorError)


class PartlySentError(Exception):
    """The beginning of the text is already delivered, the reason is in __cause__"""
    def __init__(self, unsent: str) -> None:
        super().__init__('Only a part of the text was sent')
        self.unsent = unsent


def _join_unsent(source: str, text: str, rest: str, unsent: str) -> str:
    """Put the end of the text back before the rest of the source it was cut from"""
    gap = '\n'  # the cut was inside of a code block
    if source.startswith(text) and source.endswith(rest):
        gap = source[len(text):len(source) - len(rest)]
    return unsent + gap + rest


def _is_picture(data: Any) -> bool:
    try:
        return isinstance(data, bytes) and Image.open(BytesIO(data)).format in ('JPEG', 'PNG', 'WEBP')
    except Exception:
        return False


class ReplySender:
    def __init__(
        self,
        bot: Any,
        chat_id: int,
        settings: dict[str, Any],
        is_private: bool = True,
        prettify: bool = True,
        speech_callback: Callable[[str], Awaitable[None]] | None = None,
        get_image: Callable[[str], Any] | None = None,
        load_images: Callable[[list[str]], Awaitable[dict[str, bytes]]] | None = None
    ) -> None:
        self.bot = bot
        self.chat_id = chat_id
        self.settings = settings
        self.prettify = prettify
        self.speech_callback = speech_callback
        self.get_image = get_image
        self.load_images = load_images  # by their addresses
        self.rich = prettify and settings['rich_messages'] and not speech_callback
        # Drafts exist only in private chats
        self.streaming = settings['streaming'] and is_private and not speech_callback

        # Made for the text of the answer and not shown yet, the user must get them even if the model forgets about them
        self.pending_images: dict[str, bytes] = {}

        # What the user has to be told about at the end of the answer
        self._missing_images: set[str] = set()
        self._web_images: dict[str, bytes | None] = {}  # address -> picture, None if it is not available
        self._unconfirmed = 0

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
                await asyncio.gather(self.task, return_exceptions=True)
                # Time is over, but what is already made has to reach the user
                try:
                    await asyncio.shield(self.finish())
                except Exception as exc:
                    logger.warning(f'Failed to send the rest of the answer: {type(exc).__name__}')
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
        try:
            # At least once: a message which is still on its way may have the pending pictures or return its text
            await self.flush()
            while self.buffer:
                await self.flush()
        finally:
            await self._send_photos(dict(self.pending_images))
            await self._send_notices()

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
            source = self.buffer
            text, rest = self._split()
            if not rest and not everything:
                return
            self.buffer = rest
            if not text.strip():
                return
            try:
                await self._send_message(text)
            except PartlySentError as exc:
                self.buffer = _join_unsent(source, text, rest, exc.unsent)
                self.sent_anything = True
                self._new_draft()
                raise exc.__cause__
            except Exception:
                if not self.speech_callback:
                    self.buffer = source  # finish() will try again
                raise
            self.sent_anything = True
            self._new_draft()

    async def _send_message(self, text: str) -> None:
        if self.speech_callback:
            # The model may repeat the markup of pictures from the history
            text = strip_images(text)
            if text.strip():
                await self.speech_callback(text)
            return

        images: dict[str, bytes] = {}
        if self.rich:
            text = await self._load_web_images(text)
            markdown, image_ids, extra_ids = prepare_rich_message(text, self._has_image)
            images = {x: self._find_image(x) for x in image_ids}
            extra = {x: self._find_image(x) for x in extra_ids}
            if images and await self._send_illustrated(markdown, images):
                for image_id in images:
                    self.pending_images.pop(image_id, None)
                await self._send_photos(extra)
                return
            images.update(extra)

        text = strip_images(text)
        if text.strip():
            try:
                await self._send_text(text)
            except PartlySentError:
                # The rest of the text has no markup of pictures anymore, finish() will send them
                self.pending_images.update(images)
                raise
        await self._send_photos(images)

    async def _load_web_images(self, text: str) -> str:
        """The model wrote addresses of pictures instead of loading them, without it the user would get only links"""
        if not self.load_images:
            return text
        # Next to real pictures a link is probably their source
        with_links = not self.pending_images and not IMAGE_RE.search(text)
        urls: list[str] = []
        replace_web_images(text, urls.append, with_links)
        new = [x for x in dict.fromkeys(urls) if x not in self._web_images][:MAX_INLINE_IMAGES]
        if new:
            try:
                loaded = await self.load_images(new)
            except Exception as exc:
                logger.warning(f'Failed to load pictures of the answer: {type(exc).__name__}')
                loaded = {}
            self._web_images.update({x: loaded.get(x) for x in new})

        def get_id(url: str) -> str | None:
            image = self._web_images.get(url)
            if not image:
                return None
            image_id = md5(url.encode()).hexdigest()
            self.pending_images[image_id] = image
            return image_id
        return replace_web_images(text, get_id, with_links)

    def _has_image(self, image_id: str) -> bool:
        if self._find_image(image_id) is not None:
            return True
        if self.get_image and self.get_image(image_id) is None:
            self._missing_images.add(image_id)
        return False

    def _find_image(self, image_id: str) -> bytes | None:
        data = self.pending_images.get(image_id) or (self.get_image(image_id) if self.get_image else None)
        return data if _is_picture(data) else None

    async def _send_illustrated(self, markdown: str, images: dict[str, bytes]) -> bool:
        def send() -> Awaitable[Any]:
            # Files are read during the request, a retry needs new ones
            media = [
                InputRichMessageMedia(key, InputMediaPhoto(InputFile(BytesIO(data), file_name='image.jpg')))
                for key, data in images.items()
            ]
            return self.bot.send_rich_message(self.chat_id, InputRichMessage(markdown=markdown, media=media))
        try:
            await _call_with_retry(send)
            return True
        except Exception as exc:
            logger.warning(f'Rich message with pictures was not sent: {getattr(exc, "description", type(exc).__name__)}')
            if _may_be_delivered(exc):
                self._unconfirmed += 1
                return True
            return False

    async def _send_photos(self, images: dict[str, bytes]) -> None:
        failed = 0
        for image_id, image in images.items():
            failed += not await self._send_photo(image)
            self.pending_images.pop(image_id, None)
        if failed:
            await self._send_notice(
                f'⚠️ Telegram had a problem with pictures of this answer ({failed}), they may be missing. '
                'If you do not see them, ask me to show them again'
            )

    async def _send_notices(self) -> None:
        missing, self._missing_images = len(self._missing_images), set()
        unconfirmed, self._unconfirmed = self._unconfirmed, 0
        if missing:
            await self._send_notice(
                f'⚠️ Some pictures of this answer ({missing}) are not available anymore. '
                'Send them again if you need them'
            )
        if unconfirmed:
            await self._send_notice(
                f'⚠️ Telegram did not confirm the delivery of some messages of this answer ({unconfirmed}). '
                'If a part of it is missing, ask me to repeat it'
            )

    async def _send_notice(self, text: str) -> None:
        try:
            await _call_with_retry(self.bot.send_message, self.chat_id, text)
        except Exception as exc:
            logger.warning(f'Failed to tell about a problem with the answer: {type(exc).__name__}')

    async def _send_photo(self, image: bytes) -> bool:
        for method in (self.bot.send_photo, self.bot.send_document):
            try:
                await _call_with_retry(lambda: method(self.chat_id, InputFile(BytesIO(image), file_name='image.jpg')))
                return True
            except Exception as exc:
                logger.warning(f'Failed to send a picture: {getattr(exc, "description", type(exc).__name__)}')
                # Too big pictures are accepted only as documents. With other errors, like a timeout, the picture
                # may be already delivered
                if getattr(exc, 'error_code', None) not in (400, 413):
                    break
        return False

    async def _send_text(self, text: str) -> None:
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
            except RequestTimeout as exc:
                if not _may_be_delivered(exc):
                    raise
                self._unconfirmed += 1
                return

        sent = False
        while text:
            part, rest = split_head(text, MARKDOWN_LIMIT if self.prettify else PLAIN_LIMIT)
            if part.strip():
                try:
                    if not self.prettify or not await self._send_markdown(part):
                        await _call_with_retry(self.bot.send_message, self.chat_id, part)
                except Exception as exc:
                    if _may_be_delivered(exc):
                        self._unconfirmed += 1
                    elif sent:
                        raise PartlySentError(text) from exc
                    else:
                        raise
                sent = True
            text = rest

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
            text = prepare_draft_images(self.buffer)
            text = close_fence(text) if text.strip() else ''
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
