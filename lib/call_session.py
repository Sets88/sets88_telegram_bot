"""What is common for all voice calls: the page, the chat, limits, the transcript and slow work of tools

The page sends mono PCM16 24 kHz as binary messages and commands as JSON, and gets the same sound and events:
- started - with the limits and the way to play;
- answer - a new answer begins;
- interrupted - everything sent before is not needed. It always comes after the command `interrupt`: then the page plays the \
sound again, and the rest of the old answer is not sent by the call;
- hold, resume - a pause while it is found out whether the user interrupts;
- working - a tool is busy;
- ended - with the reason.
"""
import asyncio
import base64
import json
from typing import Any, Coroutine

import aiohttp
from aiohttp import web

import config
from lib.agents import AgentTool
from lib.conversation_store import get_conversation, save_conversation
from lib.live_call_chat import CallChat
from lib.llm import AIProvider, ConversationManager, MessageRole, MessageType
from lib.structs import ToolError, ToolParameter
from lib.tool_context import ToolContext
from lib.user_settings import get_enabled_features, get_settings
from logger import logger


# The page sends audio or pings all the time, even when the microphone is muted. Without them it is suspended or lost,
# but the call is still paid
# Timers of a minimized page may fire once a minute
SILENCE_TIMEOUT = 75
MAX_PAGE_MESSAGE = 64 * 1024

MAX_TASKS = 3
SLOW_TASK = 20  # seconds, then the model stops waiting and gets the result later
MAX_HISTORY = 20_000  # characters
HISTORY_LIFETIME = 3600

TOO_MANY_TASKS = 'Too many tasks at once, ask the user to wait for the previous ones.'
WAITS_FOR_BUTTON = (
    'The user has to confirm it with a button in the chat first. Ask them to look there and press it, '
    'the result will come later.'
)

CONNECT_ERRORS = {
    402: 'Not enough money on the OpenRouter balance',
    403: 'OpenRouter does not allow this model for the account of the bot, choose another one',
    429: 'Too many calls, try again in a minute',
}

active_calls: dict[int, 'CallSession'] = {}
# Tasks outlive the calls, a video may be ready when the user has already hung up
running_tasks: set[asyncio.Task] = set()

PHOTO_PREFIX = 'data:image/jpeg;base64,'


class TooManyTasks(Exception):
    pass


class SendToChatTool(AgentTool):
    type = 'function'
    providers = list(AIProvider)
    name = 'send_to_chat'
    description = 'Sends a text message to the Telegram chat with the user, Markdown is supported'
    schema = {'text': ToolParameter(name='text', description='Text of the message', ptype=str, required=True)}

    def __init__(self, chat: CallChat) -> None:
        self.chat = chat

    async def execute(self, conversation: ConversationManager, params: dict[str, Any], context: ToolContext) -> str:
        text = str(params.get('text') or '').strip()
        if not text:
            raise ToolError('text is required')
        self.chat.send_text(text)
        return 'sent'


class CallEnd(Exception):
    """The text is shown to the user, an empty one means that the user has ended the call"""


class CallSession:
    """Protocols of the models are in the subclasses"""
    model: str
    title: str
    accepts_photos = False
    sends_ahead = False  # sound comes faster than it is played
    pause_chunks: int | None = None  # how long the page listens after the last sound, None is the default
    voices: dict[str, str]  # name -> description, the first one is the default

    def __init__(
        self, botnav: Any, user_id: int, page: web.WebSocketResponse, language: str | None = None, voice: str = ''
    ) -> None:
        self.botnav = botnav
        self.user_id = user_id
        self.page = page
        self.conversation: ConversationManager = get_conversation(user_id)
        self.chat = CallChat(botnav.bot, user_id, get_settings(user_id))
        self.context = ToolContext(
            user_id=user_id, botnav=botnav, features=get_enabled_features(user_id, is_private=True)
        )
        self.language = language
        self.is_language_chosen = False  # by the user for this call, otherwise it is only a guess
        # An unknown voice breaks the session
        self.voice = voice if voice in self.voices else next(iter(self.voices))
        self.transcript: list[list[str]] = []  # [speaker, text]
        self.is_phrase_over = True
        self.quiet = asyncio.Event()  # the model says nothing
        self.quiet.set()
        self.jobs: set[asyncio.Task] = set()  # tools at work
        self.deliveries: set[asyncio.Task] = set()  # they bring the results to the user
        self.started = False
        self.ended = False
        self.saved = asyncio.Event()  # the call is over, and the chat knows what was said in it
        self.replaced = asyncio.Event()

    @classmethod
    def get_voices(cls, user_id: int | None) -> dict[str, str]:
        return cls.voices

    async def run(self) -> None:
        previous = active_calls.get(self.user_id)
        if previous:
            previous.replaced.set()
        active_calls[self.user_id] = self

        reason = ''
        try:
            reason = await self._connect()
        except aiohttp.WSServerHandshakeError as exc:
            logger.error(f'Live call with {self.model} is refused: {exc.status}')
            reason = CONNECT_ERRORS.get(exc.status, 'The voice model is not available, try again later')
        except (aiohttp.ClientError, TimeoutError) as exc:
            logger.error(f'Live call has failed: {type(exc).__name__}')
            reason = 'Could not connect to the voice model, try again later'
        finally:
            if active_calls.get(self.user_id) is self:
                del active_calls[self.user_id]
            self.ended = True
            logger.info(
                f'Live call of {self.user_id} with {self.model} has ended: {reason or "the user has hung up"}{self._get_log_details()}'
            )
            try:
                await self._notify('ended', reason=reason)
                if self.started:
                    self.chat.send_text(f'📞 {reason or "The call is over"}')
                    await self._save_transcript()
            finally:
                self.saved.set()
            if not self.deliveries:
                await self.chat.close()

    def _get_log_details(self) -> str:
        return ''

    async def _connect(self) -> str:
        """The whole call, returns why it has ended"""
        raise NotImplementedError

    async def _save_transcript(self) -> None:
        """The chat goes on from the place where the call has ended"""
        phrases: list[tuple[str, str]] = []
        for speaker, text in self.transcript:
            if phrases and phrases[-1][0] == speaker:
                phrases[-1] = (speaker, f'{phrases[-1][1]}\n{text.strip()}')
            elif text.strip():
                phrases.append((speaker, text.strip()))
        if not phrases:
            return
        if phrases[-1][0] == 'user':
            phrases.append(('assistant', '(the call has ended)'))
        async with self.conversation.lock:
            with self.conversation.add_finished_dialog([(MessageRole(speaker), text) for speaker, text in phrases]):
                try:
                    save_conversation(self.user_id, self.conversation)
                except Exception as exc:
                    logger.exception(exc)

    async def _talk(self) -> str:
        """Returns why the call has ended"""
        await self._start()
        jobs = [asyncio.create_task(x) for x in (
            self._listen_to_page(), *self._get_jobs(), self._wait_for_limit(), self._wait_for_replacement()
        )]
        try:
            done, _ = await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
            exc = done.pop().exception()
            if isinstance(exc, CallEnd):
                return str(exc)
            logger.error(f'Live call is broken: {exc!r}')
            return 'The connection is lost'
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)

    def _get_jobs(self) -> list[Coroutine[Any, Any, None]]:
        """Something else what works during the whole call and can end it"""
        return []

    async def _start(self) -> None:
        raise NotImplementedError

    async def _hang_up(self) -> None:
        raise NotImplementedError

    async def _on_sound(self, sound: bytes) -> None:
        raise NotImplementedError

    async def _interrupt(self) -> None:
        """The user doesn't want to hear the rest of the answer, nothing of it may be sent to the page after that"""
        raise NotImplementedError

    async def _send_photo(self, photo: str, image_id: str) -> None:
        """The model doesn't answer to it until the user says something"""
        raise NotImplementedError

    async def _send_text(self, text: str) -> None:
        """The model answers to it at once"""
        raise NotImplementedError

    def _get_history(self) -> str:
        if self.conversation.config.one_off or self.conversation.is_old_conversation(HISTORY_LIFETIME):
            return ''
        lines: list[str] = []
        for message in self.conversation.messages:
            if message.content_type == MessageType.TEXT:
                text = message.content
            elif message.content_type == MessageType.IMAGE:
                # The helper can still edit it by the id
                text = f'[photo, image_id: {message.image_id}, you can not see it now]'
            elif message.content_type == MessageType.DOCUMENT:
                text = f'[PDF "{message.file_name}", you can not read it now]'
            else:
                continue
            lines.append(f'{message.role.value}: {text}')
        return '\n'.join(lines)[-MAX_HISTORY:]

    def _get_greeting(self) -> str:
        language = f'in the language with the code "{self.language}"' if self.language else 'in English'
        return f'Greet the user now {language} with a couple of words, then pause and listen.'

    async def _notify(self, event_type: str, **data: Any) -> None:
        if not self.page.closed:
            try:
                await self.page.send_json({'type': event_type, **data})
            except (ConnectionError, RuntimeError):
                pass  # the page is closed, _listen_to_page notices it

    async def _wait_for_limit(self) -> None:
        await asyncio.sleep(config.LIVE_CALL_MAX_MINUTES * 60)
        raise CallEnd('The time limit of the call is reached')

    async def _wait_for_replacement(self) -> None:
        await self.replaced.wait()
        raise CallEnd('The call is continued in another window')

    async def _listen_to_page(self) -> None:
        while True:
            try:
                message = await self.page.receive(timeout=SILENCE_TIMEOUT)
            except TimeoutError:
                raise CallEnd('The call was suspended') from None
            if message.type == aiohttp.WSMsgType.BINARY:
                # Audio before the start is an error
                if self.started and message.data and len(message.data) % 2 == 0:
                    await self._on_sound(message.data)
            elif message.type != aiohttp.WSMsgType.TEXT:
                raise CallEnd('')
            elif self.started and message.data != '{}':  # it is a ping
                try:
                    await self._on_page_command(str(json.loads(message.data)['type']))
                except (KeyError, TypeError, ValueError):
                    logger.warning('Live call has got a wrong message from the page')

    async def _on_page_command(self, command: str) -> None:
        if command == 'interrupt':  # the circle is tapped
            await self._interrupt()
            await self._notify('interrupted')

    async def _on_started(self) -> None:
        self.started = True
        logger.info(f'Live call of {self.user_id} with {self.model} has started')
        await self._notify('started', limit=config.LIVE_CALL_MAX_MINUTES * 60, ahead=self.sends_ahead, pause=self.pause_chunks)

    async def add_photo(self, photo: str) -> bool:
        """`photo` is a data URL"""
        if not self.started or self.ended or not self.accepts_photos:
            return False
        # Tools of the helper take images by id
        image_id = self.conversation.cache_data(base64.b64decode(photo[len(PHOTO_PREFIX):]))
        await self._send_photo(photo, image_id)
        self._add_transcript('user', f'[sent a photo, image_id: {image_id}]')
        self.is_phrase_over = True
        return True

    async def add_text(self, text: str) -> bool:
        """Text written in the chat"""
        if not self.started or self.ended:
            return False
        self.is_phrase_over = True
        self._add_transcript('user', text)
        self.is_phrase_over = True
        await self._send_text(text)
        return True

    def _on_transcript(self, speaker: str, text: str) -> None:
        self._add_transcript(speaker, text)
        self.chat.add_speech(speaker, text)

    def _on_phrase_end(self) -> None:
        self.is_phrase_over = True
        self.chat.end_phrase()

    def _add_transcript(self, speaker: str, text: str) -> None:
        if not self.is_phrase_over and self.transcript and self.transcript[-1][0] == speaker:
            self.transcript[-1][1] += text
        else:
            self.transcript.append([speaker, text])
        self.is_phrase_over = False

    # Slow work of tools

    def start_job(self, work: Coroutine[Any, Any, Any]) -> asyncio.Task:
        """It goes on even if the answer is interrupted or the call is over: it may be already paid"""
        if len(self.jobs) >= MAX_TASKS:
            work.close()
            raise TooManyTasks
        job = asyncio.create_task(work)
        for tasks in (self.jobs, running_tasks):
            tasks.add(job)
            job.add_done_callback(tasks.discard)
        return job

    @staticmethod
    async def is_done_soon(job: asyncio.Task) -> bool:
        """Longer ones must not keep the user in silence"""
        done, _ = await asyncio.wait([job], timeout=SLOW_TASK)
        return bool(done)

    def deliver(self, delivery: Coroutine[Any, Any, None]) -> None:
        """In the background. The chat stays open for the results until the last one, even after the call"""
        task = asyncio.create_task(self._deliver(delivery))
        self.deliveries.add(task)
        running_tasks.add(task)
        task.add_done_callback(running_tasks.discard)

    async def _deliver(self, delivery: Coroutine[Any, Any, None]) -> None:
        try:
            await delivery
        except (ConnectionError, aiohttp.ClientError):
            logger.warning('The result of a task has not got into the live call')
        except Exception as exc:
            logger.exception(exc)
        finally:
            self.deliveries.discard(asyncio.current_task())
            if self.ended and not self.deliveries:
                await self.chat.close()
