"""A call with the usual model of the chat, which can't talk by itself: its answers are read aloud phrase by phrase

The page sends silence as zeros, so a pause is known at once. Then the phrase is recognized, and Jev reads the text to find
out whether the user has finished. Models which can listen get the sound itself, they hear the intonation.
If the user goes on before the answer is heard, the answer is dropped and the phrase continues.
"""
import asyncio
import base64
import json
import re
import time
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncGenerator

import aiohttp

from lib.agents import AgentTool
from lib.call_session import TOO_MANY_TASKS, WAITS_FOR_BUTTON, CallSession, SendToChatTool, TooManyTasks
from lib.llm import ConversationManager, MessageRole, MessageType
from lib.llm.errors import describe_error
from lib.speech_models import get_call_model, get_voices
from lib.structs import ToolError, UniversalMessage
from lib.tool_catalog import ToolDetailsAgentTool
from lib.tool_context import ToolContext
from lib.user_settings import get_settings
from lib.voice_api import RATE, VoiceApi, make_wav
from logger import logger


BYTES_PER_SECOND = RATE * 2
PAUSE_CHUNKS = 6  # 240 ms of silence is a pause for the page

IS_COMPLETE = .6
IS_INTERRUPTION = .5
MAX_PAUSE = 2.5  # seconds, then the user is answered even if the phrase looks unfinished. A role may have its own
MAX_SPOKEN = 60  # seconds, longer phrases are sent to the model as a text
MAX_PHRASE = 180
TEXT_WAIT = 10  # seconds, then a model which can listen gets the sound of the phrase before a text without its recognition

MAX_SPEAKING = 2  # requests to the voice model at once
MIN_FIRST_PHRASE = 25  # characters, a long first sentence is cut to start speaking earlier
MODEL_PAUSE = .4  # seconds, then a finished sentence is said without waiting for the next one: it may be a web search
MIN_PHRASE = 60  # short sentences are read together, so the intonation is better
ANNOUNCE_WAIT = 60

SLOW_TOOLS = ('image_generation', 'run_media_model', 'subagent_webapp', 'subagent_interests')

CHAT_CALL_PROMPT = """This is a voice call, these rules are more important than any other ones about the form of the answer.
Everything you write is read aloud. Speak the language of the user and switch it when they do. Answer briefly and \
naturally, as people talk, usually in 1-3 sentences: no lists, links, markup, emoji or stage directions. Do not repeat the question.
What the user says comes from a speech recognizer or as a recording: mistakes are possible, ask again if it makes no sense.
Before you use a tool, say a few words, like "let me check", otherwise the user hears silence.
The call is connected to the Telegram chat with the user: your words are shown there, the user may write and send photos \
there, everything made by the tools appears there. Links, lists, code and long texts can't be said aloud, send them \
with send_to_chat. Messages in [square brackets] are from the application, not from the user."""

STILL_WORKING = 'It takes a while and goes on in the background. Tell the user about it and go on talking, the result will come later.'


def clean_speech(text: str) -> str:
    """Models use markup sometimes even if they are asked not to"""
    text = re.sub(r'!?\[([^\]]*)\]\([^)]*\)', r'\1', text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'^\s*(?:#+|[-*•]|>)\s+', '', text, flags=re.MULTILINE)
    return ' '.join(re.sub(r'[*`_~|]+', ' ', text).split())


def cut_phrase(text: str, is_first: bool) -> int:
    """Length of the beginning which can already be read aloud, 0 if it is too early"""
    minimum = 1 if is_first else MIN_PHRASE
    for match in re.finditer(r'[.!?…;·]+["»”)]*\s|\n', text):
        # Not after a number or an initial, like in "1. " or "J. "
        if match.end() >= minimum and re.search(r'\w{2}\W*$', text[:match.end()]):
            return match.end()
    if is_first:
        for match in re.finditer(r'[,:]\s|\s[—–-]\s', text):
            if match.end() >= MIN_FIRST_PHRASE:
                return match.end()
    return 0


class SlowTool(AgentTool):
    """Doesn't keep the user in silence, and an interruption doesn't stop the work which is already paid"""
    def __init__(self, tool: AgentTool, call: 'ChatCall') -> None:
        self.tool = tool
        self.call = call
        for name in ('type', 'providers', 'name', 'description', 'schema', 'params', 'parallel', 'repeatable', 'private', 'summary'):
            setattr(self, name, getattr(tool, name))
        self.timeout = None

    def is_enabled(self, manager: ConversationManager, context: ToolContext) -> bool:
        return self.tool.is_enabled(manager, context)

    def for_request(self, manager: ConversationManager, context: ToolContext) -> AgentTool:
        return self.tool.for_request(manager, context)

    def get_summary(self, manager: ConversationManager, context: ToolContext) -> str:
        return self.tool.get_summary(manager, context)

    def describe_part(self, name: str, context: ToolContext) -> str | None:
        return self.tool.describe_part(name, context)

    async def execute(self, conversation: ConversationManager, params: dict[str, Any], context: ToolContext) -> Any:
        try:
            job = self.call.start_job(self._work(conversation, params, context))
        except TooManyTasks:
            raise ToolError(TOO_MANY_TASKS) from None
        try:
            is_soon = await self.call.is_done_soon(job)
        except asyncio.CancelledError:
            self.call.announce_later(self.name, job)
            raise
        if is_soon:
            return job.result()
        self.call.announce_later(self.name, job)
        return WAITS_FOR_BUTTON if context.budget.questions else STILL_WORKING

    async def _work(self, conversation: ConversationManager, params: dict[str, Any], context: ToolContext) -> Any:
        return await asyncio.wait_for(self.tool.execute(conversation, params, context), self.tool.timeout)


@dataclass
class Turn:
    """An answer of the model and what it answers to"""
    message: UniversalMessage
    sound: bytes = b''
    text: str | None = None  # recognized in the sound, None if the recognition has failed
    is_shown: bool = False  # the user has heard something, or the tools are at work: it can't be dropped silently
    phrases: list[tuple[str, float]] = field(default_factory=list)  # and where it starts, in seconds
    length: float = 0.0  # seconds of the sound sent to the page
    record: list[str] | None = None  # in the transcript
    started: float = field(default_factory=time.monotonic)
    unanswered: UniversalMessage | None = None  # a text from the chat which is answered too
    task: asyncio.Task | None = None

    @property
    def is_over(self) -> bool:
        # The task is created only after the page is told about the answer
        return bool(self.task and self.task.done())


class ChatCall(CallSession):
    model = 'chat'
    title = 'Model of the chat'
    accepts_photos = True  # depends on the model
    sends_ahead = True
    pause_chunks = PAUSE_CHUNKS
    voices = {}  # depend on the model chosen by the user

    def __init__(self, botnav: Any, user_id: int, *args: Any, **kwargs: Any) -> None:
        self.voices = self.get_voices(user_id)
        super().__init__(botnav, user_id, *args, **kwargs)
        self.brain = self._make_brain()
        self.title = self.conversation.config.model.title or self.conversation.config.model.name
        self.accepts_photos = self.conversation.config.model.vision
        self.context.status_callback = self._on_tool
        self.api: VoiceApi | None = None
        self.phrase = bytearray()  # what the user is saying now
        self.is_user_speaking = False
        self.pause_start = 0.0
        self.judging: asyncio.Task | None = None
        self.recognizing: asyncio.Task | None = None  # the phrase which is being judged
        self.hurry = asyncio.Event()  # the user doesn't want to wait for the end of a long pause
        self.is_silenced = False  # the user has stopped the answer with a tap, the phrase said over it may still go on
        self.turn: Turn | None = None
        self.turn_lock = asyncio.Lock()
        self.text_lock = asyncio.Lock()  # texts and phrases get to the model in the order they came. Taken before `turn_lock`
        self.keeping: asyncio.Task | None = None  # recognition of the phrase which was said just before a text
        self.is_interrupted_text = False  # the user has begun to speak before the text could be answered
        self.unanswered: UniversalMessage | None = None  # such a text, it is answered together with the speech
        self.is_closing = False  # `ended` comes only after the last turn is stopped
        self.play_end = 0.0  # when the page finishes playing everything it has got
        self.held: float | None = None  # seconds left to play, the page waits while it is found out what the user wants

    @classmethod
    def get_voices(cls, user_id: int | None) -> dict[str, str]:
        model = get_call_model(user_id, get_settings(user_id)['call_tts_model'], 'is_speech') if user_id else None
        return get_voices(model) if model else {'default': ''}

    # The model

    def _make_brain(self) -> ConversationManager:
        """The same model with the same tools, but its own messages: the chat gets only what was really said"""
        brain = self.conversation.invoke_subagent()
        brain.set_config_param('thinking', False)
        brain.set_config_param('effort', 'none')
        prompt = f'{brain.config.system_prompt or "You are a helpful assistant"}\n\n{CHAT_CALL_PROMPT}'
        prompt += f'\nToday is {datetime.now():%A, %d %B %Y}.'
        history = self._get_history()
        if history:
            prompt += f'\n\nLast messages of the chat before the call:\n<history>\n{history}\n</history>'
        brain.set_config_param('system_prompt', prompt)
        tools = [SlowTool(x, self) if x.name in SLOW_TOOLS else x for x in brain.config.tools or []]
        brain.set_config_param('tools', [*tools, SendToChatTool(self.chat)])
        return brain

    async def _connect(self) -> str:
        settings = get_settings(self.user_id)
        async with aiohttp.ClientSession() as session:
            self.api = VoiceApi(
                session, get_call_model(self.user_id, settings['call_tts_model'], 'is_speech'),
                get_call_model(self.user_id, settings['call_stt_model'], 'is_transcription'), self.language,
                # The language of Telegram is not always the one the user speaks, then the model finds it out by itself
                self.language if self.is_language_chosen else None
            )
            try:
                return await self._talk()
            finally:
                await asyncio.shield(self._hang_up())

    async def _start(self) -> None:
        await self._on_started()
        await self._answer(self.brain.add_message(MessageRole.USER, f'[The call has started. {self._get_greeting()}]'))

    async def _hang_up(self) -> None:
        self.is_closing = True
        if self.keeping:
            self.keeping.cancel()
        async with self.text_lock:
            await self._keep_phrase()
        await self._interrupt()
        if self.unanswered:
            self.chat.send_text('⚠️ The call has ended before your last message was answered, send it again')

    async def _send_photo(self, photo: str, image_id: str) -> None:
        self.brain.add_message(MessageRole.USER, photo, MessageType.IMAGE, image_id=image_id)

    async def add_text(self, text: str) -> bool:
        if not self.started or self.ended:
            return False
        was_speaking = self.is_user_speaking
        async with self.text_lock:
            await self._keep_phrase()
            if not self.is_closing:
                # The next texts wait for the end of the same speech
                self.is_interrupted_text = self.is_user_speaking and (not was_speaking or self.unanswered is not None)
                return await super().add_text(text)
        # The usual model answers, and it has to know what was said in the call
        await self.saved.wait()
        return False

    async def _send_text(self, text: str) -> None:
        async with self.turn_lock:
            await self._stop_turn()
            self.unanswered = message = self.brain.add_message(MessageRole.USER, text)
            if not self.is_interrupted_text and not self.is_closing:
                await self._answer(message)

    async def _keep_phrase(self) -> None:
        """What was said just before a text in the chat is answered together with it, and the end of the call doesn't lose it"""
        if self.turn and self.turn.sound:
            self._show(self.turn)  # otherwise it would be forgotten with the answer
        is_waiting = self.judging and not self.judging.done()
        recognizing, self.recognizing = self.recognizing, None  # it goes on without the judge
        self._stop_judging()
        if not is_waiting or not self.phrase or not recognizing:
            return
        sound = bytes(self.phrase)
        self.phrase.clear()
        self.keeping = recognizing
        try:
            if not self.is_closing:
                # Without the text there is nothing to give to the others, and the recognition has its own time limit
                await asyncio.wait([recognizing], timeout=TEXT_WAIT if self._can_listen(sound) else None)
            text = recognizing.result() if recognizing.done() and not recognizing.cancelled() else None
        finally:
            recognizing.cancel()
            self.keeping = None
        if text is None and not self.is_closing and not self._can_listen(sound):
            self._warn_not_recognized()
        elif text or text is None and not self.is_closing:
            self._add_speech(sound, text, is_text=bool(text))
            self._on_phrase_end()
            self._on_transcript('user', text or '[not recognized]')
            self._on_phrase_end()

    def _add_speech(self, sound: bytes, text: str | None, is_text: bool) -> UniversalMessage:
        if is_text:
            return self.brain.add_message(MessageRole.USER, text)
        content = 'data:audio/wav;base64,' + base64.b64encode(make_wav(sound)).decode()
        return self.brain.add_message(MessageRole.USER, content, MessageType.AUDIO)

    # What the user says

    async def _on_sound(self, sound: bytes) -> None:
        if any(sound):
            if not self.is_user_speaking:
                self.is_user_speaking = True
                await self._on_speech_start()
            if len(self.phrase) < MAX_PHRASE * BYTES_PER_SECOND:
                self.phrase += sound
        elif self.is_user_speaking:
            self.is_user_speaking = False
            self.pause_start = time.monotonic()
            self.hurry.clear()
            self.is_silenced = False
            sound = bytes(self.phrase)
            self.recognizing = asyncio.create_task(self._recognize(sound))
            self.judging = asyncio.create_task(self._judge(sound, self.recognizing, self._is_busy()))

    async def _on_speech_start(self) -> None:
        self._stop_judging()
        turn = self.turn
        if not turn:
            return
        if self._is_playing():
            if self.held is None:
                self.held = max(self.play_end - time.monotonic(), 0)
                await self._notify('hold')
        elif not turn.is_shown and turn.sound:
            # It was only a pause
            await self._drop_turn()
            self.phrase[:0] = turn.sound

    def _stop_judging(self) -> None:
        if self.judging and self.judging is not asyncio.current_task():
            self.judging.cancel()
        self.judging = None
        if self.recognizing:
            self.recognizing.cancel()
            self.recognizing = None

    def _warn_not_recognized(self) -> None:
        self.chat.send_text('⚠️ Could not recognize the speech. If it happens again, choose another recognition model in Capabilities')

    async def _judge(self, sound: bytes, recognizing: asyncio.Task, was_busy: bool) -> None:
        """The user has made a pause. Speech cancels it at any moment, then the phrase goes on"""
        try:
            # A text from the chat cancels the judge, but still needs the recognition
            text = await asyncio.shield(recognizing)
            if text == '':  # None means that the recognition has failed
                await self._skip_phrase()
                return
            if text is None and not self._can_listen(sound):
                self._warn_not_recognized()
                await self._skip_phrase()
                return

            # A tap might have stopped the answer during the recognition
            is_busy = self._is_busy() or was_busy and self.is_silenced
            settings = self.conversation.config
            verdict = await self.api.judge(
                text, self.last_answer, self.last_answer if is_busy else None, settings.turn_prompt
            ) if text else {}
            pause = time.monotonic() - self.pause_start
            logger.info(f'Chat call: {verdict}, {pause:.1f}s after the pause')
            # A tap has already stopped the answer, but a reaction to it is still not a question
            if is_busy and (self._is_busy() or self.is_silenced):
                if verdict.get('is_interruption', 1) < IS_INTERRUPTION:
                    await self._skip_phrase()
                    return
                # Speech may cancel the judge right now, but a half of the work can't be left
                await asyncio.shield(asyncio.create_task(self._drop_turn()))
            if verdict.get('is_complete', 0) < IS_COMPLETE:
                # Without a verdict even a finished phrase waits, so the long pause of the role is not for it
                max_pause = settings.max_pause if 'is_complete' in verdict else None
                try:
                    await asyncio.wait_for(self.hurry.wait(), max((max_pause or MAX_PAUSE) - pause, 0))
                except TimeoutError:
                    pass
            async with self.text_lock:
                await self._answer_to_speech(sound, text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception(exc)

    async def _skip_phrase(self) -> None:
        """There is nothing to answer to in it"""
        self.phrase.clear()
        await self._release()
        if self.unanswered:
            self.judging = None  # from here speech stops the answer, like in _answer_to_speech
            async with self.turn_lock:
                if self.unanswered and not self.is_user_speaking and not self.is_closing:
                    await self._stop_turn()
                    await self._answer(self.unanswered)

    def _can_listen(self, sound: bytes) -> bool:
        return self.brain.config.model.audio and len(sound) < MAX_SPOKEN * BYTES_PER_SECOND

    async def _recognize(self, sound: bytes) -> str | None:
        started = time.monotonic()
        try:
            text = await self.api.recognize(sound)
            logger.info(
                f'Chat call: {len(text)} characters are recognized in {len(sound) / BYTES_PER_SECOND:.1f}s of sound, '
                f'it took {time.monotonic() - started:.1f}s'
            )
            return text
        except Exception as exc:
            logger.error(f'Chat call has not recognized the speech: {type(exc).__name__}: {exc}')
            return None

    async def _answer_to_speech(self, sound: bytes, text: str | None) -> None:
        # From here speech stops the answer, not the judge
        self.judging = None
        async with self.turn_lock:
            await self._stop_turn()
            if self.is_user_speaking:
                return
            self.phrase.clear()
            message = self._add_speech(sound, text, is_text=not self._can_listen(sound))
            await self._answer(message, sound, text)

    # What the model says

    @property
    def last_answer(self) -> str:
        return next((text for speaker, text in reversed(self.transcript) if speaker == 'assistant'), '')

    def _is_playing(self) -> bool:
        return self.held is not None or time.monotonic() < self.play_end

    def _is_busy(self) -> bool:
        """The user interrupts something"""
        return self._is_playing() or bool(self.turn and self.turn.is_shown and not self.turn.is_over)

    async def _release(self) -> None:
        """It was not an interruption, the page goes on playing"""
        if self.held is not None:
            self.play_end = time.monotonic() + self.held
            self.held = None
            await self._notify('resume')

    async def _answer(self, message: UniversalMessage, sound: bytes = b'', text: str | None = None) -> None:
        self.turn = turn = Turn(
            message, sound, text, started=self.pause_start if sound else time.monotonic(), unanswered=self.unanswered
        )
        self.unanswered = None
        self.quiet.clear()
        await self._notify('answer')
        turn.task = asyncio.create_task(self._run_turn(turn))

    async def _run_turn(self, turn: Turn) -> None:
        try:
            async with asyncio.TaskGroup() as group:
                sounds: asyncio.Queue[tuple[str, asyncio.Queue] | None] = asyncio.Queue()
                limit = asyncio.Semaphore(MAX_SPEAKING)
                group.create_task(self._play(turn, sounds))
                async with aclosing(self._get_phrases()) as phrases:
                    async for phrase in phrases:
                        parts: asyncio.Queue[bytes | None] = asyncio.Queue()
                        sounds.put_nowait((phrase, parts))
                        group.create_task(self._speak(phrase, parts, limit))
                sounds.put_nowait(None)
            if not turn.length and any(x.isalnum() for phrase, _ in turn.phrases for x in phrase):
                self.chat.send_text('⚠️ Could not read the answer aloud. If it happens again, choose another voice model in Capabilities')
        except* Exception as errors:
            exc = errors.exceptions[0]
            logger.error(f'Answer of a chat call has failed: {type(exc).__name__}: {str(exc)[:500]}')
            self.chat.send_text(f'⚠️ {describe_error(exc)}')
        finally:
            self.quiet.set()
        self.chat.set_status('')
        await self._notify('working', active=False)
        self._on_phrase_end()

    async def _get_phrases(self) -> AsyncGenerator[str, None]:
        text = ''
        is_first = True
        async with aclosing(self.brain.make_request(self.context.for_answer())) as answer:
            request: asyncio.Task | None = None
            try:
                while True:
                    request = request or asyncio.create_task(anext(answer, ''))
                    is_ended = bool(re.search(r'[.!?…;·]["»”)]*\s*$', text))
                    done, _ = await asyncio.wait([request], timeout=MODEL_PAUSE if is_ended else None)
                    chunk = None
                    if done:
                        chunk = request.result()
                        request = None
                        if chunk == '':  # only the end is empty
                            break
                        text += chunk or ''
                        if chunk:
                            self.chat.set_status('')  # the tool has finished, the model speaks again
                    # None is before a call of a tool, the words about it must not wait for its result
                    while size := len(text) if chunk is None else cut_phrase(text, is_first):
                        phrase, text = clean_speech(text[:size]), text[size:]
                        if phrase:
                            is_first = False
                            yield phrase
            finally:
                if request:
                    # The generator can't be closed while it is running
                    request.cancel()
                    await asyncio.gather(request, return_exceptions=True)
        if phrase := clean_speech(text):
            yield phrase

    async def _speak(self, phrase: str, parts: asyncio.Queue, limit: asyncio.Semaphore) -> None:
        try:
            if any(x.isalnum() for x in phrase):
                async with limit, aclosing(self.api.speak(self.voice, phrase)) as sound:
                    async for part in sound:
                        parts.put_nowait(part)
        except Exception as exc:
            # The text is in the chat anyway
            logger.error(f'Chat call has not said a phrase: {type(exc).__name__}: {exc}')
        finally:
            parts.put_nowait(None)

    async def _play(self, turn: Turn, sounds: asyncio.Queue) -> None:
        """Phrases are made at the same time, but they are sent in the right order"""
        while item := await sounds.get():
            phrase, parts = item
            self._show(turn)
            turn.phrases.append((phrase, turn.length))
            self._on_transcript('assistant', f'{phrase} ')
            turn.record = self.transcript[-1]
            while part := await parts.get():
                if not turn.length:
                    logger.info(f'Chat call: the first sound in {time.monotonic() - turn.started:.1f}s')
                length = len(part) / BYTES_PER_SECOND
                turn.length += length
                if self.held is not None:
                    self.held += length
                else:
                    self.play_end = max(self.play_end, time.monotonic()) + length
                if not self.page.closed:
                    await self.page.send_bytes(part)

    def _show(self, turn: Turn) -> None:
        """The turn becomes a part of the call"""
        if turn.is_shown:
            return
        turn.is_shown = True
        if turn.sound:
            if turn.text:
                # The recording would be sent again with every next phrase
                turn.message.content, turn.message.content_type = turn.text, MessageType.TEXT
            self._on_transcript('user', turn.text or '[not recognized]')
            self._on_phrase_end()

    async def _on_tool(self, name: str) -> None:
        # The model only reads a description, the user may still go on with the phrase
        if self.turn and name != ToolDetailsAgentTool.name:
            self._show(self.turn)
            if not self.turn.is_over:  # slow tools go on after it, and nothing would remove the status
                self.chat.set_status(name)
            await self._notify('working', active=True)

    def _forget(self, turn: Turn) -> None:
        messages = self.brain.messages
        start = next((i for i, x in enumerate(messages) if x is turn.message), len(messages))
        # Only descriptions of tools could be read before the turn is shown, they go away with the answer
        tool_types = (MessageType.TOOL_USE, MessageType.TOOL_RESULT)
        messages[start:] = [
            x for x in messages[start:]
            # What is written in the chat stays, only speech will come again
            if not (x is turn.message and turn.sound) and x.content_type not in tool_types
            and not (x.role == MessageRole.ASSISTANT and x.content_type == MessageType.TEXT)
        ]

    async def _interrupt(self) -> None:
        await self._drop_turn()

    async def _on_page_command(self, command: str) -> None:
        turn = self.turn
        if command == 'interrupt' and turn and turn.sound and not turn.is_shown and not turn.is_over:
            # The user hurries the answer and doesn't know that it is already being made
            await self._notify('interrupted')  # the page skips the sound until then
            return
        is_answering = self._is_busy() or bool(turn and not turn.is_over)
        if command == 'interrupt' and is_answering:
            self.is_silenced = True
            if turn:
                turn.unanswered = None  # the user doesn't want the answer
        await super()._on_page_command(command)
        if command == 'interrupt' and not is_answering:
            # Only now: the page skips everything sent before it is told about the interruption
            self.hurry.set()

    async def _drop_turn(self) -> None:
        async with self.turn_lock:
            await self._stop_turn()

    async def _stop_turn(self) -> None:
        """The model and the chat remember only what the user has heard"""
        turn, self.turn = self.turn, None
        if not turn:
            return
        was_playing = self._is_playing()
        left = self.held if self.held is not None else max(self.play_end - time.monotonic(), 0)
        played = turn.length - left
        is_stopped = False
        if turn.task and not turn.task.done():
            was_playing = True
            is_stopped = True
            turn.task.cancel()
            await asyncio.gather(turn.task, return_exceptions=True)
            self.chat.set_status('')
            await self._notify('working', active=False)
        self.play_end = 0.0
        self.held = None
        # After the call it is important only whether a word was said
        if is_stopped and not (turn.phrases if self.is_closing else turn.is_shown):
            self.unanswered = self.unanswered or turn.unanswered
        if not turn.is_shown:
            self._forget(turn)
        elif was_playing:
            said = self._get_said(turn, played)
            self._cut_answer(turn, said)
            self._on_phrase_end()
        if was_playing:
            await self._notify('interrupted')

    @staticmethod
    def _get_said(turn: Turn, played: float) -> str:
        said = []
        for number, (phrase, start) in enumerate(turn.phrases):
            end = turn.phrases[number + 1][1] if number + 1 < len(turn.phrases) else turn.length
            if played >= end > start:
                said.append(phrase)
            elif played > start:
                part = phrase[:int(len(phrase) * (played - start) / (end - start))]
                said.append(part.rpartition(' ')[0])
        return ' '.join(x for x in said if x)

    def _cut_answer(self, turn: Turn, said: str) -> None:
        messages = self.brain.messages
        start = next((i for i, x in enumerate(messages) if x is turn.message), len(messages)) + 1
        messages[start:] = [
            x for x in messages[start:] if x.role != MessageRole.ASSISTANT or x.content_type != MessageType.TEXT
        ]
        note = f'{said}… [interrupted by the user]' if said else '[interrupted by the user before a word was heard]'
        self.brain.add_message(MessageRole.ASSISTANT, note)
        # A photo might have been sent during the answer, it belongs to the next question
        end = next((
            i for i, x in enumerate(messages[start:], start)
            if x.role == MessageRole.USER and x.content_type != MessageType.TOOL_RESULT
        ), None)
        if end is not None:
            messages.insert(end, messages.pop())
        if turn.record:
            turn.record[1] = f'{said}…' if said else ''

    # Slow tools

    def announce_later(self, name: str, job: asyncio.Task) -> None:
        self.deliver(self._announce(name, job))

    async def _announce(self, name: str, job: asyncio.Task) -> None:
        await asyncio.wait([job])
        error = job.exception()
        if error:
            logger.error(f'{name} of a chat call has failed: {type(error).__name__}: {error}')
        result = f'it has failed: {error}' if error else str(job.result())[:4000]
        text = f'[Message of the application: {name} has finished its work: {result}\nTell the user about it briefly.]'
        deadline = time.monotonic() + ANNOUNCE_WAIT
        while not self.is_closing and time.monotonic() < deadline and (
            self.is_user_speaking or self.judging and not self.judging.done() or self.text_lock.locked()
            or self._is_playing() or not self.quiet.is_set()
        ):
            await asyncio.sleep(.3)
        turn = None
        async with self.turn_lock:
            if not self.is_closing:
                await self._stop_turn()
                await self._answer(self.brain.add_message(MessageRole.USER, text))
                turn = self.turn
        if turn:
            await asyncio.wait([turn.task])
            # After an interruption the model still remembers the result, but not after the call
            if not (self.is_closing and turn.task.cancelled()):
                return
        self._show_in_chat(name, None if error else job.result(), error)

    def _show_in_chat(self, name: str, result: Any, error: BaseException | None) -> None:
        """The call is over. Media are already in the chat, but agents only report to the model"""
        if error:
            self.chat.send_text(f'⚠️ {name} has failed: {str(error)[:500] or type(error).__name__}')
            return
        try:
            report = str(json.loads(result)['report'])
        except (KeyError, TypeError, ValueError):
            return
        if report:
            self.chat.send_text(report)
