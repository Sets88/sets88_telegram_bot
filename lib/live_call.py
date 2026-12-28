"""Voice calls with live models: the bot stands between the page of the user and OpenRouter

Audio goes both ways as mono PCM16 24 kHz: binary messages of the page, base64 inside of JSON for OpenRouter.
Live models only talk. When they need to do something, they delegate the work to the usual LLM of the bot, which has
the same tools as in the chat. The call is a part of the chat: it knows its role, memory and last messages, accepts
text and photos from there, and what was said is added to the conversation.
"""
import asyncio
import base64
import json
import time
from collections import Counter
from datetime import datetime
from typing import Any, Coroutine

import aiohttp

import config
from lib.agents import AgentTool, MemoryAgentTool, get_media_capability, get_media_models
from lib.call_session import (
    SLOW_TASK, TOO_MANY_TASKS, WAITS_FOR_BUTTON, CallEnd, CallSession, SendToChatTool, TooManyTasks
)
from lib.llm import ConversationManager, MessageRole
from lib.llm_models import AVAILABLE_LLM_MODELS
from lib.permissions import is_permitted
from lib.speech_models import can_talk
from lib.structs import ToolError
from lib.tool_context import ToolContext
from lib.utils import has_secrets, mask_secrets
from logger import logger


LIVE_URL = 'wss://openrouter.ai/api/alpha/realtime'

CONNECT_TIMEOUT = 20
CLOSE_TIMEOUT = 5

TASK_TIMEOUT = 3600  # tools have their own timeouts
MAX_TASK_TRANSCRIPT = 8000
UPDATE_LENGTH = 900  # GPT-Live accepts up to 500 tokens at once
MAX_UPDATES = 3
ANSWER_GAP = 1.5  # seconds, the sound of GPT-Live comes without such pauses inside of one answer
SKIP_LIMIT = 30  # seconds, GPT-Live doesn't tell where an answer ends, so silence must not last forever

CALL_PROMPT = """This is a voice call, these rules are more important than any other ones about the form of the answer.
Speak the language of the user and switch it when they do. Answer briefly and naturally, as people talk: \
no lists, links or markup. Do not repeat the question.
You have a helper. Delegate to it everything that needs fresh facts, news, weather, prices or careful reasoning, \
and never invent such facts. {abilities}
The call is connected to the Telegram chat with the user: your words are shown there, the user may write and send photos \
there, everything made by the helper is sent there. If the user wants to get a link, a list or a long text, \
ask the helper to send it to the chat."""

TASK_PROMPT = """You help an assistant in a live voice call. You get the transcript of the call, it may contain \
recognition mistakes and later corrections. Do what the user asked for last, use the tools for it and for fresh facts.
Your answer will be said aloud: give only the facts, in 1-4 short sentences, in the language of the user, \
without markup, ids and links. Say that something is done only if a tool has confirmed it in this very task, \
whatever the assistant has said in the transcript. If a needed detail is unclear, say what to ask the user.
Media, charts and apps made by the tools are already in the chat with the user, just say that they are there. \
Links, lists, code and long texts can't be said aloud, send them with send_to_chat."""

ABILITIES = {
    'web_search': 'search the web',
    'fetch_http_content': 'read web pages',
    'image_generation': 'draw and edit pictures',
    'run_media_model': 'work with media: {}',
    'show_chart': 'show charts',
    'create_qr_code': 'make QR codes',
    'show_widget': 'show interactive widgets',
    'subagent_webapp': 'create and change web apps',
    'subagent_interests': 'look into and change the Interests app of the user: games, movies, books, links, '
        'notes, tasks and reminders',
    'memory': 'remember facts about the user',
}

ABILITIES_PROMPT = """
Only the helper can do these things, you can't do them yourself: {}. When the user asks for any of them, call the helper \
first, even if the request is tiny. Never say that something is done, saved or sent until the helper has confirmed it: \
without the call nothing happens and the user is deceived. When its answer comes, do not repeat what you have already said."""

SLOW_ANSWER = 'It takes a while. Tell the user that it is in progress and go on talking, the result will come later.'
FAILED_ANSWER = 'It was not possible to do it, tell the user about it.'


def is_call_available(user_id: int) -> bool:
    """Live models work only through OpenRouter, the model of the chat can talk through Replicate too"""
    return is_permitted(user_id, 'can_use_live_calls') and (bool(config.OPENROUTER_API_KEY) or can_talk(user_id))


def split_update(text: str) -> list[str]:
    parts: list[str] = []
    text = text.strip()
    while text and len(parts) < MAX_UPDATES:
        end = len(text)
        if end > UPDATE_LENGTH:
            ends = (text.rfind(x, 0, UPDATE_LENGTH) + 1 for x in ('. ', '\n', ' '))
            end = next((x for x in ends if x), UPDATE_LENGTH)
        parts.append(text[:end].strip())
        text = text[end:].strip()
    return parts


class LiveCall(CallSession):
    """A model which talks by itself through a WebSocket, its helper is the usual LLM"""
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.upstream: aiohttp.ClientWebSocketResponse | None = None
        self.unhandled: Counter[str] = Counter()  # types of events, for the log
        self.is_skipping = False  # the rest of an interrupted answer is still coming
        self.context.status_callback = self._on_tool

    def _get_log_details(self) -> str:
        return f', events without handling: {dict(self.unhandled)}'

    async def _connect(self) -> str:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:
            async with asyncio.timeout(CONNECT_TIMEOUT):
                self.upstream = await session.ws_connect(
                    LIVE_URL, params={'model': self.model}, heartbeat=20, max_msg_size=0,
                    headers={'Authorization': f'Bearer {config.OPENROUTER_API_KEY}'}
                )
            try:
                return await self._talk()
            finally:
                await asyncio.shield(self._hang_up())

    def _get_jobs(self) -> list[Coroutine[Any, Any, None]]:
        return [self._listen_to_model()]

    async def _send_audio(self, audio: str) -> None:
        raise NotImplementedError

    async def _handle_event(self, event_type: str, event: dict[str, Any]) -> None:
        raise NotImplementedError

    async def _send_result(self, task_id: str, result: str) -> None:
        raise NotImplementedError

    async def _hang_up(self) -> None:
        await self.upstream.close()

    def _get_instructions(self) -> str:
        # Role or system prompt chosen in the options, and memory
        prompt = self.conversation.get_system_prompt()
        media = {get_media_capability(x) or 'speech' for x in get_media_models(self.user_id)}
        names = [
            ABILITIES[x.name or x.type].format(', '.join(sorted(media)))
            for x in self._get_tools() if (x.name or x.type) in ABILITIES
        ]
        abilities = ABILITIES_PROMPT.format(', '.join(names)) if names else ''
        prompt += f'\n\n{CALL_PROMPT.format(abilities=abilities)}\nToday is {datetime.now():%A, %d %B %Y}.'
        history = self._get_history()
        if history:
            prompt += f'\n\nLast messages of the chat before the call:\n<history>\n{history}\n</history>'
        return prompt

    def _get_tools(self) -> list[AgentTool]:
        """Tools of the chat which the helper can use"""
        helper = self._make_helper()
        provider = helper.config.model.provider
        return [
            x for x in helper.config.tools or []
            if provider in x.providers and x.is_enabled(helper, self.context)
        ]

    def _make_helper(self) -> ConversationManager:
        # Shares memory, images and chosen media models with the chat. The model is the default one: the user is waiting
        helper = self.conversation.invoke_subagent()
        helper.set_model(AVAILABLE_LLM_MODELS[config.DEFAULT_LLM_MODEL])
        helper.set_config_param('system_prompt', TASK_PROMPT)
        helper.set_config_param('tools', [*(helper.config.tools or []), SendToChatTool(self.chat)])
        return helper

    async def _send(self, event_type: str, **data: Any) -> None:
        await self.upstream.send_str(json.dumps({'type': event_type, **data}))

    async def _on_sound(self, sound: bytes) -> None:
        await self._send_audio(base64.b64encode(sound).decode())

    async def _play(self, sound: str) -> None:
        if not self.is_skipping:
            await self.page.send_bytes(base64.b64decode(sound))

    async def _interrupt(self) -> None:
        """The model stops by itself only when it hears the user"""
        self.is_skipping = True

    async def _on_answer(self) -> None:
        self.is_skipping = False
        await self._notify('answer')

    async def _listen_to_model(self) -> None:
        async for message in self.upstream:
            if message.type != aiohttp.WSMsgType.TEXT:
                continue
            event = json.loads(message.data)
            if event.get('type') == 'error':
                # Fatal ones are followed by the end of the connection
                logger.error(f'Live call error: {json.dumps(event.get("error"))[:500]}')
            else:
                await self._handle_event(event.get('type', ''), event)
        logger.error(f'Live call is closed by the provider: {self.upstream.close_code}')
        raise CallEnd('The voice model has ended the call')

    async def _on_tool(self, name: str) -> None:
        """A tool of the helper"""
        self.chat.set_status(name)

    def _start_task(self, task_id: str, request: str = '') -> None:
        self.deliver(self._run_task(task_id, request))

    async def _run_task(self, task_id: str, request: str) -> None:
        context = self.context.for_answer()
        try:
            job = self.start_job(self._do_task(request, context))
        except TooManyTasks:
            await self._send_result(task_id, TOO_MANY_TASKS)
            return
        await self._notify('working', active=True)
        is_soon = await self.is_done_soon(job)
        if not is_soon and not self.ended:
            try:
                await self._send_result(task_id, WAITS_FOR_BUTTON if context.budget.questions else SLOW_ANSWER)
            except (ConnectionError, aiohttp.ClientError):
                pass  # the call is ending, the result goes to the chat
        answer = await job
        if not self.jobs:
            self.chat.set_status('')
        await self._notify('working', active=bool(self.jobs))

        if not self.ended and not is_soon:
            try:
                await asyncio.wait_for(self.quiet.wait(), SLOW_TASK)
            except TimeoutError:
                pass
        if self.ended:
            self.chat.send_text(answer)
            return
        try:
            if is_soon:
                await self._send_result(task_id, answer)
            else:
                await self._send_text(
                    '[Message of the application, not of the user] The helper has finished the task '
                    f'"{request[:300]}": {answer}\nTell the user about it.'
                )
        except (ConnectionError, aiohttp.ClientError):
            logger.warning('The result of a task has not got into the live call')
            self.chat.send_text(answer)

    async def _do_task(self, request: str, context: ToolContext) -> str:
        logger.info(f'Task of a live call: {mask_secrets(request)[:500] or "from the transcript"}')
        try:
            async with asyncio.timeout(TASK_TIMEOUT):
                answer = (await self._ask_llm(request, context)).strip()
            if not answer:
                logger.error('The helper of a live call has given no answer')
            else:
                logger.info(f'Answer to the task of a live call: {mask_secrets(answer, has_secrets(request))[:500]}')
            return answer or FAILED_ANSWER
        except Exception as exc:
            logger.exception(exc)
            return FAILED_ANSWER

    async def _ask_llm(self, request: str, context: ToolContext) -> str:
        transcript = '\n'.join(f'{speaker}: {text.strip()}' for speaker, text in self.transcript)
        question = f'<transcript>\n{transcript[-MAX_TASK_TRANSCRIPT:]}\n</transcript>'
        history = self._get_history()
        if history:
            question = f'<chat_before_the_call>\n{history}\n</chat_before_the_call>\n\n{question}'
        if request:
            question += f'\n\nThe request of the voice assistant: {request}'

        helper = self._make_helper()
        helper.add_message(MessageRole.USER, question)
        # Text before a tool call is not an answer, None separates it
        answer = ''
        async for chunk in helper.make_request(context):
            answer = '' if chunk is None else answer + chunk
        return answer


class RealtimeCall(LiveCall):
    """OpenAI Realtime protocol, OpenRouter translates it for the models which have their own one"""
    cost = 0.0
    is_calling = False  # the phrase goes on after a call of the helper

    async def _start(self) -> None:
        # Some models accept only one update, and it has to be the first message
        await self._send('session.update', session={
            'type': 'realtime',
            'instructions': self._get_instructions(),
            'audio': self._get_audio_options(),
            'tools': self._get_functions()
        })

    def _get_audio_options(self) -> dict[str, Any]:
        return {
            'input': {'format': {'type': 'audio/pcm', 'rate': 24000}, 'transcription': {}},
            'output': {'voice': self.voice}
        }

    def _get_functions(self) -> list[dict[str, Any]]:
        functions = [{
            'type': 'function',
            'name': 'ask_helper',
            'description': 'Gives a task to your helper: to find or make something, to think over a hard question. '
                'It takes some time, so tell the user that you are working on it. Tell stories and talk without it',
            'parameters': {
                'type': 'object',
                'properties': {'request': {'type': 'string', 'description': 'What to do, with all the details'}},
                'required': ['request']
            }
        }]
        if self.conversation.config.memory:
            # The model often says that it has remembered something instead of asking the helper to do it
            functions.append({
                'type': 'function',
                'name': 'remember',
                'description': 'Saves a fact about the user forever, like a name or a preference. Call it every time when '
                    'the user asks to remember such a fact, otherwise it will be lost after the call. It reminds of nothing '
                    'and is not a list of tasks: for reminders, tasks, notes and lists call ask_helper instead',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        name: {'type': 'string', 'description': x.description}
                        for name, x in MemoryAgentTool.schema.items()
                    },
                    'required': list(MemoryAgentTool.schema)
                }
            })
        return functions

    async def _remember(self, call_id: str, arguments: str) -> None:
        try:
            result = await MemoryAgentTool().execute(self.conversation, json.loads(arguments), self.context)
            result += ' as a fact in the memory. If the user wanted a reminder, a task or a note, it is not created yet: call ask_helper'
            logger.info(f'Live call has saved to the memory: {mask_secrets(arguments)[:500]}')
        except (ToolError, TypeError, ValueError) as exc:
            logger.warning(f'Live call has not saved to the memory: {exc}, arguments: {mask_secrets(arguments)[:500]}')
            result = f'ERROR: it is not saved: {exc}'
        await self._send_result(call_id, result)

    async def _send_audio(self, audio: str) -> None:
        await self._send('input_audio_buffer.append', audio=audio)

    async def _send_photo(self, photo: str, image_id: str) -> None:
        await self._send_message({'type': 'input_image', 'image_url': photo})

    async def _send_text(self, text: str) -> None:
        await self._send_message({'type': 'input_text', 'text': text})
        await self._send('response.create')

    async def _send_message(self, part: dict[str, str]) -> None:
        await self._send('conversation.item.create', item={'type': 'message', 'role': 'user', 'content': [part]})

    async def _send_result(self, task_id: str, result: str) -> None:
        await self._send('conversation.item.create', item={
            'type': 'function_call_output', 'call_id': task_id, 'output': result
        })

    async def _handle_event(self, event_type: str, event: dict[str, Any]) -> None:
        if event_type == 'response.output_audio.delta':
            await self._play(event['delta'])
        elif event_type == 'response.output_audio_transcript.delta':
            self._on_transcript('assistant', event['delta'])
        elif event_type == 'conversation.item.input_audio_transcription.completed':
            self._on_transcript('user', event.get('transcript') or '')
            self._on_phrase_end()
        elif event_type == 'response.created':
            self.quiet.clear()
            await self._on_answer()
        elif event_type == 'response.done':
            self.quiet.set()
            self.is_skipping = False
            response = event.get('response') or {}
            # It is cancelled every time when the user interrupts
            if response.get('status') in ('failed', 'incomplete'):
                logger.error(f'Answer of a live call is {response["status"]}: {json.dumps(response.get("status_details"))[:500]}')
            if not self.is_calling:
                self._on_phrase_end()
            elif not self.is_phrase_over and self.transcript[-1][0] == 'assistant':
                self._on_transcript('assistant', ' ')
            self.is_calling = False
        elif event_type == 'input_audio_buffer.speech_started':
            # The rest of the answer is already on the page
            await self._notify('interrupted')
        elif event_type == 'response.function_call_arguments.done':
            self.is_calling = True
            if event.get('name') == 'remember':
                await self._remember(event['call_id'], event.get('arguments') or '')
                return
            try:
                request = str(json.loads(event['arguments'])['request'])
            except (KeyError, TypeError, ValueError):
                logger.warning(f'Live call has asked the helper without a request: {mask_secrets(str(event))[:500]}')
                request = ''
            self._start_task(event['call_id'], request)
        elif event_type == 'session.updated':
            await self._on_started()
            await self._send('response.create', response={'instructions': self._get_greeting()})
        elif event_type == 'openrouter.session.cost':
            self.cost = event.get('cost_dollars') or self.cost
        else:
            self.unhandled[event_type] += 1

    async def _interrupt(self) -> None:
        # Otherwise there is nothing to skip, the next sound belongs to a new answer
        self.is_skipping = not self.quiet.is_set()

    async def _hang_up(self) -> None:
        await super()._hang_up()
        logger.info(f'Live call of {self.user_id} with {self.model}: ${self.cost:.3f}')


class GeminiCall(RealtimeCall):
    """Answers to the results of functions by itself, and stops by itself when the user speaks or writes"""
    model = 'google/gemini-4-live'
    title = 'Gemini 4 Live'
    accepts_photos = True
    voices = {
        'Kore': 'female, firm', 'Aoede': 'female, breezy', 'Leda': 'female, youthful',
        'Puck': 'male, upbeat', 'Charon': 'male, calm', 'Orus': 'male, firm'
    }


class GrokCall(RealtimeCall):
    """Sound comes much faster than it is played: the answer may be ready long before the user has heard it"""
    model = 'x-ai/grok-voice'
    title = 'Grok Voice'
    sends_ahead = True
    voices = {
        'eve': 'female, energetic', 'ara': 'female, warm', 'rex': 'male, confident',
        'sal': 'neutral, smooth', 'leo': 'male, authoritative'
    }

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.play_end = 0.0  # when the page finishes playing everything it has got
        self.item_id = ''  # the phrase which is being played, and its length in seconds
        self.item_length = 0.0
        self.is_user_speaking = False
        self.heard = ''
        self.heard_item = ''
        self.shown_item = ''
        self.is_result_ready = False

    def _get_audio_options(self) -> dict[str, Any]:
        audio_format = {'type': 'audio/pcm', 'rate': 24000}
        return {
            'input': {'format': audio_format, 'transcription': {}, 'turn_detection': {'type': 'server_vad'}},
            'output': {'format': audio_format, 'voice': self.voice}
        }

    async def add_text(self, text: str) -> bool:
        if self.started and not self.ended:
            await self._notify('interrupted')
            await self._cut_answer()
        return await super().add_text(text)

    async def _interrupt(self) -> None:
        await super()._interrupt()
        await self._cut_answer()

    async def _cut_answer(self) -> None:
        left = self.play_end - time.monotonic()
        self.play_end = 0.0
        if left > 0 and self.item_id:
            # Otherwise the model would think that the user has heard everything
            await self._send(
                'conversation.item.truncate', item_id=self.item_id, content_index=0,
                audio_end_ms=int(max(self.item_length - left, 0) * 1000)
            )

    async def _send_result(self, task_id: str, result: str) -> None:
        await super()._send_result(task_id, result)
        self.is_result_ready = True
        await self._continue()

    async def _continue(self) -> None:
        """A request in the middle of an answer would cut it, and the answer to the user takes the result into account"""
        if self.is_result_ready and self.quiet.is_set() and not self.is_user_speaking:
            self.is_result_ready = False
            self.quiet.clear()
            await self._send('response.create')

    def _show_heard(self) -> None:
        text, self.heard = self.heard, ''
        if text:
            self._on_transcript('user', text)
            self._on_phrase_end()

    async def _handle_event(self, event_type: str, event: dict[str, Any]) -> None:
        if event_type == 'conversation.item.input_audio_transcription.completed':
            # Comes several times with the text recognized so far, the last one is before the answer
            item_id = event.get('item_id') or ''
            if not item_id or item_id != self.shown_item:
                self.heard = event.get('transcript') or ''
                self.heard_item = item_id
                if not self.is_user_speaking:
                    self.shown_item = item_id
                    self._show_heard()
            return
        if event_type == 'input_audio_buffer.speech_started':
            self.is_user_speaking = True
            await self._notify('interrupted')
            await self._cut_answer()
            return
        if event_type == 'response.output_audio.delta' and not self.is_skipping:
            length = len(event['delta']) * 3 / 4 / 48000
            self.play_end = max(self.play_end, time.monotonic()) + length
            if event.get('item_id') != self.item_id:
                self.item_id, self.item_length = event.get('item_id') or '', 0.0
            self.item_length += length
        elif event_type == 'response.created':
            if self.heard:
                self.shown_item = self.heard_item
                self._show_heard()
            if self.is_user_speaking:
                self.is_user_speaking = False
                self.is_result_ready = False  # the model already knows the result
        await super()._handle_event(event_type, event)
        if event_type == 'response.done':
            await self._continue()


class GptLiveCall(LiveCall):
    """Own protocol of GPT-Live, it listens and speaks at the same time and decides itself when to stop"""
    model = 'openai/gpt-live-1.2'
    title = 'GPT-Live 1.2'
    voices = {
        'marin': 'default', 'gleam': 'female', 'willow': 'female, Irish',
        'meridian': 'male', 'vesper': 'male, British'
    }
    closed = False  # the provider has confirmed that the session is over
    sound_at = float('-inf')  # when the last sound came, even a skipped one
    skipping_since = 0.0

    async def _start(self) -> None:
        await self._send('session.start', session={
            'instructions': self._get_instructions(),
            'input': [{
                'type': 'message', 'role': 'developer',
                'content': [{'type': 'input_text', 'text': self._get_greeting()}]
            }],
            'audio': {'format': {'type': 'audio/pcm', 'rate': 24000}, 'output': {'voice': self.voice}},
            'delegation': {'type': 'client'},
        })

    async def _interrupt(self) -> None:
        """There are no events about the beginning of an answer in this protocol"""
        now = time.monotonic()
        # Otherwise there is nothing to skip, the next sound belongs to a new answer
        if not self.is_skipping and now - self.sound_at <= ANSWER_GAP:
            self.is_skipping = True
            self.skipping_since = now

    async def _send_audio(self, audio: str) -> None:
        await self._send('session.input_audio.append', audio=audio)

    async def _send_text(self, text: str) -> None:
        parts = split_update(text)
        for number, part in enumerate(parts, 1):
            end = ' Reply aloud now.' if number == len(parts) else ''
            await self._send(
                'session.thinking.append', delegation_id=None, content=f'New message in the chat: "{part}".{end}'
            )

    async def _send_result(self, task_id: str, result: str) -> None:
        for part in split_update(result):
            await self._send('session.commentary.append', delegation_id=task_id, content=part)

    async def _handle_event(self, event_type: str, event: dict[str, Any]) -> None:
        if event_type == 'session.output_audio.delta':
            now = time.monotonic()
            if self.is_skipping and (now - self.sound_at > ANSWER_GAP or now - self.skipping_since > SKIP_LIMIT):
                await self._on_answer()
            self.sound_at = now
            await self._play(event['delta'])
        elif event_type == 'session.output_transcript.delta':
            self._on_transcript('assistant', event['delta'])
        elif event_type == 'session.input_transcript.delta':
            if self.is_skipping:
                # The model has heard the user, so it speaks about something new
                await self._on_answer()
            self._on_transcript('user', event['delta'])
        elif event_type == 'session.started':
            await self._on_started()
        elif event_type == 'session.delegation.created':
            self._start_task(event['delegation']['id'])
        elif event_type == 'session.closed':
            self._log_usage(event)
            raise CallEnd('The voice model has ended the call')
        else:
            self.unhandled[event_type] += 1

    def _log_usage(self, event: dict[str, Any]) -> None:
        self.closed = True
        seconds = (event.get('usage') or {}).get('seconds')
        logger.info(f'Live call of {self.user_id} with {self.model}: {seconds} seconds, {event.get("reason")}')

    async def _hang_up(self) -> None:
        """The session is paid until it is closed"""
        try:
            async with asyncio.timeout(CLOSE_TIMEOUT):
                if not self.closed and not self.upstream.closed:
                    await self._send('session.close')
                    async for message in self.upstream:
                        if message.type == aiohttp.WSMsgType.TEXT:
                            event = json.loads(message.data)
                            if event.get('type') == 'session.closed':
                                self._log_usage(event)
                                break
        except (TimeoutError, ConnectionError, aiohttp.ClientError, ValueError) as exc:
            logger.warning(f'Live call is closed without a confirmation: {type(exc).__name__}')
        finally:
            await super()._hang_up()


# The first one is the default
CALL_TYPES: dict[str, type[LiveCall]] = {x.model: x for x in (GeminiCall, GrokCall, GptLiveCall)}
