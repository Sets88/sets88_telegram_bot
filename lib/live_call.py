"""Voice calls with live models: the bot stands between the page of the user and OpenRouter

Audio goes both ways as mono PCM16 24 kHz: binary messages of the page, base64 inside of JSON for OpenRouter.
Live models only talk. When they need to look something up, they delegate the work to the usual LLM of the bot.
"""
import asyncio
import base64
import json
from datetime import datetime
from typing import Any

import aiohttp
from aiohttp import web

import config
from lib.agents import AntropicWebSearchAgentTool, FetchUrlAgentTool, GetCurrentTimeAgentTool, OpenAiWebSearchAgentTool
from lib.llm import ConversationManager, MessageRole
from lib.permissions import is_permitted
from logger import logger


LIVE_URL = 'wss://openrouter.ai/api/alpha/realtime'

CONNECT_TIMEOUT = 20
CLOSE_TIMEOUT = 5
# The page sends audio or pings all the time, even when the microphone is muted. Without them it is suspended or lost,
# but the call is still paid
SILENCE_TIMEOUT = 15
MAX_PAGE_MESSAGE = 2 * 1024 * 1024  # a photo is the biggest one, the page makes it smaller

MAX_TASKS = 3
TASK_TIMEOUT = 90
MAX_TASK_TRANSCRIPT = 8000
UPDATE_LENGTH = 900  # GPT-Live accepts up to 500 tokens at once
MAX_UPDATES = 3

CALL_PROMPT = """You are a friendly voice assistant in a call with the user.
Speak the language of the user and switch it when they do. Answer briefly and naturally, as people talk: \
no lists, links or markup. Do not repeat the question.
Delegate to your helper everything that needs fresh facts, news, weather, prices, web search or careful reasoning, \
and never invent such facts."""

TASK_PROMPT = """You help an assistant in a live voice call. You get the transcript of the call, it may contain \
recognition mistakes and later corrections. Do what the user asked for last, use the tools for fresh facts.
Your answer will be said aloud: give only the facts, in 1-4 short sentences, in the language of the user, \
without markup and links. If a needed detail is unclear, say what to ask the user."""

CONNECT_ERRORS = {
    402: 'Not enough money on the OpenRouter balance',
    403: 'OpenRouter does not allow this model for the account of the bot, choose another one',
    429: 'Too many calls, try again in a minute',
}

PHOTO_PREFIX = 'data:image/jpeg;base64,'

active_calls: dict[int, 'LiveCall'] = {}


def is_call_available(user_id: int) -> bool:
    return bool(config.OPENROUTER_API_KEY) and is_permitted(user_id, 'can_use_live_calls')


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


def get_photo(data: str) -> str | None:
    """A message of the page is either a photo or a ping"""
    try:
        photo = json.loads(data).get('photo')
        if isinstance(photo, str) and photo.startswith(PHOTO_PREFIX):
            if base64.b64decode(photo[len(PHOTO_PREFIX):], validate=True)[:3] == b'\xff\xd8\xff':
                return photo
    except (AttributeError, ValueError):
        pass
    return None


class CallEnd(Exception):
    """The text is shown to the user, an empty one means that the user has ended the call"""


class LiveCall:
    """Common part of the calls, the protocols of the models are in the subclasses"""
    model: str
    title: str
    accepts_photos = False
    voices: dict[str, str]  # name -> description, the first one is the default

    def __init__(self, user_id: int, page: web.WebSocketResponse, language: str | None = None, voice: str = '') -> None:
        self.user_id = user_id
        self.page = page
        self.language = language
        # An unknown voice breaks the session
        self.voice = voice if voice in self.voices else next(iter(self.voices))
        self.upstream: aiohttp.ClientWebSocketResponse | None = None
        self.transcript: list[list[str]] = []  # [speaker, text]
        self.tasks: set[asyncio.Task] = set()
        self.started = False
        self.replaced = asyncio.Event()

    async def run(self) -> None:
        previous = active_calls.get(self.user_id)
        if previous:
            previous.replaced.set()
        active_calls[self.user_id] = self

        reason = ''
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:
                async with asyncio.timeout(CONNECT_TIMEOUT):
                    self.upstream = await session.ws_connect(
                        LIVE_URL, params={'model': self.model}, heartbeat=20, max_msg_size=0,
                        headers={'Authorization': f'Bearer {config.OPENROUTER_API_KEY}'}
                    )
                try:
                    reason = await self._talk()
                finally:
                    await asyncio.shield(self._hang_up())
        except aiohttp.WSServerHandshakeError as exc:
            logger.error(f'Live call with {self.model} is refused: {exc.status}')
            reason = CONNECT_ERRORS.get(exc.status, 'The voice model is not available, try again later')
        except (aiohttp.ClientError, TimeoutError) as exc:
            logger.error(f'Live call has failed: {type(exc).__name__}')
            reason = 'Could not connect to the voice model, try again later'
        finally:
            if active_calls.get(self.user_id) is self:
                del active_calls[self.user_id]
            await self._notify('ended', reason=reason)

    async def _talk(self) -> str:
        """Returns why the call has ended"""
        await self._start()
        jobs = [asyncio.create_task(x) for x in (
            self._listen_to_page(), self._listen_to_model(), self._wait_for_limit(), self._wait_for_replacement()
        )]
        try:
            done, _ = await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
            exc = done.pop().exception()
            if isinstance(exc, CallEnd):
                return str(exc)
            logger.error(f'Live call is broken: {exc!r}')
            return 'The connection is lost'
        finally:
            for job in (*jobs, *self.tasks):
                job.cancel()
            await asyncio.gather(*jobs, *self.tasks, return_exceptions=True)

    async def _start(self) -> None:
        raise NotImplementedError

    async def _send_audio(self, audio: str) -> None:
        raise NotImplementedError

    async def _send_photo(self, photo: str) -> None:
        raise NotImplementedError

    async def _handle_event(self, event_type: str, event: dict[str, Any]) -> None:
        raise NotImplementedError

    async def _send_result(self, task_id: str, result: str) -> None:
        raise NotImplementedError

    async def _hang_up(self) -> None:
        await self.upstream.close()

    def _get_instructions(self) -> str:
        return f'{CALL_PROMPT}\nToday is {datetime.now():%A, %d %B %Y}.'

    def _get_greeting(self) -> str:
        language = f'in the language with the code "{self.language}"' if self.language else 'in English'
        return f'Greet the user now {language} with a couple of words, then pause and listen.'

    async def _send(self, event_type: str, **data: Any) -> None:
        await self.upstream.send_str(json.dumps({'type': event_type, **data}))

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
                    await self._send_audio(base64.b64encode(message.data).decode())
            elif message.type == aiohttp.WSMsgType.TEXT:
                photo = get_photo(message.data)
                if photo and self.started and self.accepts_photos:
                    await self._send_photo(photo)
            else:
                raise CallEnd('')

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

    async def _on_started(self) -> None:
        self.started = True
        await self._notify('started', limit=config.LIVE_CALL_MAX_MINUTES * 60, photos=self.accepts_photos)

    async def _on_transcript(self, speaker: str, text: str) -> None:
        self._add_transcript(speaker, text)
        await self._notify('transcript', speaker=speaker, text=text)

    def _add_transcript(self, speaker: str, text: str) -> None:
        if self.transcript and self.transcript[-1][0] == speaker:
            self.transcript[-1][1] += text
        else:
            self.transcript.append([speaker, text])

    def _start_task(self, task_id: str, request: str = '') -> None:
        task = asyncio.create_task(self._run_task(task_id, request))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _run_task(self, task_id: str, request: str) -> None:
        if len(self.tasks) > MAX_TASKS:
            answer = 'Too many tasks at once, ask the user to wait for the previous ones.'
        else:
            await self._notify('working', active=True)
            try:
                async with asyncio.timeout(TASK_TIMEOUT):
                    answer = await self._ask_llm(request)
            except Exception as exc:
                logger.exception(exc)
                answer = ''
            finally:
                await self._notify('working', active=len(self.tasks) > 1)
        await self._send_result(task_id, answer.strip() or 'It was not possible to find it out, tell the user about it.')

    async def _ask_llm(self, request: str) -> str:
        from llm_module import AVAILABLE_LLM_MODELS  # local import, it depends on the whole bot

        conversation = ConversationManager()
        conversation.set_user_id(self.user_id)
        conversation.set_model(AVAILABLE_LLM_MODELS[config.DEFAULT_LLM_MODEL])
        conversation.set_config_param('max_tokens', 8192)
        conversation.set_config_param('system_prompt', TASK_PROMPT)
        conversation.set_config_param('memory', is_permitted(self.user_id, 'can_use_memory_tool'))
        if is_permitted(self.user_id, 'can_use_tools'):
            conversation.set_config_param('tools', [
                OpenAiWebSearchAgentTool(), AntropicWebSearchAgentTool(), FetchUrlAgentTool(), GetCurrentTimeAgentTool()
            ])

        transcript = '\n'.join(f'{speaker}: {text.strip()}' for speaker, text in self.transcript)
        question = f'<transcript>\n{transcript[-MAX_TASK_TRANSCRIPT:]}\n</transcript>'
        if request:
            question += f'\n\nThe request of the voice assistant: {request}'
        conversation.add_message(MessageRole.USER, question)
        # Text before a tool call is not an answer, None separates it
        answer = ''
        async for chunk in conversation.make_request({'user_id': self.user_id}):
            answer = '' if chunk is None else answer + chunk
        return answer


class GeminiCall(LiveCall):
    """OpenAI Realtime protocol, translated by OpenRouter"""
    model = 'google/gemini-4-live'
    title = 'Gemini 4 Live'
    accepts_photos = True
    voices = {
        'Kore': 'female, firm', 'Aoede': 'female, breezy', 'Leda': 'female, youthful',
        'Puck': 'male, upbeat', 'Charon': 'male, calm', 'Orus': 'male, firm'
    }
    cost = 0.0

    async def _start(self) -> None:
        # The only update which is accepted, it has to be the first message
        await self._send('session.update', session={
            'type': 'realtime',
            'instructions': self._get_instructions(),
            'audio': {
                'input': {'format': {'type': 'audio/pcm', 'rate': 24000}, 'transcription': {}},
                'output': {'voice': self.voice}
            },
            'tools': [{
                'type': 'function',
                'name': 'ask_helper',
                'description': 'Your helper finds fresh facts in the web, reads pages and thinks over hard questions. '
                    'It takes some time, so tell the user that you are looking it up',
                'parameters': {
                    'type': 'object',
                    'properties': {'request': {'type': 'string', 'description': 'What to do, with all the details'}},
                    'required': ['request']
                }
            }]
        })

    async def _send_audio(self, audio: str) -> None:
        await self._send('input_audio_buffer.append', audio=audio)

    async def _send_photo(self, photo: str) -> None:
        # The model doesn't answer to it until the user says something
        await self._send('conversation.item.create', item={
            'type': 'message', 'role': 'user', 'content': [{'type': 'input_image', 'image_url': photo}]
        })
        self._add_transcript('user', ' [sent a photo to the voice assistant] ')

    async def _send_result(self, task_id: str, result: str) -> None:
        await self._send('conversation.item.create', item={
            'type': 'function_call_output', 'call_id': task_id, 'output': result
        })

    async def _handle_event(self, event_type: str, event: dict[str, Any]) -> None:
        if event_type == 'response.output_audio.delta':
            await self.page.send_bytes(base64.b64decode(event['delta']))
        elif event_type == 'response.output_audio_transcript.delta':
            await self._on_transcript('assistant', event['delta'])
        elif event_type == 'conversation.item.input_audio_transcription.completed':
            await self._on_transcript('user', event.get('transcript') or '')
        elif event_type == 'response.created':
            await self._notify('answer')
        elif event_type == 'input_audio_buffer.speech_started':
            # The rest of the answer is already on the page
            await self._notify('interrupted')
        elif event_type == 'response.function_call_arguments.done':
            try:
                request = str(json.loads(event['arguments'])['request'])
            except (KeyError, TypeError, ValueError):
                request = ''
            self._start_task(event['call_id'], request)
        elif event_type == 'session.updated':
            await self._on_started()
            await self._send('response.create', response={'instructions': self._get_greeting()})
        elif event_type == 'openrouter.session.cost':
            self.cost = event.get('cost_dollars') or self.cost

    async def _hang_up(self) -> None:
        await super()._hang_up()
        logger.info(f'Live call of {self.user_id} with {self.model}: ${self.cost:.3f}')


class GptLiveCall(LiveCall):
    """Own protocol of GPT-Live, it listens and speaks at the same time and decides itself when to stop"""
    model = 'openai/gpt-live-1.2'
    title = 'GPT-Live 1.2'
    voices = {
        'marin': 'default', 'gleam': 'female', 'willow': 'female, Irish',
        'meridian': 'male', 'vesper': 'male, British'
    }
    closed = False  # the provider has confirmed that the session is over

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

    async def _send_audio(self, audio: str) -> None:
        await self._send('session.input_audio.append', audio=audio)

    async def _send_result(self, task_id: str, result: str) -> None:
        for part in split_update(result):
            await self._send('session.commentary.append', delegation_id=task_id, content=part)

    async def _handle_event(self, event_type: str, event: dict[str, Any]) -> None:
        if event_type == 'session.output_audio.delta':
            await self.page.send_bytes(base64.b64decode(event['delta']))
        elif event_type == 'session.output_transcript.delta':
            await self._on_transcript('assistant', event['delta'])
        elif event_type == 'session.input_transcript.delta':
            await self._on_transcript('user', event['delta'])
        elif event_type == 'session.started':
            await self._on_started()
        elif event_type == 'session.delegation.created':
            self._start_task(event['delegation']['id'])
        elif event_type == 'session.closed':
            self._log_usage(event)
            raise CallEnd('The voice model has ended the call')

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
CALL_TYPES: dict[str, type[LiveCall]] = {x.model: x for x in (GeminiCall, GptLiveCall)}
