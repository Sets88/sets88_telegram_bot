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
from typing import Any

import aiohttp
from aiohttp import web

import config
from lib.agents import AgentTool, MemoryAgentTool, get_media_capability, get_media_models
from lib.llm import AIProvider, ConversationManager, MessageRole, MessageType
from lib.live_call_chat import CallChat
from lib.permissions import is_permitted
from lib.speech_models import can_talk
from lib.structs import ToolError, ToolParameter
from lib.user_helpers import get_user_display_name
from lib.user_settings import get_settings
from lib.utils import has_secrets, mask_secrets
from logger import logger


LIVE_URL = 'wss://openrouter.ai/api/alpha/realtime'

CONNECT_TIMEOUT = 20
CLOSE_TIMEOUT = 5
# The page sends audio or pings all the time, even when the microphone is muted. Without them it is suspended or lost,
# but the call is still paid
# Timers of a minimized page may fire once a minute
SILENCE_TIMEOUT = 75
MAX_PAGE_MESSAGE = 64 * 1024

MAX_TASKS = 3
SLOW_TASK = 20  # seconds, then the model stops waiting and gets the result later
TASK_TIMEOUT = 3600  # tools have their own timeouts
MAX_TASK_TRANSCRIPT = 8000
UPDATE_LENGTH = 900  # GPT-Live accepts up to 500 tokens at once
MAX_UPDATES = 3
MAX_HISTORY = 20_000  # characters
HISTORY_LIFETIME = 3600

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

CONNECT_ERRORS = {
    402: 'Not enough money on the OpenRouter balance',
    403: 'OpenRouter does not allow this model for the account of the bot, choose another one',
    429: 'Too many calls, try again in a minute',
}

PHOTO_PREFIX = 'data:image/jpeg;base64,'

active_calls: dict[int, 'LiveCall'] = {}
# Tasks outlive the calls, a video may be ready when the user has already hung up
running_tasks: set[asyncio.Task] = set()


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


class SendToChatTool(AgentTool):
    type = 'function'
    providers = list(AIProvider)
    name = 'send_to_chat'
    description = 'Sends a text message to the Telegram chat with the user, Markdown is supported'
    schema = {'text': ToolParameter(name='text', description='Text of the message', ptype=str, required=True)}

    def __init__(self, chat: CallChat) -> None:
        self.chat = chat

    async def execute(self, conversation: ConversationManager, params: dict[str, Any]) -> str:
        text = str(params.get('text') or '').strip()
        if not text:
            raise ToolError('text is required')
        self.chat.send_text(text)
        return 'sent'


class CallEnd(Exception):
    """The text is shown to the user, an empty one means that the user has ended the call"""


class LiveCall:
    """Common part of the calls, the protocols of the models are in the subclasses"""
    model: str
    title: str
    accepts_photos = False
    sends_ahead = False  # sound comes faster than it is played
    pause_chunks: int | None = None  # how long the page listens after the last sound, None is the default
    voices: dict[str, str]  # name -> description, the first one is the default

    def __init__(
        self, botnav: Any, user_id: int, page: web.WebSocketResponse, language: str | None = None, voice: str = ''
    ) -> None:
        from llm_module import get_enabled_features, get_user_conversation  # local import, it depends on the whole bot

        self.botnav = botnav
        self.user_id = user_id
        self.page = page
        self.conversation: ConversationManager = get_user_conversation(botnav, user_id)
        self.chat = CallChat(botnav.bot, user_id, get_settings(user_id))
        self.tool_params = {
            'botnav': botnav, 'user_id': user_id, 'features': get_enabled_features(user_id, is_private=True)
        }
        self.language = language
        # An unknown voice breaks the session
        self.voice = voice if voice in self.voices else next(iter(self.voices))
        self.upstream: aiohttp.ClientWebSocketResponse | None = None
        self.transcript: list[list[str]] = []  # [speaker, text]
        self.is_phrase_over = True
        self.quiet = asyncio.Event()  # the model says nothing
        self.quiet.set()
        self.tasks: set[asyncio.Task] = set()
        self.started = False
        self.ended = False
        self.unhandled: Counter[str] = Counter()  # types of events, for the log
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
                f'Live call of {self.user_id} with {self.model} has ended: {reason or "the user has hung up"}, '
                f'events without handling: {dict(self.unhandled)}'
            )
            await self._notify('ended', reason=reason)
            if self.started:
                self.chat.send_text(f'📞 {reason or "The call is over"}')
                await self._save_transcript()
            if not self.tasks:
                await self.chat.close()

    async def _connect(self) -> str:
        """The whole call, returns why it has ended"""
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

    async def _save_transcript(self) -> None:
        """The chat goes on from the place where the call has ended"""
        from llm_module import save_conversation_to_file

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
            for speaker, text in phrases:
                self.conversation.add_message(MessageRole(speaker), text)
            try:
                save_conversation_to_file(f'{self.user_id}_{get_user_display_name(self.user_id)}', self.conversation)
            except Exception as exc:
                logger.exception(exc)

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
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)

    async def _start(self) -> None:
        raise NotImplementedError

    async def _send_audio(self, audio: str) -> None:
        raise NotImplementedError

    async def _send_photo(self, photo: str, image_id: str) -> None:
        """The model doesn't answer to it until the user says something"""
        raise NotImplementedError

    async def _send_text(self, text: str) -> None:
        """The model answers to it at once"""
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

    def _get_tools(self) -> list[AgentTool]:
        """Tools of the chat which the helper can use"""
        helper = self._make_helper()
        provider = helper.config.model.provider
        return [
            x for x in helper.config.tools or []
            if provider in x.providers and x.is_enabled(helper, self.tool_params)
        ]

    def _make_helper(self) -> ConversationManager:
        from llm_module import AVAILABLE_LLM_MODELS

        # Shares memory, images and chosen media models with the chat. The model is the default one: the user is waiting
        helper = self.conversation.invoke_subagent()
        helper.set_model(AVAILABLE_LLM_MODELS[config.DEFAULT_LLM_MODEL])
        helper.set_config_param('system_prompt', TASK_PROMPT)
        helper.set_config_param('tools', [*(helper.config.tools or []), SendToChatTool(self.chat)])
        return helper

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
                    await self._on_sound(message.data)
            elif message.type != aiohttp.WSMsgType.TEXT:
                raise CallEnd('')
            elif self.started and message.data != '{}':  # it is a ping
                try:
                    await self._on_page_command(str(json.loads(message.data)['type']))
                except (KeyError, TypeError, ValueError):
                    logger.warning('Live call has got a wrong message from the page')

    async def _on_sound(self, sound: bytes) -> None:
        await self._send_audio(base64.b64encode(sound).decode())

    async def _on_page_command(self, command: str) -> None:
        pass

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

    def _start_task(self, task_id: str, request: str = '') -> None:
        task = asyncio.create_task(self._run_task(task_id, request))
        for tasks in (self.tasks, running_tasks):
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    async def _run_task(self, task_id: str, request: str) -> None:
        try:
            if len(self.tasks) > MAX_TASKS:
                await self._send_result(task_id, 'Too many tasks at once, ask the user to wait for the previous ones.')
                return
            await self._notify('working', active=True)
            job = asyncio.create_task(self._do_task(request))
            done, _ = await asyncio.wait([job], timeout=SLOW_TASK)
            if not done and not self.ended:
                await self._send_result(task_id, SLOW_ANSWER)
            answer = await job
            await self._notify('working', active=len(self.tasks) > 1)

            if self.ended:
                self.chat.send_text(answer)
            elif done:
                await self._send_result(task_id, answer)
            else:
                try:
                    await asyncio.wait_for(self.quiet.wait(), SLOW_TASK)
                except TimeoutError:
                    pass
                await self._send_text(
                    '[Message of the application, not of the user] The helper has finished the task '
                    f'"{request[:300]}": {answer}\nTell the user about it.'
                )
        except (ConnectionError, aiohttp.ClientError):
            logger.warning('The result of a task has not got into the live call')
        except Exception as exc:
            logger.exception(exc)
        finally:
            if self.ended and len(self.tasks) <= 1:
                await self.chat.close()

    async def _do_task(self, request: str) -> str:
        logger.info(f'Task of a live call: {mask_secrets(request)[:500] or "from the transcript"}')
        try:
            async with asyncio.timeout(TASK_TIMEOUT):
                answer = (await self._ask_llm(request)).strip()
            if not answer:
                logger.error('The helper of a live call has given no answer')
            else:
                logger.info(f'Answer to the task of a live call: {mask_secrets(answer, has_secrets(request))[:500]}')
            return answer or FAILED_ANSWER
        except Exception as exc:
            logger.exception(exc)
            return FAILED_ANSWER

    async def _ask_llm(self, request: str) -> str:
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
        async for chunk in helper.make_request(self.tool_params):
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
            result = await MemoryAgentTool().execute(self.conversation, json.loads(arguments))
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
            await self.page.send_bytes(base64.b64decode(event['delta']))
        elif event_type == 'response.output_audio_transcript.delta':
            self._on_transcript('assistant', event['delta'])
        elif event_type == 'conversation.item.input_audio_transcription.completed':
            self._on_transcript('user', event.get('transcript') or '')
            self._on_phrase_end()
        elif event_type == 'response.created':
            self.quiet.clear()
            await self._notify('answer')
        elif event_type == 'response.done':
            self.quiet.set()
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
            await self._interrupt()
        return await super().add_text(text)

    async def _interrupt(self) -> None:
        await self._notify('interrupted')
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
            await self._interrupt()
            return
        if event_type == 'response.output_audio.delta':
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
            await self.page.send_bytes(base64.b64decode(event['delta']))
        elif event_type == 'session.output_transcript.delta':
            self._on_transcript('assistant', event['delta'])
        elif event_type == 'session.input_transcript.delta':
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
