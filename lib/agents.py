from __future__ import annotations
from typing import TYPE_CHECKING, Type
import abc
import asyncio
import copy
from io import BytesIO
from datetime import datetime
from typing import Any, Coroutine, Literal
import json
import os
import uuid

from telebot import types
from telebot.types import WebAppInfo
from telebot.asyncio_helper import ApiTelegramException


import config
from lib import media_runner
from lib.audio import get_audio_format, is_audio_url, make_audio_file
from lib.confirmation import confirm
from lib.media_models import (
    REPLICATE_MODELS, InputError, choose_model, convert_param, describe_model, get_allowed_replicate_models, get_drawing_models,
    get_images_field, get_input_field, get_media_kind, get_music_models, get_video_models, prepare_input
)
from lib.media_runner import get_allowed_models, get_media_model
from lib.qr_code import QR_KINDS, make_content, render_qr_code
from lib.speech_models import get_speech_models, get_transcription_models
from logger import logger
from lib.storage import write_text
from lib.structs import AIProvider, ToolError, ToolParameter, ToolTargetError, MessageRole, MessageType
from lib.user_settings import is_capability_on
from lib.webapp_auth import is_valid_app_id
from lib.chart_image import render_chart
from lib.web_images import load_image
from lib.web_client import WebError, is_trusted_site
from lib.web_pages import load_page
from lib.widgets import (
    CHART_TYPES, MAX_CAPTION, are_widgets_blocked, build_chart_html, check_widget_html, mark_widgets_blocked, prepare_chart
)
from lib.tool_context import ToolContext


if TYPE_CHECKING:
    from lib.llm import ConversationManager
    from telebot_nav import TeleBotNav


SUBAGENT_PROMPT = '''You are a worker agent, your task is given by another model, not by the user.
Complete the task with your tools. Nobody can answer your questions: if some details are missing,
choose reasonable defaults yourself. If a tool returns an error, fix the cause instead of repeating the same call.
When the work is done, reply with a short report: what was done, ids and links returned by the tools.
If the task can not be done, explain why.
'''

SUBAGENT_RESULT_LIMIT = 2000


OPENAI_IMAGE_MODELS: set[str] = {
    'gpt-image-1.5'
}


class AgentTool(abc.ABC):
    type: str = ''
    providers: list[AIProvider] = []
    name: str | None = None
    description: str | None = None
    schema: dict[str, ToolParameter] | None = None
    params: dict[str, Any] | None = None
    top_level_description: str | None = None
    timeout: int | None = 600
    # The same call can give a new result, so it is not a sign of a loop
    parallel: bool = False  # only reads something, so several calls can be executed at once
    repeatable: bool = False
    private: bool = False  # arguments may have passwords, they are not written to the log
    # For rarely used tools: one line which tells when to use it, the model asks for the rest, see lib/tool_catalog.py
    summary: str | None = None

    def dump(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            'type': self.type,
            'name': self.name,
            'description': self.description,
            'schema': {}
        }
        if self.schema:
            for param_name, param in self.schema.items():
                result['schema'][param_name] = {
                    'description': param.description,
                    'type': param.ptype.__name__,
                    'required': param.required
                }
        if self.params:
            result['params'] = self.params

        return result

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        return True

    def for_request(self, manager: 'ConversationManager', context: ToolContext) -> 'AgentTool':
        """The tool as the model sees it, may depend on what is allowed to the user"""
        return self

    def get_summary(self, manager: 'ConversationManager', context: ToolContext) -> str:
        return self.summary or ''

    def describe_part(self, name: str, context: ToolContext) -> str | None:
        """Details which are too long for the description of the tool"""
        return None

    @abc.abstractmethod
    async def execute(self, conversation: 'ConversationManager', params: dict[str, Any], context: ToolContext) -> Any:
        pass


class OpenAiWebSearchAgentTool(AgentTool):
    type = 'web_search'
    providers = [AIProvider.OPENAI]

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        return 'Not implemented yet'


class AntropicWebSearchAgentTool(AgentTool):
    type = 'web_search_20250305'
    providers = [AIProvider.ANTHROPIC]
    name='web_search'
    params={'max_uses': 5}

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        return 'Not implemented yet'


class GetCurrentTimeAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'get_current_time'
    description = 'Returns the current time in YYYY-MM-DD HH:MM:SS format'
    repeatable = True
    schema = {}

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def get_images_list(conversation: 'ConversationManager', images: list[str] | None) -> list[BytesIO]:
    image_bytes_list: list[BytesIO] = []

    for image_id in images or []:
        img_data = conversation.get_cached_data(image_id)

        if not img_data:
            raise ToolError(f'image_id {image_id} is not available anymore, ask the user to send the image again')

        if get_audio_format(img_data):
            raise ToolError(f'{image_id} is audio, not an image')

        image = BytesIO(img_data)
        image.name = 'image.jpg'
        image_bytes_list.append(image)
    return image_bytes_list


async def cache_files(conversation: 'ConversationManager', result: Any) -> list[str]:
    file_ids: list[str] = []
    for item in result if isinstance(result, list) else [result]:
        if hasattr(item, 'read'):
            try:
                item = await asyncio.to_thread(item.read)
            except Exception as exc:
                # The user already has the file, only further edits are not possible
                logger.warning(f'Failed to download the result: {type(exc).__name__}')
                continue
        if isinstance(item, bytes):
            file_ids.append(conversation.cache_data(item))
    return file_ids


IN_TEXT_PARAM = ToolParameter(
    name='in_text', description='true only if it illustrates a text you are going to write: an article, a story, a guide. '
        'Then it is not sent right away, you put it between the paragraphs of your answer yourself. '
        'Make all the pictures first and then write the whole text. Omit it for ordinary requests',
    ptype=bool, required=False
)


def is_for_text(params: dict[str, Any], context: ToolContext) -> bool:
    """Not every answer can have pictures inside"""
    return params.get('in_text') is True and context.inline_images is not None


def keep_for_text(conversation: 'ConversationManager', context: ToolContext, image_ids: list[str]) -> str:
    for image_id in image_ids:
        context.inline_images[image_id] = conversation.get_cached_data(image_id)
    return json.dumps({
        'status': 'ready for the answer you are writing now: put it there on a separate line. If you do not, it is sent '
            'to the user right after this answer. In both cases the user gets it now, so do not put it into later answers '
            'unless the user asks to show it again',
        'markdown': [f'![caption](image:{x})' for x in image_ids], 'image_ids': image_ids
    })


class ImageGenerationAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'image_generation'
    description = 'Generates or edits an image and sends it to the user based on the provided prompt;' + \
        'In case of editing, the original image_id list should be provided as a reference. ' + \
        'The user gets the image right away, the result contains its image_id for further edits.'
    schema = {
            'prompt': ToolParameter(
                name='prompt', description='A richly detailed prompt in English designed for '
                    'a diffusion model to generate an image',
                ptype=str, required=True
            ),
            'images': ToolParameter(
                name='images', description='List of image_id to use as input for image generation, '
                    'if multiple images are provided, a collage will be generated',
                ptype=list[str], required=False
            )
        }

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        user_id: int = context.user_id

        if not user_id or not is_capability_on(user_id, 'images'):
            return False

        return bool(get_drawing_models(user_id))

    def for_request(self, manager: 'ConversationManager', context: ToolContext) -> 'AgentTool':
        tool = copy.copy(self)
        names = [*get_drawing_models(context.user_id), *OPENAI_IMAGE_MODELS]
        tool.schema = {
            **self.schema,
            'model': ToolParameter(
                name='model', description='Only when the user has named a model for this image, otherwise omit it: '
                    'the model chosen in the settings is used',
                ptype=Literal[tuple(names)], required=False
            )
        }
        if context.inline_images is not None:
            tool.schema['in_text'] = IN_TEXT_PARAM
            tool.description += ' The exception is in_text=true: use it for illustrations of your text.'
        return tool

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        if not params.get('prompt'):
            raise ToolError('prompt is required')

        botnav: 'TeleBotNav' = context.botnav
        user_id: int = context.user_id
        prompt: str = params['prompt']
        available = get_drawing_models(user_id)
        if not available:
            raise ToolError('image generation is not available for this user')
        model = params.get('model') or conversation.config.drawing_model
        if model not in available and model not in OPENAI_IMAGE_MODELS:
            if params.get('model'):
                raise ToolError(
                    f'model {model} is not available, choose one of: {", ".join([*available, *OPENAI_IMAGE_MODELS])}'
                )
            model = choose_model(model, available)
        images = get_images_list(conversation, params.get('images'))
        for_text = is_for_text(params, context)
        input_data: dict[str, Any] = {'prompt': prompt}
        if images and model not in OPENAI_IMAGE_MODELS:
            image_field = get_images_field(model)
            if not image_field:
                raise ToolError(f'model {model} can not edit images')
            input_data[image_field] = images

        context.budget.take_media('image')
        try:
            if model in OPENAI_IMAGE_MODELS:
                async with media_runner.paid_run(user_id, 'image'):
                    result = await conversation.openai_instance.image_generate(
                        image_model=model, prompt=prompt, images=images
                    )
            else:
                result = await media_runner.run_with_status(botnav, context.chat_id, user_id, model, input_data)
        except InputError as exc:
            raise ToolError(str(exc))
        except Exception as exc:
            logger.exception(exc)
            # Such errors explain what is wrong with the request, e.g. that the prompt is not allowed
            raise ToolError(f'image generation failed: {str(exc)[:500]}')

        image_ids = await cache_files(conversation, result)
        if for_text and image_ids:
            return keep_for_text(conversation, context, image_ids)

        async def send() -> None:
            if model not in OPENAI_IMAGE_MODELS:
                # Even if it could not be downloaded, Telegram may get it by the link
                await media_runner.deliver(botnav, context.chat_id, model, input_data, result)
                return
            for image in result:
                await botnav.await_coro_sending_action(
                    context.chat_id, botnav.bot.send_photo(context.chat_id, image), 'upload_photo'
                )

        status = await try_to_send(send(), 'the image is already sent to the user')
        return json.dumps({'status': status, 'image_ids': image_ids})


async def try_to_send(sending: Coroutine[Any, Any, None], success: str) -> str:
    """The result is paid for: when Telegram has not accepted it, the model must not make it again"""
    try:
        await sending
        return success
    except Exception as exc:
        logger.exception(exc)
        return 'it is made and paid for, but Telegram has not accepted it. Do not make it again, tell the user about it'


def get_media_capability(model_name: str) -> str | None:
    """The switch of the user which this model depends on, speech and transcription have none"""
    model = get_media_model(model_name)
    if model['output_type'] == 'video':
        return 'video'
    if model['output_type'] in ('photo', 'file'):
        return 'images'
    if model['output_type'] == 'audio' and not model.get('is_speech'):
        return 'music'
    return None


def get_media_models(user_id: int) -> list[str]:
    """Models which are allowed to the user and not switched off by them"""
    names = {x: get_media_capability(x) for x in get_allowed_models(user_id)}
    return [name for name, capability in names.items() if not capability or is_capability_on(user_id, capability)]


class ReplicateAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'run_media_model'
    summary = (
        'makes videos, music and songs, reads a text aloud, recognizes speech in audio, upscales and restores photos, '
        'and draws with a certain model or parameters which image_generation does not have. It costs money: only when the user asks.'
    )
    timeout = 1800  # a long video takes many minutes
    description = (
        'Runs a media model: video, music, speech, transcription of audio, upscaling, restoration of photos, or an image with parameters '
        'which image_generation does not have. For other pictures use image_generation instead. '
        'If the user has named a model, use exactly it. '
        'The result is sent to the user right away. Runs cost real money, video the most: make a video or music only '
        'when the user asks for it, one at a time, and do not repeat a successful run. Before a video the user gets a button '
        'to confirm it, so do not ask them yourself. '
        'Images are passed as image_id. Audio is passed as audio_id: you get it when the user attaches an audio file or '
        'replies to it, and in results of this tool. A link given by the user can be passed instead of audio_id, but only '
        'a direct one to an mp3 or wav file: pages of YouTube, Spotify and the like do not work, ask for a file then. '
        'The prompt is better in English, lyrics in the language of the song.'
    )

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        return bool(context.user_id and get_media_models(context.user_id))

    def get_preferred_models(self, manager: 'ConversationManager', user_id: int) -> dict[str, str]:
        """Purpose -> the model chosen in the settings"""
        names = get_media_models(user_id)
        preferred = {
            purpose: choose_model(model, [x for x in available if x in names])
            for purpose, model, available in (
                ('video', manager.config.video_model, get_video_models(user_id)),
                ('music', manager.config.music_model, get_music_models(user_id)),
                ('speech', manager.config.tts_model, get_speech_models(user_id)),
                ('transcription', manager.config.stt_model, get_transcription_models(user_id))
            )
        }
        return {purpose: model for purpose, model in preferred.items() if model}

    def get_summary(self, manager: 'ConversationManager', context: ToolContext) -> str:
        # The settings are here and not in the details: those stay in the conversation and become old
        lines = [self.summary]
        preferred = self.get_preferred_models(manager, context.user_id)
        if preferred:
            lines.append(
                f'Models chosen in the settings: {", ".join(f"{x} - {y}" for x, y in preferred.items())}. Take another one only '
                'if the user has named it, or if the chosen one is not able to do what is asked, for example such a length.'
            )
        switched_off = [x for x in ('images', 'video', 'music') if not is_capability_on(context.user_id, x)]
        if switched_off:
            lines.append(
                f'The user has switched off: {", ".join(switched_off)}. If they ask for it, say that it can be switched on '
                'in the options, Capabilities.'
            )
        return ' '.join(lines)

    def for_request(self, manager: 'ConversationManager', context: ToolContext) -> 'AgentTool':
        names = get_media_models(context.user_id)
        preferred = self.get_preferred_models(manager, context.user_id).values()
        tool = copy.copy(self)
        tool.description = '\n'.join([
            self.description,
            'Use the models chosen in the settings, they are named in the list of tools. '
            'If a model has no Input here, ask get_tool_details for it by the name of the model before you run it. Models:',
            *(describe_model(x, get_media_model(x), is_short=x not in preferred) for x in names)
        ])
        tool.schema = {
            'model': ToolParameter(
                name='model', description='Name of the model', ptype=Literal[tuple(names)], required=True
            ),
            'input': ToolParameter(
                name='input', description='Input of the model, its fields are listed in the description',
                ptype=dict, required=True
            )
        }
        return tool

    def describe_part(self, name: str, context: ToolContext) -> str | None:
        return describe_model(name, get_media_model(name)) if name in get_media_models(context.user_id) else None

    def prepare_param(self, conversation: 'ConversationManager', name: str, param: dict[str, Any], value: Any) -> Any:
        ptype = param['type']
        if ptype in ('photo', 'photo_list'):
            ids = value if isinstance(value, list) else [value]
            if not ids or not all(isinstance(x, str) for x in ids) or (ptype == 'photo' and len(ids) != 1):
                raise ToolError(f'{name} has to be {"one image_id" if ptype == "photo" else "a list of image_id"}')
            images = get_images_list(conversation, ids)
            return images[0] if ptype == 'photo' else images

        if ptype == 'audio':
            if is_audio_url(value):
                return value
            data = conversation.get_cached_data(value) if isinstance(value, str) else None
            if not data or not get_audio_format(data):
                raise ToolError(f'{name} has to be an audio_id of an available file or a direct link, ask the user to send the audio again')
            return make_audio_file(data)

        try:
            return convert_param(name, param, value)
        except InputError as exc:
            raise ToolError(str(exc)) from None

    def prepare_input(self, conversation: 'ConversationManager', model_name: str, data: Any) -> dict[str, Any]:
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except ValueError:
                pass
        if not isinstance(data, dict):
            raise ToolError('input has to be an object')

        model = get_media_model(model_name)
        main_field = get_input_field(model)
        fields = {
            main_field: {'type': 'str' if model['input_type'] == 'text' else model['input_type']},
            **model.get('available_params', {})
        }
        data = {key: value for key, value in data.items() if value not in (None, '', [])}

        unknown = [x for x in data if x not in fields]
        if unknown:
            raise ToolError(f'{model_name} has no input {", ".join(unknown)}. {describe_model(model_name, model)}')
        if main_field not in data:
            raise ToolError(f'{main_field} is required in the input. {describe_model(model_name, model)}')
        return {key: self.prepare_param(conversation, key, fields[key], value) for key, value in data.items()}

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        user_id: int = context.user_id
        model_name = params.get('model')
        allowed = get_media_models(user_id)
        if model_name not in allowed:
            raise ToolError(f'model {model_name} is not available, choose one of: {", ".join(allowed)}')

        input_data = self.prepare_input(conversation, model_name, params.get('input'))
        model = get_media_model(model_name)
        kind = get_media_kind(model)
        try:
            # Before the user is asked
            full_input = prepare_input(model, input_data)
            context.budget.take_media(kind)
            if kind == 'video':
                await confirm(context, self.describe_run(model_name, full_input))
            result = await media_runner.run_with_status(context.botnav, context.chat_id, user_id, model_name, input_data)
        except InputError as exc:
            raise ToolError(str(exc))
        except ToolError:
            raise
        except Exception as exc:
            logger.exception(exc)
            raise ToolError(f'{model_name} failed: {str(exc)[:500]}')

        output_type = model['output_type']
        sending = media_runner.deliver(context.botnav, context.chat_id, model_name, input_data, result)
        if output_type == 'text':
            status = await try_to_send(sending, 'the text is already sent to the user')
            return json.dumps({'status': status, 'text': result}, ensure_ascii=False)
        answer: dict[str, Any] = {'status': await try_to_send(sending, 'the result is already sent to the user')}
        if output_type in ('photo', 'file'):
            answer['image_ids'] = await cache_files(conversation, result)
        if output_type == 'audio':
            answer['audio_ids'] = await cache_files(conversation, result)
        return json.dumps(answer)

    @staticmethod
    def describe_run(model_name: str, data: dict[str, Any]) -> str:
        details = [f'{x}: {data[x]}' for x in ('duration', 'resolution') if x in data]
        prompt = str(data.get('prompt') or '')
        return '\n\n'.join([f'🎬 Make a video with {", ".join([model_name, *details])}? It is paid.', prompt[:500]])


class MemoryAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'memory'
    description = (
        'Saves facts about user as key-value pair to the user memory, where key is a short to ' +
        'represent it to user and value is the actual information to remember with ' + 
        'short description, always call it if user asks to remember something'
    )
    schema = {
        'key': ToolParameter(
            name='key', description='The key is the short name to represent the memory, '
                'like language, timezone, birthdate etc. max 20 characters latin letters or _',
            ptype=str, required=True
        ),
        'value': ToolParameter(
            name='value', description='The value is the actual information to remember'
                'with short description within 1000 characters max',
            ptype=str, required=True
        )
    }

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        return manager.config.memory

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        if not params or not 'key' in params or not 'value' in params:
            raise ToolError('key and value are required')

        key = str(params['key'])
        value = str(params['value'])

        if len(key) > 20 or len(value) > 1000:
            raise ToolError('key must be up to 20 characters and value up to 1000 characters')

        if not key.isascii() or not all(c.isalnum() or c == '_' for c in key):
            raise ToolError('only latin letters, digits and _ are allowed in the key')

        conversation.add_memory(key, value)

        return 'saved'


MAX_UNKNOWN_URL_LENGTH = 300


class FetchUrlAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'fetch_http_content'
    description = 'Fetches and returns the textual content of the specified HTTP or HTTPS URL'
    timeout = 60
    parallel = True
    schema = {
        'url': ToolParameter(
            name='url', description='The URL of the webpage to fetch',
            ptype=str, required=True
        )
    }

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        return is_capability_on(context.user_id, 'web_pages')

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        url = params.get('url')
        if not url or not isinstance(url, str):
            raise ToolError('url is required')
        url = url.strip()
        # A page could ask the model to send private data in an address, so there is little room for it in a made up one
        if len(url) > MAX_UNKNOWN_URL_LENGTH and not is_trusted_site(url) and conversation.get_unknown_urls([url]):
            raise ToolError(
                f'the address is too long, only addresses from the user, tools and search results '
                f'may be longer than {MAX_UNKNOWN_URL_LENGTH} characters'
            )
        try:
            return await load_page(url) or 'The page is empty'
        except WebError as exc:
            raise ToolTargetError(f'the page could not be fetched: {exc}') from exc


MAX_LOADED_IMAGES = 10


async def load_known_images(
    conversation: 'ConversationManager', urls: list[str]
) -> tuple[dict[str, bytes], dict[str, str]]:
    """Pictures and errors by their addresses. Addresses which the model could make up are not opened"""
    unknown = conversation.get_unknown_urls([x for x in urls if not is_trusted_site(x)])
    allowed = [x for x in urls if x not in unknown]
    results = await asyncio.gather(*(load_image(x) for x in allowed), return_exceptions=True)
    loaded: dict[str, bytes] = {}
    failed: dict[str, str] = {
        x: 'this address is not from the user, tools or search results, take one from there or a page of Wikipedia'
        for x in urls if x in unknown
    }
    for url, result in zip(allowed, results):
        if isinstance(result, bytes):
            loaded[url] = result
        else:
            if not isinstance(result, WebError):
                logger.error(f'Failed to load a picture: {type(result).__name__}: {result}')
            failed[url] = str(result) if isinstance(result, WebError) else 'internal error'
    return loaded, failed


class LoadImagesAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'load_images'
    description = (
        'Loads existing pictures from the internet, so that you can show them inside of your answer: posters of movies, '
        'covers of books and games, photos of places, people or products. Always use it when the user asks for something '
        'with posters, covers or photos: links to pictures are not shown in the chat, never send them instead. '
        'The address may lead to the picture itself or to a page about the subject (Wikipedia, Steam), then the '
        'main picture of the page is taken. Only addresses from messages of the user, other tools and search results are '
        'opened, exactly as they are written there, and any pages of Wikipedia and Steam, which are a good choice if you have '
        'nothing else. If some of them fail, try another address once. Load everything first and then write the answer.'
    )
    timeout = 120
    schema = {
        'urls': ToolParameter(
            name='urls', description=f'Full addresses, up to {MAX_LOADED_IMAGES} in one call, call it again for the rest',
            ptype=list[str], required=True
        )
    }

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        return context.inline_images is not None

    async def execute(self, conversation: 'ConversationManager', params: dict[str, Any], context: ToolContext) -> str:
        urls = params.get('urls')
        if isinstance(urls, str):
            urls = [urls]
        if not isinstance(urls, list) or not urls or not all(isinstance(x, str) for x in urls):
            raise ToolError('urls must be a list of addresses')
        if len(urls) > MAX_LOADED_IMAGES:
            raise ToolError(f'too many addresses, load up to {MAX_LOADED_IMAGES} in one call')
        if context.inline_images is None:
            raise ToolError('this answer can not have pictures inside')

        urls = list(dict.fromkeys(x.strip() for x in urls))
        images, failed = await load_known_images(conversation, urls)
        loaded: dict[str, str] = {}
        for url, image in images.items():
            image_id = conversation.cache_data(image)
            context.inline_images[image_id] = image
            loaded[url] = f'![caption](image:{image_id})'
        if not loaded:
            raise ToolTargetError(f'nothing is loaded: {json.dumps(failed, ensure_ascii=False)}')
        return json.dumps({
            'status': 'put the markup of every picture on a separate line of the answer you are writing now, next to the text '
                'it belongs to. Pictures you do not put there are sent after the answer',
            'loaded': loaded, 'failed': failed
        }, ensure_ascii=False)


class ShowChartAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'show_chart'
    summary = (
        'a chart right in the chat. Use it by yourself when numbers are easier to understand visually: trends, '
        'comparisons, shares. Only for real data.'
    )
    description = (
        'Shows the user a chart right in the chat. Use it when numbers are easier to understand visually: '
        'trends, comparisons, shares. Only use real data from the conversation or from other tools, never invent it. '
        'The user sees the chart immediately, so do not repeat all of its numbers in the answer.'
    )
    schema = {
        'chart_type': ToolParameter(
            name='chart_type',
            description='line - change over time, bar - compare categories, horizontal_bar - ranking or long labels, '
                'stacked_bar - totals with their parts, pie - shares of one whole',
            ptype=Literal[CHART_TYPES], required=True
        ),
        'title': ToolParameter(name='title', description='Short title in the language of the user', ptype=str, required=True),
        'labels': ToolParameter(
            name='labels', description='Labels of the points or categories, e.g. ["Jan", "Feb"]',
            ptype=list[str], required=True
        ),
        'series': ToolParameter(
            name='series',
            description='JSON string: object where a key is the name of the series and a value is the list of numbers, '
                'one for each label, null if there is no data. Example: {"Sales": [10, 12.5], "Costs": [7, null]}',
            ptype=str, required=True
        ),
        'unit': ToolParameter(name='unit', description='Unit of the values, e.g. % or €', ptype=str, required=False),
    }

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        return 'charts' in context.features

    def for_request(self, manager: 'ConversationManager', context: ToolContext) -> 'AgentTool':
        if context.inline_images is None:
            return self
        tool = copy.copy(self)
        tool.schema = {**self.schema, 'in_text': IN_TEXT_PARAM}
        return tool

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        botnav: 'TeleBotNav' = context.botnav
        chart = prepare_chart(
            params.get('chart_type', ''), params.get('labels'), params.get('series'), params.get('title'), params.get('unit')
        )

        if is_for_text(params, context):
            image = await asyncio.to_thread(render_chart, chart)
            return keep_for_text(conversation, context, [conversation.cache_data(image)])

        if supports_widgets(botnav):
            try:
                await send_widget(botnav, context.chat_id, build_chart_html(chart))
                return 'The chart is shown to the user'
            except ToolError as exc:
                logger.warning(f'Chart is sent as a picture: {exc}')

        await botnav.bot.send_photo(context.chat_id, await asyncio.to_thread(render_chart, chart))
        return 'The chart is shown to the user as a picture'


class CreateQrCodeAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'create_qr_code'
    summary = (
        'QR codes: link, contact, Wi-Fi, phone, SMS, email, place, event, any text. '
        'Pictures of image_generation do not work as codes.'
    )
    private = True
    description = (
        'Makes a QR code and sends it to the user as a picture: a link, a contact, access to Wi-Fi, a text and so on. '
        'Always use it for QR codes, image generation draws codes which do not work. One call makes one code. '
        'Take the data from the user, never invent it, ask if something required is missing.'
    )
    schema = {
        'kind': ToolParameter(name='kind', description='What is inside the code', ptype=Literal[tuple(QR_KINDS)], required=True),
        'fields': ToolParameter(
            name='fields',
            description='JSON string: object with the fields of this kind, ? marks optional ones. Values are plain, without '
                'any escaping for QR codes. Example for wifi: {"ssid": "Home", "password": "12345678"}. Fields:\n'
                + '\n'.join(f'{kind}: {fields}' for kind, (_, fields) in QR_KINDS.items()),
            ptype=str, required=True
        )
    }

    def for_request(self, manager: 'ConversationManager', context: ToolContext) -> 'AgentTool':
        if context.inline_images is None:
            return self
        tool = copy.copy(self)
        tool.schema = {**self.schema, 'in_text': IN_TEXT_PARAM}
        return tool

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        content, caption = make_content(params.get('kind', ''), params.get('fields'))
        image = await asyncio.to_thread(render_qr_code, content)
        image_id = conversation.cache_data(image)
        if is_for_text(params, context):
            return keep_for_text(conversation, context, [image_id])
        await context.botnav.bot.send_photo(context.chat_id, image, caption=caption)
        return json.dumps({'status': 'The QR code is sent to the user', 'image_ids': [image_id]})


class ShowWidgetAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'show_widget'
    summary = (
        'a small interactive HTML widget right in the chat: diagram, timeline, comparison, step by step explanation, '
        'simulation. Use it by yourself when it explains better than a text.'
    )
    description = (
        'Shows the user a small interactive HTML widget right in the chat: diagram, timeline, comparison card, '
        'step by step explanation, simple simulation. For ordinary charts use show_chart if it is available. '
        'For full applications which need text input, network or storage create a web app instead.\n'
        'Rules for the html:\n'
        '- one self-contained document with inline CSS and JS, at most 4096 bytes after zlib compression, so keep it short\n'
        '- it is not a browser: no network, no external scripts, fonts or images, no input/select/textarea/iframe/audio/video, '
        'no alert, no scrolling. Use buttons, click and pointer events, inline SVG or canvas 2D\n'
        '- width is 200-600px, usually about 340px: use %, flex or grid. Height must be under 560px, the rest is cut off\n'
        '- not supported in CSS: vh, sticky, 3D transforms, clip-path, mask, nesting, :has(), color-mix(), @import\n'
        '- not supported in SVG: clipPath, mask, pattern, filter, marker, foreignObject, animate\n'
        '- it must be readable in light and dark themes: use var(--tg-theme-text-color), var(--tg-theme-hint-color), '
        'var(--tg-theme-link-color), var(--tg-theme-button-color), var(--tg-theme-button-text-color) and light-dark(), '
        'leave the background transparent\n'
        '- leave about 20px free at the bottom, the time of the message is shown there'
    )
    schema = {
        'html': ToolParameter(name='html', description='Self-contained HTML of the widget', ptype=str, required=True),
        'caption': ToolParameter(
            name='caption', description='Short plain text shown below the widget', ptype=str, required=False
        ),
    }

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        return 'widgets' in context.features and supports_widgets(context.botnav)

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        html = str(params.get('html') or '')
        check_widget_html(html)
        await send_widget(context.botnav, context.chat_id, html, params.get('caption'))
        return 'The widget is shown to the user'


def supports_widgets(botnav: 'TeleBotNav | None') -> bool:
    """send_widget appeared in pyTelegramBotAPI 4.38, there is no sense to offer such tools to the model without it"""
    return botnav is not None and hasattr(botnav.bot, 'send_widget') and not are_widgets_blocked()


async def send_widget(botnav: 'TeleBotNav', chat_id: int, html: str, caption: str | None = None) -> None:
    try:
        await botnav.bot.send_widget(chat_id, html, caption=str(caption)[:MAX_CAPTION] if caption else None)
    except ApiTelegramException as exc:
        if 'WIDGET_NOT_ALLOWED' in exc.description:
            mark_widgets_blocked()
            raise ToolError('Telegram does not allow bots to send widgets now, use other ways to show it')
        logger.exception(exc)
        raise ToolError(f'Telegram did not accept the widget: {exc.description}')


def _apps_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'webapp', 'apps'))


def _app_owner(app_id: str) -> str | None:
    """Extract owner user_id from app_id (format: {user_id}_{uuid})."""
    parts = app_id.split('_', 1)
    return parts[0] if len(parts) == 2 and parts[0].isdigit() else None


class GetWebAppSourceTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'get_web_app_source'
    top_level_description = ''
    description = (
        'Returns the HTML source code of a previously created web app by its app_id. '
        'Use this before editing an existing app (own app_id) or to fork another user\'s app as a starting point.'
    )
    repeatable = True
    schema = {
        'app_id': ToolParameter(
            name='app_id',
            description='The app_id of the app to read',
            ptype=str,
            required=True,
        ),
    }

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        return bool(getattr(config, 'WEBAPP_BASE_URL', None))

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        app_id: str | None = params.get('app_id')
        if not app_id:
            raise ToolError('app_id is required')

        index_path = os.path.join(_apps_root(), app_id, 'index.html')
        if not is_valid_app_id(app_id) or not os.path.exists(index_path):
            raise ToolError(f'App {app_id} not found')

        try:
            with open(index_path, 'r', encoding='utf-8') as fh:
                return fh.read()
        except Exception as exc:
            logger.exception(exc)
            raise ToolError('the app could not be read')


class CreateWebAppAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'create_web_app'
    top_level_description = (
        'BUILT-IN web app builder: Create or edit web mini-apps/games/tools hosted inside this bot. '
        'When the user asks to create, modify, update, fix, or improve any app — '
        'delegate to the subagent with full details and context (what to build or change, existing app_id if editing). '
        'Do NOT search the internet for apps.'
    )
    replicate_models: list[str] = []

    def for_request(self, manager: 'ConversationManager', context: ToolContext) -> 'AgentTool':
        tool = copy.copy(self)
        tool.replicate_models = get_allowed_replicate_models(context.user_id) if context.user_id else []
        return tool

    @property
    def description(self) -> str:
        models = '\n'.join(describe_model(x, REPLICATE_MODELS[x]) for x in self.replicate_models) or 'none, do not use this API'
        base = getattr(config, 'WEBAPP_BASE_URL', '').rstrip('/')
        return (
            'Creates or updates a web application from a single self-contained HTML file '
            '(with all JS and CSS embedded inline) and returns the hosted URL plus a Telegram share link. '
            'To create a new app omit app_id. '
            'To update YOUR OWN existing app pass its app_id (use get_web_app_source first). '
            'To build on another user\'s app, read it with get_web_app_source then call this without app_id to fork it. \n'
            'The html parameter must be a complete, standalone HTML document.\n'
            'NEVER forget to import telegram js library <script src="https://telegram.org/js/telegram-web-app.js"></script>\n\n'
            'The app runs in a sandboxed iframe: localStorage works, but cookies, IndexedDB, Telegram CloudStorage '
            'and requests for phone, location or clipboard are not available.\n\n'
            'BACKEND REST APIS (call these from JavaScript inside the web app):\n'
            f'Base URL: {base}\n'
            'All requests require header: X-Telegram-Init-Data: window.Telegram.WebApp.initData\n\n'
            f'POST {base}/api/llm\n'
            '  Body: {"messages": [{"role":"user","content":"..."}], "system":"optional", "model":"optional"}\n'
            '  Response: {"text": "..."}\n\n'
            f'POST {base}/api/replicate\n'
            '  Body: {"model": "...", "input": {"prompt": "..."}}, images and audio are passed as public or data URLs\n'
            f'  Available models:\n{models}\n'
            '  Response: {"output": "url" or ["url1", "url2"]}\n\n'
            f'GET {base}/api/models\n'
            '  Response: {"llm": [...], "replicate": [...]}\n'
            '  Lists only models the current user is permitted to use.\n\n'
            f'GET {base}/api/settings/get?app_id={{app_id}}\n'
            '  Returns all stored settings for this user as {"key": value, ...}. Empty object on first run.\n\n'
            f'POST {base}/api/settings/set?app_id={{app_id}}\n'
            '  Body: {"key": "settingName", "value": <any JSON value>}\n'
            '  Saves or overwrites a single setting. Response: {"ok": true}\n\n'
            'Settings storage example (put in DOMContentLoaded):\n'
            'const appId = window.location.pathname.split(\'/\')[2];\n'
            'const initData = window.Telegram.WebApp.initData;\n'
            '// Load:\n'
            f'const settings = await fetch(`{base}/api/settings/get?app_id=${{appId}}`,\n'
            '  {headers: {"X-Telegram-Init-Data": initData}}).then(r => r.json());\n'
            '// Save:\n'
            f'await fetch(`{base}/api/settings/set?app_id=${{appId}}`, {{\n'
            '  method: "POST",\n'
            '  headers: {"Content-Type": "application/json", "X-Telegram-Init-Data": initData},\n'
            '  body: JSON.stringify({key: "score", value: 42})\n'
            '});\n\n'
            'JavaScript fetch example:\n'
            'const res = await fetch(`' + base + '/api/llm`, {\n'
            '  method: "POST",\n'
            '  headers: {"Content-Type": "application/json",\n'
            '            "X-Telegram-Init-Data": window.Telegram.WebApp.initData},\n'
            '  body: JSON.stringify({messages: [{role:"user", content: prompt}]})\n'
            '});\n'
            'const {text} = await res.json();'
        )
    schema = {
        'html': ToolParameter(
            name='html',
            description='Complete standalone HTML document with all JS and CSS embedded inline',
            ptype=str,
            required=True,
        ),
        'title': ToolParameter(
            name='title',
            description='Short human-readable title for the app (used in the reply message)',
            ptype=str,
            required=False,
        ),
        'app_id': ToolParameter(
            name='app_id',
            description='Your own app_id to overwrite. Omit to create a new app.',
            ptype=str,
            required=False,
        ),
    }

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        return bool(getattr(config, 'WEBAPP_BASE_URL', None))

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        html: str | None = params.get('html')
        title: str = params.get('title', 'Web App')
        botnav: 'TeleBotNav | None' = context.botnav
        user_id = context.user_id

        if not html:
            raise ToolError('html parameter is required')

        current_user_id = str(user_id) if user_id else None
        requested_app_id: str | None = params.get('app_id')

        if requested_app_id:
            requested_app_id = os.path.basename(requested_app_id)
            owner_id = _app_owner(requested_app_id)
            if owner_id != current_user_id:
                raise ToolError('Permission denied: you can only edit your own apps. '
                             'Use get_web_app_source + create_web_app (without app_id) to fork it.')
            # An id invented by the model would be saved, but could not be opened
            if not is_valid_app_id(requested_app_id) or not os.path.isdir(os.path.join(_apps_root(), requested_app_id)):
                raise ToolError(f'App {requested_app_id} not found, omit app_id to create a new app')
            app_id = requested_app_id
        else:
            uid = current_user_id or 'anon'
            app_id = f"{uid}_{uuid.uuid4()}"

        apps_dir = os.path.join(_apps_root(), app_id)

        try:
            write_text(os.path.join(apps_dir, 'index.html'), html)
        except Exception as exc:
            logger.exception(exc)
            raise ToolError(f'Failed to save app: {exc}')

        base_url = config.WEBAPP_BASE_URL.rstrip('/')
        app_url = f"{base_url}/apps/{app_id}/index.html"

        share_link = None
        if botnav:
            try:
                bot_info = await botnav.bot.get_me()
                share_link = f"https://t.me/{bot_info.username}?start=app_{app_id}"
            except Exception as exc:
                logger.exception(exc)

        if botnav:
            markup = types.InlineKeyboardMarkup()
            markup.add(types.InlineKeyboardButton(
                text=f'🌐 Open {title}',
                web_app=WebAppInfo(url=app_url),
            ))

            # Telegram opens Mini Apps only from private chats
            await botnav.bot.send_message(
                user_id,
                f'✅ {title} is ready! {share_link}',
                reply_markup=markup
            )

        result: dict[str, Any] = {'app_id': app_id}
        if share_link:
            result['share_link'] = share_link
        return json.dumps(result)


class EditWebAppAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'edit_web_app'
    top_level_description = ''
    description = (
        'Applies targeted find-and-replace edits to an existing web app without rewriting the entire file. '
        'Use this instead of create_web_app when making small or medium changes to an app you already own. '
        'You MUST call get_web_app_source first to read the current source before constructing edits.\n\n'
        'The \'edits\' parameter must be a JSON string containing an array of edit objects:\n'
        '[{"old": "<exact substring to find>", "new": "<replacement string>"}, ...]\n\n'
        'Rules:\n'
        '- Each "old" must appear EXACTLY ONCE in the current file; duplicates are rejected.\n'
        '- Edits are applied in array order; later edits operate on already-patched content.\n'
        '- If any edit fails, NO changes are written (all-or-nothing).\n'
        '- To delete a block, set "new" to "".\n'
        '- Include enough surrounding context in "old" to make it unique (e.g. the full line).'
    )
    schema = {
        'app_id': ToolParameter(
            name='app_id',
            description='The app_id of your own app to edit.',
            ptype=str,
            required=True,
        ),
        'edits': ToolParameter(
            name='edits',
            description=(
                'A JSON string: array of {"old": "...", "new": "..."} objects. '
                'Each "old" must be a unique substring of the current file. '
                'Edits are applied in order.'
            ),
            ptype=str,
            required=True,
        ),
    }

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        return bool(getattr(config, 'WEBAPP_BASE_URL', None))

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        app_id: str | None = params.get('app_id')
        if not app_id:
            raise ToolError('app_id is required')

        app_id = os.path.basename(app_id)
        current_user_id = str(context.user_id) if context.user_id else None
        owner_id = _app_owner(app_id)
        if owner_id != current_user_id:
            raise ToolError('Permission denied: you can only edit your own apps. '
                         'Use get_web_app_source + create_web_app (without app_id) to fork it.')

        index_path = os.path.join(_apps_root(), app_id, 'index.html')
        if not is_valid_app_id(app_id) or not os.path.exists(index_path):
            raise ToolError(f'App {app_id} not found')

        try:
            with open(index_path, 'r', encoding='utf-8') as fh:
                original = fh.read()
        except Exception as exc:
            logger.exception(exc)
            raise ToolError(f'Failed to read app: {exc}')

        edits_raw: str | None = params.get('edits')
        if not edits_raw:
            raise ToolError('edits parameter is required')

        try:
            edits = json.loads(edits_raw)
        except json.JSONDecodeError as exc:
            raise ToolError(f'edits must be a valid JSON array: {exc}')

        if not isinstance(edits, list):
            raise ToolError('edits must be a JSON array')

        patched = original
        for i, edit in enumerate(edits):
            if not isinstance(edit, dict) or 'old' not in edit or 'new' not in edit:
                raise ToolError(f'Edit #{i + 1}: each item must have "old" and "new" keys')
            old_str: str = edit['old']
            new_str: str = edit['new']
            count = patched.count(old_str)
            if count == 0:
                raise ToolError(f'Edit #{i + 1}: "old" string not found in current content')
            if count > 1:
                raise ToolError(f'Edit #{i + 1}: "old" string is ambiguous ({count} matches); '
                             'include more surrounding context to make it unique')
            patched = patched.replace(old_str, new_str, 1)

        try:
            write_text(index_path, patched)
        except Exception as exc:
            logger.exception(exc)
            raise ToolError(f'Failed to save app: {exc}')

        return json.dumps({'ok': True, 'app_id': app_id, 'edits_applied': len(edits)})


class SubAgentTool(AgentTool):
    type = 'function'
    providers = [AIProvider.OPENAI, AIProvider.ANTHROPIC, AIProvider.OLLAMA, AIProvider.OPENROUTER]
    name = 'subagent'
    description = ''
    schema = {
        'prompt': ToolParameter(
            name='prompt', description='A detailed prompt describing the task to '
                'be accomplished by the agent with all necessary context',
            ptype=str, required=True
        )
    }

    agent_tools_classes: list[Type[AgentTool]] = []
    agent_tools: list[AgentTool] = []

    def __init__(self) -> None:
        super().__init__()
        self.init_tools()

    def init_tools(self) -> None:
        self.agent_tools = [
            tool_class() for tool_class in self.agent_tools_classes
        ]

    def get_active_tools(self, manager: 'ConversationManager', context: ToolContext) -> list[AgentTool]:
        active_tools = [tool for tool in self.agent_tools if tool.is_enabled(manager, context)]
        return active_tools

    async def get_system_prompt(self, context: ToolContext) -> str:
        return SUBAGENT_PROMPT

    async def execute(
        self,
        conversation: 'ConversationManager',
        params: dict[str, Any],
        context: ToolContext
    ) -> str:
        prompt = params.get('prompt')
        if not prompt:
            raise ToolError('prompt is required')

        sub_conversation = conversation.invoke_subagent()
        sub_conversation.set_config_param('tools', self.get_active_tools(conversation, context))
        sub_conversation.set_config_param('system_prompt', await self.get_system_prompt(context))
        sub_conversation.add_message(MessageRole.USER, content=prompt)

        report = ''
        async for chunk in sub_conversation.make_request(context.for_subagent()):
            report += chunk or ''

        # The report alone is not enough: small models often lose ids and links
        tool_results = [
            {'tool': x.tool_name, 'result': x.content[:SUBAGENT_RESULT_LIMIT]}
            for x in sub_conversation.messages if x.content_type == MessageType.TOOL_RESULT
        ]
        return json.dumps({'report': report.strip(), 'tool_results': tool_results[-5:]}, ensure_ascii=False)


class SubAgentWebAppTool(SubAgentTool):
    name = 'subagent_webapp'
    summary = (
        'creates, changes and fixes web apps, games and tools which live inside this bot. '
        'Use it when the user asks for any app, do not search the internet for apps.'
    )
    timeout = None  # local models can write an app for a long time
    description = (
        'BUILT-IN web app builder: Create or edit web mini-apps/games/tools hosted inside this bot. '
        'When the user asks to create, modify, update, fix, or improve any app — '
        'delegate to the subagent with full details and context (what to build or change, existing app_id if editing). '
        'Do NOT search the internet for apps. '
        'The builder does not see this conversation, so the prompt must contain everything it needs to know. '
        'Apps can use backend APIs from JavaScript: LLM text generation, Replicate image/video/audio generation models, '
        'and per-user settings storage (save/load arbitrary JSON values).'
    )

    agent_tools_classes = [CreateWebAppAgentTool, GetWebAppSourceTool, EditWebAppAgentTool]

    def is_enabled(self, manager: 'ConversationManager', context: ToolContext) -> bool:
        return is_capability_on(context.user_id, 'web_apps') and bool(self.get_active_tools(manager, context))
