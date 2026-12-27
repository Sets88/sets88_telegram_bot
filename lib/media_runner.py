"""The only way to run paid media models: for the menu, tools of LLM and web apps

It checks permissions and the input, counts the runs of the user, limits how many of them go at once, and cancels what is not
needed anymore. Calls use the same threads and cancellation through lib/voice_api.py, their expenses are limited by time.
"""
import asyncio
import os
from contextlib import asynccontextmanager
from io import BytesIO
from typing import TYPE_CHECKING, Any, AsyncGenerator
from urllib.parse import urlparse

import aiohttp
import httpx
import openai
from replicate.exceptions import ModelError, ReplicateError
from replicate.helpers import FileOutput
from telebot.asyncio_helper import ApiTelegramException
from telebot.util import smart_split

from lib import media_usage, public_files, replicate_client, speech_models
from lib.audio import get_audio_format
from lib.media_models import (
    REPLICATE_MODELS, InputError, get_allowed_replicate_models, get_await_action_type, get_media_kind, prepare_input
)
from lib.media_usage import MediaLimitError
from lib.speech_models import SPEECH_MODELS, SpeechServiceError, get_speech_models, get_transcription_models
from lib.threads import MEDIA_THREADS, QueueFull, UserSlots, run_stoppable
from logger import logger

if TYPE_CHECKING:
    import threading

    from telebot_nav import TeleBotNav


RUN_TIMEOUT = 1400  # seconds, a long video takes many minutes
MAX_USER_RUNS = 3
MAX_USER_QUEUE = 10

_slots = UserSlots(MAX_USER_RUNS, MAX_USER_QUEUE)


def get_media_model(model_name: str) -> dict[str, Any]:
    return SPEECH_MODELS.get(model_name) or REPLICATE_MODELS[model_name]


def get_allowed_models(user_id: int) -> list[str]:
    return list(dict.fromkeys([
        *get_allowed_replicate_models(user_id), *get_speech_models(user_id), *get_transcription_models(user_id)
    ]))


def _is_free(exc: Exception) -> bool:
    """The service has refused the request or has never got it. After a timeout the work may go on, so it counts"""
    if isinstance(exc, openai.APIConnectionError):
        exc = exc.__cause__
    return isinstance(exc, (
        InputError, ModelError, ReplicateError, SpeechServiceError, openai.APIStatusError, httpx.ConnectError, httpx.ConnectTimeout
    ))


@asynccontextmanager
async def paid_run(user_id: int, kind: str) -> AsyncGenerator[None, None]:
    """Limits of the user"""
    try:
        async with _slots.take(user_id):
            media_usage.reserve(user_id, kind)
            try:
                yield
            except Exception as exc:
                if _is_free(exc):
                    media_usage.refund(user_id, kind)
                raise
    except QueueFull:
        raise MediaLimitError('Too many files are being made for you at once, wait for them first') from None


def _publish_files(model: dict[str, Any], data: dict[str, Any]) -> list[str]:
    """Some models take only links"""
    links: list[str] = []
    for name, param in model.get('available_params', {}).items():
        file = data.get(name)
        if param.get('public_url') and isinstance(file, BytesIO):
            if not public_files.is_available():
                raise InputError('The bot has no public address to pass the file, use a direct link to mp3 or wav instead')
            content = file.getvalue()
            data[name] = public_files.publish(content, get_audio_format(content) or 'mp3')
            links.append(data[name])
    return links


def _execute(model_name: str, data: dict[str, Any], stop: 'threading.Event') -> Any:
    if model_name in SPEECH_MODELS:
        result = speech_models.execute(model_name, data, stop)
    else:
        result = replicate_client.replicate_execute(REPLICATE_MODELS[model_name]['replicate_id'], data, stop)
    # A text may come in parts
    return ''.join(result or []).strip() if get_media_model(model_name)['output_type'] == 'text' else result


async def run(user_id: int, model_name: str, input_data: dict[str, Any]) -> Any:
    """Text, or one or several files. A cancellation stops the model too"""
    if model_name not in get_allowed_models(user_id):
        raise InputError(f'Model {model_name} is not available')
    model = get_media_model(model_name)
    data = prepare_input(model, input_data)
    links = _publish_files(model, data)
    try:
        async with paid_run(user_id, get_media_kind(model)):
            return await run_stoppable(MEDIA_THREADS, RUN_TIMEOUT, _execute, model_name, data)
    finally:
        for link in links:
            public_files.unpublish(link)


async def download_file(url: str) -> BytesIO:
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            if resp.status != 200:
                raise Exception('Could not download file')

            file = BytesIO(await resp.read())
            file.name = os.path.basename(urlparse(url).path)
            return file


async def send_result(botnav: 'TeleBotNav', chat_id: int, output_type: str, item: Any) -> None:
    """The result is already paid for, so the user gets at least a link to it"""
    url = item.url if isinstance(item, FileOutput) else str(item)
    is_link = url.startswith('http')

    try:
        # Telegram downloads small files by itself, other types are sent this way only as gif, pdf and zip
        if output_type in ('photo', 'video') and is_link:
            send = botnav.bot.send_photo if output_type == 'photo' else botnav.bot.send_video
            try:
                await botnav.await_coro_sending_action(chat_id, send(chat_id, url), f'upload_{output_type}')
                return
            except ApiTelegramException as exc:
                logger.warning(f'Telegram did not accept the link to the result: {exc.description}')

        if is_link:
            file = await botnav.await_coro_sending_action(chat_id, download_file(url), 'upload_document')
        else:
            file = BytesIO(await asyncio.to_thread(item.read))
            file.name = getattr(item, 'name', 'result')

        send = {'video': botnav.bot.send_video, 'audio': botnav.bot.send_audio}.get(output_type, botnav.bot.send_document)
        await botnav.await_coro_sending_action(chat_id, send(chat_id, file, timeout=300), 'upload_document')
    except Exception as exc:
        if not is_link:
            raise
        logger.exception(exc)
        await botnav.bot.send_message(chat_id, f'The result is ready, but it could not be sent. Download it soon: {url}')


async def deliver(botnav: 'TeleBotNav', chat_id: int, model_name: str, input_data: dict[str, Any], result: Any) -> None:
    output_type = get_media_model(model_name)['output_type']
    if output_type == 'text':
        for part in smart_split(result or 'The model returned no text'):
            await botnav.bot.send_message(chat_id, part)
        return
    if output_type == 'photo' and input_data.get('transparent_background'):
        output_type = 'file'  # photos in Telegram have no transparency
    for item in result if isinstance(result, list) else [result]:
        await send_result(botnav, chat_id, output_type, item)


async def run_with_status(
    botnav: 'TeleBotNav', chat_id: int, user_id: int, model_name: str, input_data: dict[str, Any]
) -> Any:
    """The chat shows that something is being made"""
    return await botnav.await_coro_sending_action(
        chat_id, run(user_id, model_name, input_data), get_await_action_type(get_media_model(model_name))
    )
