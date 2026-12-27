import os
import asyncio
import functools
import tempfile
import threading
from datetime import datetime
from uuid import uuid4

import yt_dlp
from yt_dlp.downloader.external import FFmpegFD
from telebot.types import Message
import shutil

from telebot_nav import TeleBotNav
from logger import logger
from lib.net_guard import public_addresses_only
from lib.threads import DOWNLOAD_THREADS, QueueFull, UserSlots, run_stoppable
import config


VIDEO_TMP_DIR = '/tmp'
MAX_FILE_SIZE = 49 * 1024 * 1024
DOWNLOAD_TIMEOUT = 30 * 60
SOCKET_TIMEOUT = 30
MAX_USER_DOWNLOADS = 1
MAX_USER_QUEUE = 5

_slots = UserSlots(MAX_USER_DOWNLOADS, MAX_USER_QUEUE)


def _refuse_ffmpeg_download(self, *args, **kwargs):
    raise yt_dlp.utils.DownloadError('Live streams are not supported')


# ffmpeg makes requests from its own process, where internal addresses can't be blocked
FFmpegFD._call_downloader = _refuse_ffmpeg_download


def download_file(url: str, options: dict, directory: str, stop: threading.Event) -> str:
    """Blocks. When `stop` is set, the directory is not needed to anyone, so it is deleted here"""
    def check(_: dict) -> None:
        if stop.is_set():
            raise yt_dlp.utils.DownloadCancelled('The download is not needed anymore')

    params = {
        'format': options['format'], 'progress_hooks': [check], 'postprocessor_hooks': [check],
        'socket_timeout': SOCKET_TIMEOUT,
        # The name becomes a part of the public link to a big file
        'outtmpl': {'default': os.path.join(directory, f'video_downloaded_{uuid4().hex}.%(ext)s')}
    }
    try:
        with public_addresses_only(), yt_dlp.YoutubeDL(params) as ydl:
            ydl.download([url])
        return os.path.join(directory, os.listdir(directory)[0])
    finally:
        if stop.is_set():
            shutil.rmtree(directory, ignore_errors=True)


async def yt_set_format(format: str, botnav: TeleBotNav, message: Message) -> None:
    message.state_data['options']['format'] = format
    await botnav.bot.send_message(message.chat.id, f'Format set to {format}')


async def yt_format(botnav: TeleBotNav, message: Message) -> None:
    await botnav.print_buttons(
        message.chat.id,
        {
            'Audio+Video': functools.partial(yt_set_format, 'mp4/bestaudio/best'),
            'Audio Only': functools.partial(yt_set_format, 'm4a[vcodec=none]'),
        },
        'Select format:',
        message_to_rewrite=message,
        row_width=2
    )


def make_file_available_by_url(filename: str) -> str:
    dt_dir = datetime.now().strftime('%Y-%m-%d')

    os.makedirs(os.path.join(config.YT_DL_DIR, dt_dir), exist_ok=True)

    shutil.copy(
        filename,
        os.path.join(
            config.YT_DL_DIR,
            dt_dir,
            os.path.basename(filename)
        )
    )

    url = f'{config.YT_DL_URL}/{dt_dir}/{os.path.basename(filename)}'
    return url


async def send_file(botnav: TeleBotNav, chat_id: int, filename: str) -> None:
    ext = os.path.splitext(filename)[-1].strip('.')
    if os.stat(filename).st_size > MAX_FILE_SIZE:
        if not config.YT_DL_DIR:
            await botnav.bot.send_message(chat_id, "File too big, try again later")
            return

        url = await asyncio.to_thread(make_file_available_by_url, filename)
        await botnav.bot.send_message(chat_id, f"File too big, download it from {url}")
        return

    with open(filename, 'rb') as file:
        if ext == 'm4a':
            await botnav.await_coro_sending_action(chat_id, botnav.bot.send_audio(chat_id, file), 'upload_audio')
        elif ext == 'mp4':
            await botnav.await_coro_sending_action(
                chat_id, botnav.bot.send_video(chat_id, file, supports_streaming=True), 'upload_video'
            )
        else:
            await botnav.await_coro_sending_action(
                chat_id, botnav.bot.send_document(chat_id, file, timeout=120), 'upload_document'
            )


async def youtube_dl_message_handler(botnav: TeleBotNav, message: Message) -> None:
    if message.content_type != 'text':
        return

    chat_id = message.chat.id
    try:
        async with _slots.take(botnav.get_user(message).id):
            directory = tempfile.mkdtemp(prefix='video_', dir=VIDEO_TMP_DIR)
            try:
                filename = await botnav.await_coro_sending_action(
                    chat_id,
                    run_stoppable(
                        DOWNLOAD_THREADS, DOWNLOAD_TIMEOUT, download_file, message.text, message.state_data['options'], directory
                    ),
                    'upload_video'
                )
                await send_file(botnav, chat_id, filename)
            finally:
                shutil.rmtree(directory, ignore_errors=True)
    except QueueFull:
        await botnav.bot.send_message(chat_id, 'Too many links at once, wait for the previous ones')
    except TimeoutError:
        await botnav.bot.send_message(chat_id, 'The download takes too long, it is stopped')
    except Exception as exc:
        await botnav.bot.send_message(chat_id, "Something went wrong, try again later")
        logger.exception(exc)


async def start_youtube_dl(botnav: TeleBotNav, message: Message) -> None:
    await botnav.print_buttons(
        message.chat.id,
        {
            'Format': yt_format,
        },
        'For configurations purpose:',
        row_width=2
    )

    message.state_data['options'] = {
        'format': 'mp4/bestaudio/best'
    }

    await botnav.bot.send_message(message.chat.id, 'Welcome to Youtube download, send me links to download!')
    botnav.set_default_handler(message, youtube_dl_message_handler)
    botnav.clean_next_handler(message)
