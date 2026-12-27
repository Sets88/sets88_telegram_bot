"""Audio files sent by the user as an input of media models"""
import asyncio
import base64
import struct
import subprocess
from io import BytesIO
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import urlparse

import audioop

from logger import logger


MAX_TELEGRAM_FILE = 20 * 1024 * 1024  # bots can not download more
# Recordings for LLM have a constant bitrate, so their size limits the duration too: OpenAI accepts up to 20 minutes
LLM_AUDIO_BITRATE = 64000
MAX_LLM_AUDIO_SIZE = 20 * 60 * LLM_AUDIO_BITRATE // 8


class AudioError(Exception):
    """The text is shown to the user"""


def get_audio_format(data: bytes) -> str | None:
    """Only formats which are accepted by the models"""
    if data[:4] == b'RIFF' and data[8:12] == b'WAVE':
        return 'wav'
    # AAC has the same sync word, but its layer is always zero
    if data[:3] == b'ID3' or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0 and data[1] & 0x06):
        return 'mp3'
    return None


def _convert(data: bytes, options: tuple[str, ...]) -> bytes:
    # The index of mp4 may be at its end, so ffmpeg can't read it from a pipe
    with NamedTemporaryFile() as file:
        file.write(data)
        file.flush()
        return subprocess.run(
            ['ffmpeg', '-v', 'error', '-i', file.name, '-vn', *options, 'pipe:1'],
            stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=120
        ).stdout


def convert_to_mp3(data: bytes, options: tuple[str, ...] = ('-b:a', '192k')) -> bytes:
    return _convert(data, (*options, '-f', 'mp3'))


def _read_wav(data: bytes) -> tuple[bytes, int, int, int] | None:
    """Sound, bytes in a sample, channels and rate. The sizes in the header may be wrong if the file was made on the fly"""
    params = None
    position = 12
    while position + 8 <= len(data):
        name, size = struct.unpack_from('<4sI', data, position)
        position += 8
        if name == b'fmt ' and size >= 16:
            kind, channels, rate, _, _, bits = struct.unpack_from('<HHIIHH', data, position)
            # 0xFFFE is an extended header, the real format is inside of it
            if kind == 0xFFFE and size >= 26:
                kind = struct.unpack_from('<H', data, position + 24)[0]
            if kind != 1 or bits not in (16, 24, 32) or channels not in (1, 2):
                return None
            params = bits // 8, channels, rate
        elif name == b'data':
            if not params:
                return None
            end = position + size if size else len(data)
            sound = data[position:end]
            frame = params[0] * params[1]
            return sound[:len(sound) // frame * frame], *params
        position += size + size % 2
    return None


def convert_to_pcm(data: bytes, rate: int) -> bytes:
    """Mono PCM16 without a header. ffmpeg is used only when it is not a usual wav"""
    try:
        wav = _read_wav(data) if get_audio_format(data) == 'wav' else None
    except struct.error:
        wav = None
    if not wav:
        logger.info(f'The sound is converted with ffmpeg, it starts with {data[:48]!r}')
        return _convert(data, ('-ac', '1', '-ar', str(rate), '-f', 's16le'))
    sound, width, channels, source_rate = wav
    if width != 2:
        sound = audioop.lin2lin(sound, width, 2)
    if channels == 2:
        sound = audioop.tomono(sound, 2, .5, .5)
    if source_rate != rate:
        sound = audioop.ratecv(sound, 2, 1, source_rate, rate, None)[0]
    return sound


async def make_llm_audio(data: bytes) -> str | None:
    """Compact copy of the recording as a data URL, None if it is too long for LLM"""
    try:
        mp3 = await asyncio.to_thread(convert_to_mp3, data, ('-ac', '1', '-b:a', str(LLM_AUDIO_BITRATE)))
    except Exception as exc:
        logger.warning(f'Failed to convert audio: {type(exc).__name__}')
        raise AudioError('Could not read the audio file, try to send it as mp3') from exc
    if len(mp3) > MAX_LLM_AUDIO_SIZE:
        return None
    return 'data:audio/mpeg;base64,' + base64.b64encode(mp3).decode()


def make_audio_file(data: bytes) -> BytesIO:
    file = BytesIO(data)
    file.name = f'audio.{get_audio_format(data) or "mp3"}'
    return file


def is_audio_url(value: Any) -> bool:
    """The file is downloaded by the model, not by the bot"""
    if not isinstance(value, str) or any(x.isspace() for x in value):
        return False
    try:
        url = urlparse(value)
        return url.scheme in ('http', 'https') and bool(url.hostname)
    except ValueError:
        return False


def get_audio(source: Any) -> Any | None:
    """Audio, voice message or a document with audio"""
    for name in ('audio', 'voice'):
        if getattr(source, name, None):
            return getattr(source, name)
    document = getattr(source, 'document', None)
    if document and (document.mime_type or '').startswith('audio/'):
        return document
    return None


def get_audio_title(media: Any) -> str:
    title = ' - '.join(x for x in (getattr(media, 'performer', None), getattr(media, 'title', None)) if x)
    return (title or getattr(media, 'file_name', None) or 'voice message')[:200]


async def load_audio(bot: Any, media: Any) -> bytes:
    """Download audio from Telegram as mp3 or wav"""
    if (media.file_size or 0) > MAX_TELEGRAM_FILE:
        raise AudioError('The audio file is too big, Telegram allows bots to download up to 20 MB')
    try:
        file_info = await bot.get_file(media.file_id)
        data = await bot.download_file(file_info.file_path)
        if get_audio_format(data):
            return data
        return await asyncio.to_thread(convert_to_mp3, data)
    except Exception as exc:
        logger.warning(f'Failed to load audio: {type(exc).__name__}')
        raise AudioError('Could not read the audio file, try to send it as mp3') from exc
