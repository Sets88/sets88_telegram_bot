"""Speech recognition with the model chosen in "LLM preferences" """
from io import BytesIO

from lib.llm import openai_instance
from lib.user_settings import get_settings
import replicate_module


OPENAI_STT_MODEL = 'whisper-1'


def get_recording_format(data: bytes) -> str | None:
    """Formats recorded by browsers, the recognition models read all of them"""
    if data[:4] == b'\x1a\x45\xdf\xa3':
        return 'webm'
    if data[4:8] == b'ftyp':
        return 'mp4'
    if data[:4] == b'OggS':
        return 'ogg'
    return None


async def recognize_speech(user_id: int, file: BytesIO, language: str | None = None) -> str:
    """`file` has to have a name with the right extension, `language` is a two-letter code"""
    model = get_settings(user_id)['stt_model']
    if model in replicate_module.get_transcription_models(user_id):
        return await replicate_module.transcribe(model, file, language)
    return (await openai_instance.whisper_transcribe(file, language)).strip()
