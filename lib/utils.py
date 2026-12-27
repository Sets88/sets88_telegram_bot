from enum import Enum
import json
import re
from datetime import datetime
import dataclasses
from typing import Any


def parse_json_answer(text: str) -> Any:
    """JSON from an answer of LLM: some models wrap it in a code block or add a sentence, even if asked not to"""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = re.search(r'[{\[]', text)
        if not start:
            raise
        return json.JSONDecoder().raw_decode(text, start.start())[0]


SECRET_WORDS = re.compile(
    # Only the groups are shown in logs: the rest of the word may be the password itself
    r'\b\w*(password|passw|passphrase|passcode|pwd|pin_?code|пин_?код|парол|κωδικ|contraseñ|senha|hasł|şifre|wi-?fi|вай-?фа|secret|секрет|credential|token|токен)\w*'
    r'|\b(?:(pin|пин|api.?key|cvv|cvc)|(ключ)\w*)\b', re.I
)


def _unescape(text: str) -> str:
    # JSON may have letters as \u043f, there are more backslashes when it is inside of another JSON
    # Without the lookbehind a long run of backslashes would be scanned again from each of them
    return re.sub(r'(?<!\\)\\+u([0-9a-f]{4})', lambda x: chr(int(x[1], 16)), text, flags=re.I)


def has_secrets(text: str) -> bool:
    return bool(SECRET_WORDS.search(_unescape(text)))


def mask_secrets(text: str, is_secret: bool = False) -> str:
    """For logs. In free speech it is unknown which of the words is the password, so only the words about secrets are left"""
    if not is_secret and not has_secrets(text):
        return text
    return ' '.join(['***', *(f'{x[x.lastindex]} ***' for x in SECRET_WORDS.finditer(_unescape(text)))])


class MessageSplitter:
    def __init__(self, hard_limit):
        self.hard_limit = hard_limit
        self.buffer = ''

    def get_message(self):
        if len(self.buffer) > self.hard_limit:
            buf = self.buffer[0:self.hard_limit]
            index = buf.rfind('\n')
            if index == -1:
                index = buf.rfind(' ')
            if index == -1:
                index = self.hard_limit
            buf = buf[0:index]
            self.buffer = self.buffer[index:]
            return buf

    def add(self, message: str):
        self.buffer += message
        return self.get_message()

    def flush(self):
        while message := self.get_message():
            yield message
        yield self.buffer
        self.buffer = ''


class ConvEncoder(json.JSONEncoder):
    def default(self, obj):
        if dataclasses.is_dataclass(obj):
            return dataclasses.asdict(obj)
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, datetime):
            return obj.isoformat()
        if callable(obj):
            return str(obj)
        if hasattr(obj, 'dump') and callable(obj.dump):
            return obj.dump()
        # Let the base class default method raise the TypeError
        return super().default(obj)
