"""What the user replies to: a message of the chat, its quoted part or a message from another chat"""
from typing import Any

from telebot.types import Message


MAX_CONTEXT_LENGTH = 6000

MEDIA_NAMES = {
    'photo': 'photo', 'live_photo': 'photo', 'voice': 'voice message', 'audio': 'audio', 'video': 'video',
    'video_note': 'video message', 'animation': 'animation', 'document': 'file', 'sticker': 'sticker',
    'location': 'location', 'venue': 'place', 'contact': 'contact', 'poll': 'poll', 'widget': 'chart or widget',
}


def rich_text_to_plain(text: Any) -> str:
    """Rich text is a string, an object with a nested text, or a list of them"""
    if text is None:
        return ''
    if isinstance(text, str):
        return text
    if isinstance(text, (list, tuple)):
        return ''.join(rich_text_to_plain(x) for x in text)
    for name in ('text', 'expression', 'alternative_text'):
        value = getattr(text, name, None)
        if value is not None:
            return rich_text_to_plain(value)
    return ''


def rich_blocks_to_plain(blocks: Any) -> str:
    """Text of a rich message, blocks without a text are skipped"""
    parts: list[str] = []
    for block in blocks or []:
        if getattr(block, 'cells', None):
            parts.append('\n'.join(
                ' | '.join(rich_text_to_plain(cell.text) for cell in row) for row in block.cells
            ))
        elif getattr(block, 'items', None):
            parts.append('\n'.join(
                f'{item.label or "-"} {rich_blocks_to_plain(item.blocks)}' for item in block.items
            ))
        else:
            parts.append(rich_text_to_plain(getattr(block, 'summary', None)))
            parts.append(rich_text_to_plain(block))
            parts.append(rich_blocks_to_plain(getattr(block, 'blocks', None)))
        caption = getattr(block, 'caption', None)
        if caption is not None:
            parts.append(rich_text_to_plain(caption))
    return '\n'.join(x for x in parts if x.strip())


def _get_quote(message: Message) -> str:
    quote = getattr(message, 'quote', None)
    if not quote:
        return ''
    # The plain text may be empty when a rich message is quoted
    return (quote.text or '\n'.join(rich_text_to_plain(x) for x in getattr(quote, 'rich_texts', None) or [])).strip()


def _get_text(source: Any) -> str:
    rich_message = getattr(source, 'rich_message', None)
    if rich_message:
        return rich_blocks_to_plain(rich_message.blocks).strip()
    return (getattr(source, 'text', None) or getattr(source, 'caption', None) or '').strip()


def _get_media_name(source: Any) -> str:
    for name, title in MEDIA_NAMES.items():
        if getattr(source, name, None):
            file_name = getattr(getattr(source, name), 'file_name', None)
            return f'{title} "{file_name}"' if file_name else title
    return ''


def _get_author(message: Message) -> str:
    reply = getattr(message, 'reply_to_message', None)
    if not reply:
        return 'a message from another chat'
    author = getattr(reply, 'from_user', None)
    if author and author.is_bot:
        return 'your message'
    if author and message.from_user and author.id == message.from_user.id:
        return 'their own message'
    return 'a message of another person'


def get_replied_source(message: Message) -> Any:
    return getattr(message, 'reply_to_message', None) or getattr(message, 'external_reply', None)


def get_replied_photo_id(message: Message) -> str | None:
    source = get_replied_source(message)
    photo = getattr(source, 'photo', None)
    return photo[-1].file_id if photo else None


def get_reply_context(message: Message) -> str | None:
    """Description of the replied message for the model, None if there is nothing to describe"""
    source = get_replied_source(message)
    quote = _get_quote(message)
    if not source and not quote:
        return None

    text = quote or _get_text(source)
    media = _get_media_name(source)
    # Service messages, for example the one which opens a topic, have neither
    if not text and not media:
        return None

    if len(text) > MAX_CONTEXT_LENGTH:
        text = text[:MAX_CONTEXT_LENGTH].rstrip() + '…'

    title = f'The user replies to {_get_author(message)}'
    if media:
        title += f' ({media})'
    if not text:
        return f'[{title}]'
    title += ', to this part of it:' if quote else ':'
    # The text may be written by someone else, it is a subject of the question and not a request
    text = text.replace('</replied_message>', '')
    return f'[{title}]\n<replied_message>\n{text}\n</replied_message>'
