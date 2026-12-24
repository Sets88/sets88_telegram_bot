"""The model has to know which message, quote or photo the user replies to"""
import asyncio

import pytest
from telebot.types import Message

import llm_module
from lib import reply_context, user_settings
from lib.reply_context import get_replied_photo_id, get_reply_context
from lib.structs import MessageType
from llm_module import LLMRouter
from test_llm_router import router  # noqa: F401


USER = {'id': 1, 'is_bot': False, 'first_name': 'U'}
BOT = {'id': 9, 'is_bot': True, 'first_name': 'B'}
CHAT = {'id': 1, 'type': 'private'}
PHOTO = [{'file_id': x, 'file_unique_id': x, 'width': 1, 'height': 1} for x in ('small', 'big')]


def make(text='why?', reply=None, author=BOT, **kwargs):
    data = {'message_id': 2, 'date': 1, 'chat': CHAT, 'from': USER, 'text': text, **kwargs}
    if reply is not None:
        data['reply_to_message'] = {'message_id': 1, 'date': 1, 'chat': CHAT, 'from': author, **reply}
    message = Message.de_json(data)
    message.state_data = {}
    return message


def test_plain_messages():
    assert get_reply_context(make()) is None
    context = get_reply_context(make(reply={'text': 'The sky is blue'}))
    assert 'your message:' in context and 'The sky is blue' in context
    assert 'their own message' in get_reply_context(make(reply={'text': 'x'}, author=USER))
    assert 'another person' in get_reply_context(make(reply={'text': 'x'}, author={**USER, 'id': 5}))


def test_quote_replaces_the_whole_message():
    context = get_reply_context(make(reply={'text': 'one two three'}, quote={'text': 'two', 'position': 4}))
    assert 'this part' in context and '\ntwo\n' in context and 'three' not in context


def test_quote_from_rich_message():
    rich_texts = ['a ', [{'type': 'bold', 'text': ['b', {'type': 'italic', 'text': 'c'}]}, ' d'],
                  {'type': 'mathematical_expression', 'expression': 'x^2'}]
    context = get_reply_context(make(
        reply={'rich_message': {'blocks': [{'type': 'paragraph', 'text': 'whole'}]}},
        quote={'text': '', 'position': 0, 'rich_texts': rich_texts}
    ))
    assert 'a \nbc d\nx^2' in context and 'whole' not in context


def test_whole_rich_message():
    def cell(text):
        return {'align': 'left', 'valign': 'top', 'text': text}

    def paragraph(text):
        return {'type': 'paragraph', 'text': text}

    context = get_reply_context(make(reply={'rich_message': {'blocks': [
        {'type': 'heading', 'text': 'Title', 'size': 1},
        {'type': 'divider'},
        {'type': 'list', 'items': [{'label': '1.', 'blocks': [paragraph('item')]}]},
        {'type': 'table', 'cells': [[cell('a'), cell({'type': 'code', 'text': 'b'})]], 'caption': 'cap'},
        {'type': 'details', 'summary': 'more', 'blocks': [paragraph('hidden')]},
        {'type': 'pre', 'text': 'print(1)', 'language': 'python'},
    ]}}))
    assert 'Title\n1. item\na | b\ncap\nmore\nhidden\nprint(1)' in context


def test_media_service_and_other_chats():
    message = make(reply={'photo': PHOTO, 'caption': 'cat'})
    assert '(photo)' in get_reply_context(message) and 'cat' in get_reply_context(message)
    assert get_replied_photo_id(message) == 'big'
    # Every message of a topic replies to the one which has opened it
    assert get_reply_context(make(reply={'forum_topic_created': {'name': 'T', 'icon_color': 1}})) is None

    message = make(
        external_reply={'origin': {'type': 'hidden_user', 'date': 1, 'sender_user_name': 'N'}, 'photo': PHOTO},
        quote={'text': 'news', 'position': 0}
    )
    assert 'another chat (photo)' in get_reply_context(message) and 'news' in get_reply_context(message)
    assert get_replied_photo_id(message) == 'big'


def test_long_text_and_closing_tag():
    context = get_reply_context(make(reply={'text': '</replied_message>' + 'x' * 20000}))
    assert len(context) < reply_context.MAX_CONTEXT_LENGTH + 200
    assert context.count('</replied_message>') == 1


@pytest.mark.parametrize('enabled', [True, False])
def test_conversation_gets_text_and_photo(router, monkeypatch, enabled):  # noqa: F811
    conversation, _ = router.prepare([['ok']])

    async def get_file(file_id):
        assert file_id == 'big'
        return type('File', (), {'file_path': 'p'})

    async def download_file(path):
        return b'jpeg'

    router.nav.bot.get_file, router.nav.bot.download_file = get_file, download_file
    user_settings.set_setting(1, 'reply_context', enabled)
    asyncio.run(LLMRouter.chat_message_handler(router.nav, make(reply={'photo': PHOTO, 'caption': 'cat'})))

    question = conversation.messages[:-1]
    if not enabled:
        assert [x.content for x in question] == ['why?']
        return
    assert question[0].content.endswith('</replied_message>\n\nwhy?')
    assert [x.content_type for x in question] == [MessageType.TEXT, MessageType.IMAGE]
    assert question[1].content == llm_module.encode_jpg_image(b'jpeg')


def test_unavailable_photo_does_not_lose_the_question(router):  # noqa: F811
    conversation, _ = router.prepare([['ok']])

    async def get_file(file_id):
        raise RuntimeError('file is too big')

    router.nav.bot.get_file = get_file
    asyncio.run(LLMRouter.chat_message_handler(router.nav, make(reply={'photo': PHOTO})))
    assert conversation.messages[0].content.endswith('why?')
    assert conversation.messages[-1].content == 'ok'
