"""A comment to forwarded messages comes before them, the model has to see everything at once"""
import asyncio
import json
import os

import pytest

import llm_module
from lib import conversation_store, incoming
from lib.incoming import Arrival, IncomingMessages
from lib.llm import ConversationManager
from lib.structs import MessageRole, MessageType
from llm_module import LLMRouter
from test_llm_router import Turn, make_message, router  # noqa: F401


def make_photo(file_id, caption=None, album='album'):
    message = make_message(None)
    message.content_type = 'photo'
    message.photo = [type('Photo', (), {'file_id': file_id})]
    message.caption = caption
    message.media_group_id = album
    return message


@pytest.mark.parametrize('caption', [None, 'post of the channel'])
def test_comment_waits_for_forwarded_album(router, monkeypatch, caption):  # noqa: F811
    monkeypatch.setattr(llm_module, 'MESSAGE_PAUSE', .2)
    monkeypatch.setattr(llm_module, 'ALBUM_PAUSE', .3)
    conversation, requests = router.prepare([['ok']])

    async def get_file(file_id):
        # Longer than the pause
        await asyncio.sleep(.5)
        return type('File', (), {'file_path': file_id})

    async def download_file(path):
        return path.encode()

    router.nav.bot.get_file, router.nav.bot.download_file = get_file, download_file

    async def scenario():
        tasks = []
        for message in (make_message('translate it'), make_photo('1', caption), make_photo('2'), make_photo('3')):
            tasks.append(asyncio.create_task(LLMRouter.chat_message_handler(router.nav, message)))
            await asyncio.sleep(.05)
        await asyncio.gather(*tasks)

    asyncio.run(scenario())
    assert len(requests) == 1
    question, answer = conversation.messages[:-1], conversation.messages[-1]
    assert answer.content == 'ok' and question[0].content == 'translate it'
    assert [x.content_type for x in question].count(MessageType.IMAGE) == 3
    assert [x.content for x in question if x.content_type == MessageType.TEXT][1:] == ([caption] if caption else [])


def prepare_photos(router, delays):
    async def get_file(file_id):
        await asyncio.sleep(delays.get(file_id, 0))
        return type('File', (), {'file_path': file_id})

    async def download_file(path):
        return path.encode()

    router.nav.bot.get_file, router.nav.bot.download_file = get_file, download_file


async def send(router, *messages, gap=.05):
    tasks = []
    for message in messages:
        tasks.append(asyncio.create_task(LLMRouter.chat_message_handler(router.nav, message)))
        await asyncio.sleep(gap)
    await asyncio.gather(*tasks)


def count_images(conversation):
    return [x.content_type for x in conversation.messages].count(MessageType.IMAGE)


def get_warnings(router):
    return [x for x in router.nav.bot.sent if x[0] == 'send_message' and 'loaded yet' in x[1][1]]


def test_comment_waits_as_long_as_the_album_needs(router, monkeypatch):  # noqa: F811
    monkeypatch.setattr(llm_module, 'MESSAGE_PAUSE', .15)
    monkeypatch.setattr(llm_module, 'ALBUM_PAUSE', .6)
    conversation, requests = router.prepare([['ok']])
    prepare_photos(router, {})
    # Photos come more rarely than messages are expected
    asyncio.run(send(router, make_message('translate it'), make_photo('1'), make_photo('2'), make_photo('3'), gap=.1))
    assert len(requests) == 1 and count_images(conversation) == 3

    conversation.clear_conversation()
    requests.clear()

    async def scenario():
        messages = [make_message('translate it'), make_photo('1'), make_photo('2')]
        for message in messages:
            message.date = 100
        comment = asyncio.create_task(send(router, messages[0]))
        await asyncio.sleep(.05)
        for photo in messages[1:]:
            await send(router, photo)
            await asyncio.sleep(.25)
        await comment

    asyncio.run(scenario())
    assert len(requests) == 1 and count_images(conversation) == 2


def test_late_photos_are_answered_together(router, monkeypatch):  # noqa: F811
    monkeypatch.setattr(llm_module, 'MESSAGE_PAUSE', .2)
    monkeypatch.setattr(incoming, 'MAX_WAIT', .3)
    conversation, requests = router.prepare([['no photo']], [['I see']])
    prepare_photos(router, {'1': .6, '2': .75})
    asyncio.run(send(router, make_message('translate it'), make_photo('1'), make_photo('2')))
    assert len(requests) == 2 and len(get_warnings(router)) == 1
    assert [x.content for x in conversation.messages if x.role == MessageRole.ASSISTANT] == ['no photo', 'I see']
    assert count_images(conversation) == 2 and conversation.messages[-1].content == 'I see'


def test_chats_do_not_mix(router, monkeypatch):  # noqa: F811
    private, requests = router.prepare([['private answer']])
    group_message = make_message('group question')
    group_message.chat.id, group_message.chat.type = -5, 'supergroup'
    group = llm_module.get_or_create_conversation(router.nav, group_message)
    group_requests = []

    def start_turn(request):
        group_requests.append(request)
        return Turn([['group answer']])
    group.claude_instance = type('Claude', (), {'start_turn': staticmethod(start_turn)})
    prepare_photos(router, {'secret': .5})

    asyncio.run(send(router, make_photo('secret', 'what is it', None), group_message))
    assert [x.content for x in group.messages] == ['group question', 'group answer']
    assert len(requests) == len(group_requests) == 1 and count_images(private) == 1
    sent = [(x[1][0], x[1][1].markdown) for x in router.nav.bot.sent if x[0] == 'send_rich_message']
    assert sent == [(-5, 'group answer'), (1, 'private answer')]


def test_settings_and_memory_are_common_for_all_chats(monkeypatch, tmp_path):
    monkeypatch.setattr(conversation_store, 'conversations', {})
    monkeypatch.setattr(ConversationManager, 'get_memory_path', lambda self: str(tmp_path / f'{self.user_id}.json'))
    group = conversation_store.start_conversation(1, -5)
    private, stranger = conversation_store.get_conversation(1, 1), conversation_store.get_conversation(2, -5)
    assert private is conversation_store.get_conversation(1) is not group
    assert conversation_store.get_user_conversations(1) == [private, group]

    for conversation in (private, group):
        conversation_store.set_user_param(1, 'memory', True)
        conversation.load_memory()  # the list of an empty memory does it
    private.add_memory('dog', 'Rex')
    group.add_memory('cat', 'Tom')
    private = conversation_store.start_conversation(1)
    assert private.memory == group.memory == {'dog': 'Rex', 'cat': 'Tom'}
    assert json.loads((tmp_path / '1.json').read_text()) == private.memory
    assert not stranger.memory

    conversation_store.set_user_param(1, 'memory', False)
    assert not private.config.memory and not group.config.memory


DIALOG = [(MessageRole.USER, 'hi'), (MessageRole.ASSISTANT, 'bye'), (MessageRole.USER, 'and'), (MessageRole.ASSISTANT, 'end')]
CALL = ['hi', 'bye', 'and', 'end']


def finish_call(conversation):
    """Returns what is saved"""
    with conversation.add_finished_dialog(DIALOG):
        return get_texts(conversation)


def get_texts(conversation):
    return [x.content if x.content_type == MessageType.TEXT else x.content_type.value for x in conversation.messages]


async def start_waiting(router, *messages):  # noqa: F811
    task = asyncio.create_task(send(router, *messages, gap=0))
    await asyncio.sleep(.05)
    return task


@pytest.mark.parametrize('one_off', [False, True])
def test_call_does_not_hide_a_waiting_question(router, monkeypatch, one_off):  # noqa: F811
    monkeypatch.setattr(llm_module, 'MESSAGE_PAUSE', .2)
    conversation, requests = router.prepare([['ok']])
    conversation.add_message(MessageRole.USER, 'old')
    conversation.add_message(MessageRole.ASSISTANT, 'answer')
    conversation.set_config_param('one_off', one_off)
    saved, ids = [], [conversation.id]

    async def scenario():
        waiting = await start_waiting(router, make_message('waiting'))
        saved.extend(finish_call(conversation))
        ids.append(conversation.id)
        await waiting

    asyncio.run(scenario())
    # The dialog is always saved, and the next answer doesn't overwrite it in "One Off" mode
    assert saved == [*([] if one_off else ['old', 'answer']), *CALL, 'waiting']
    assert (ids[0] != ids[1]) == one_off
    assert get_texts(conversation) == (['waiting', 'ok'] if one_off else ['old', 'answer', *CALL, 'waiting', 'ok'])


@pytest.mark.parametrize('one_off', [False, True])
def test_discussed_album_stays_before_the_call(router, one_off):  # noqa: F811
    conversation, requests = router.prepare([['ok']])
    conversation.set_config_param('one_off', one_off)
    prepare_photos(router, {})
    asyncio.run(send(router, make_photo('1'), make_photo('2')))
    assert finish_call(conversation) == get_texts(conversation) == ['image', 'image', *CALL]
    asyncio.run(send(router, make_message('next')))
    assert get_texts(conversation) == ([] if one_off else ['image', 'image', *CALL]) + ['next', 'ok']


def test_only_the_waiting_question_is_moved(router, monkeypatch):  # noqa: F811
    conversation, requests = router.prepare([['ok']])
    prepare_photos(router, {})

    async def scenario():
        await send(router, make_photo('1'))
        monkeypatch.setattr(llm_module, 'MESSAGE_PAUSE', .2)
        waiting = await start_waiting(router, make_message('waiting'), make_photo('2'))
        finish_call(conversation)
        await waiting

    asyncio.run(scenario())
    assert get_texts(conversation) == ['image', *CALL, 'waiting', 'image', 'ok'] and len(requests) == 1


@pytest.mark.parametrize('one_off', [False, True])
def test_button_works_after_a_call(router, one_off):  # noqa: F811
    conversation, requests = router.prepare([['ok']])
    conversation.set_config_param('one_off', one_off)
    message = make_message('delayed')
    message.state_data['delayed_message'] = True
    asyncio.run(send(router, message))
    for _ in range(2):
        finish_call(conversation)
    assert not requests
    button = router.nav.buttons[-1][1]['📩 Send']
    for _ in range(2):  # pressed twice
        asyncio.run(button(router.nav, make_message('')))
    assert len(requests) == 1
    assert get_texts(conversation) == [*([] if one_off else CALL * 2), 'delayed', 'ok']


def test_usual_messages_do_not_resume_postponed_questions(router, monkeypatch):  # noqa: F811
    conversation, requests = router.prepare([['ok']], [['late']])
    prepare_photos(router, {})
    asyncio.run(send(router, make_photo('1')))
    finish_call(conversation)
    monkeypatch.setattr(llm_module, 'MESSAGE_PAUSE', .1)
    # Both handlers request the answer, the second one has nothing to do
    asyncio.run(send(router, make_message('a'), make_message('b'), gap=0))
    asyncio.run(LLMRouter.get_reply(router.nav, make_message('')))  # an old button
    assert get_texts(conversation) == ['image', *CALL, 'a', 'b', 'ok'] and len(requests) == 1


def test_failed_question_stays_before_the_call(router, monkeypatch):  # noqa: F811
    conversation, requests = router.prepare([RuntimeError('broken')], [['ok']])

    async def scenario():
        await send(router, make_message('failed'))
        monkeypatch.setattr(llm_module, 'MESSAGE_PAUSE', .2)
        waiting = await start_waiting(router, make_message('waiting'))
        finish_call(conversation)
        await waiting

    asyncio.run(scenario())
    assert get_texts(conversation) == ['failed', *CALL, 'waiting', 'ok']


def test_call_ends_while_the_answer_fails(router):  # noqa: F811
    conversation, requests = router.prepare([[RuntimeError('broken')]], [['ok']])

    async def finish():
        async with conversation.lock:
            finish_call(conversation)

    async def scenario():
        failed = asyncio.create_task(send(router, make_message('failed'), gap=0))
        while not requests:
            await asyncio.sleep(.001)
        call = asyncio.create_task(finish())
        await asyncio.sleep(0)
        # It is still on its way when the call is added, and the failed one doesn't wait for anything
        await asyncio.gather(failed, call, send(router, make_message('next'), gap=0))

    asyncio.run(scenario())
    assert get_texts(conversation) == ['failed', *CALL, 'next', 'ok']


def test_handler_does_not_resume_a_question(router):  # noqa: F811
    conversation, requests = router.prepare([['ok']])
    prepare_photos(router, {})
    asyncio.run(send(router, make_photo('1')))
    finish_call(conversation)
    asyncio.run(LLMRouter.get_reply(router.nav, make_message(''), is_requested=False))
    assert not requests and get_texts(conversation) == ['image', *CALL]


def test_only_buttons_resume_questions(router, monkeypatch):  # noqa: F811
    conversation, requests = router.prepare([['ok']])
    resumed = []
    monkeypatch.setattr(conversation, 'resume_question', lambda: resumed.append(1))
    asyncio.run(send(router, make_message('a')))
    assert len(requests) == 1 and not resumed
    asyncio.run(LLMRouter.get_reply(router.nav, make_message('')))
    assert resumed


def test_album_uploaded_during_the_answer(router):  # noqa: F811
    conversation, requests = router.prepare([['no', *' ' * 20]], [['I see']])
    prepare_photos(router, {})

    async def scenario():
        task = await start_waiting(router, make_message('what is there'))
        photo = make_photo('1')
        photo.date = 50  # it was uploaded for a long time
        await asyncio.gather(task, send(router, photo))

    asyncio.run(scenario())
    assert len(requests) == 2 and get_texts(conversation)[-2:] == ['image', 'I see']


@pytest.mark.parametrize('one_off', [False, True])
@pytest.mark.parametrize('caption', [None, 'post'])
@pytest.mark.parametrize('is_during_answer', [False, True])
def test_photos_after_the_wait_are_answered(router, monkeypatch, one_off, caption, is_during_answer):  # noqa: F811
    conversation, requests = router.prepare([['no', ' ', 'photo', *' ' * 20]], [['I see']])
    conversation.set_config_param('one_off', one_off)
    prepare_photos(router, {'2': .1})

    async def scenario():
        comment = await start_waiting(router, make_message('translate it'))
        if not is_during_answer:
            await comment
        monkeypatch.setattr(llm_module, 'ALBUM_PAUSE', .2)
        await asyncio.gather(comment, send(router, make_photo('1', caption), make_photo('2'), make_photo('3')))

    asyncio.run(scenario())
    assert len(requests) == 2 and count_images(conversation) == 3
    # Even in "One Off" mode the model knows what to do with them
    assert get_texts(conversation)[0] == 'translate it' and get_texts(conversation)[-1] == 'I see'


@pytest.mark.parametrize('first', ['comment', 'photo'])
def test_album_of_the_next_question_is_waited_for(router, monkeypatch, first):  # noqa: F811
    conversation, requests = router.prepare([['one', *' ' * 20]], [['two']])
    prepare_photos(router, {'1': .6, '2': .7})

    async def scenario():
        task = await start_waiting(router, make_message('q1'))
        monkeypatch.setattr(llm_module, 'ALBUM_PAUSE', .2)
        messages = [make_message('q2'), make_photo('1'), make_photo('2')]
        for message in messages:
            message.date = 100
        await asyncio.gather(task, send(router, *(messages if first == 'comment' else messages[1:] + messages[:1])))

    asyncio.run(scenario())
    assert len(requests) == 2 and count_images(conversation) == 2 and not get_warnings(router)
    assert get_texts(conversation)[-1] == 'two'


def test_separate_album_waits_for_the_user(router):  # noqa: F811
    conversation, requests = router.prepare([['ok']], [['I see']])
    prepare_photos(router, {})
    asyncio.run(send(router, make_message('hello')))
    photos = [make_photo('1'), make_photo('2')]
    for photo in photos:
        photo.date = 10
    asyncio.run(send(router, *photos))
    assert len(requests) == 1
    question = make_message('what is it')
    question.date = 20
    asyncio.run(send(router, question))
    assert len(requests) == 2 and get_texts(conversation)[2:] == ['image', 'image', 'what is it', 'I see']


@pytest.fixture
def memory_path(monkeypatch, tmp_path):
    monkeypatch.setattr(conversation_store, 'conversations', {})
    monkeypatch.setattr(ConversationManager, 'get_memory_path', lambda self: str(tmp_path / f'{self.user_id}.json'))
    return tmp_path / '1.json'


@pytest.mark.parametrize('action', ['group', 'reset', 'reset with group'])
def test_memory_of_a_call_is_not_lost(memory_path, action):
    memory_path.write_text('{"old": "fact"}')
    private = conversation_store.get_conversation(1)
    others = [conversation_store.get_conversation(1, -5)] if action == 'reset with group' else []
    brain = private.invoke_subagent()
    brain.get_system_prompt()
    chat = conversation_store.get_conversation(1, -5) if action == 'group' else conversation_store.start_conversation(1)
    chat.get_system_prompt()
    brain.add_memory('call', 'fact')
    chat.add_memory('chat', 'fact')
    brain.add_memory('call2', 'fact')
    brain.delete_memory('old')
    expected = {'call': 'fact', 'chat': 'fact', 'call2': 'fact'}
    assert json.loads(memory_path.read_text()) == expected
    assert all(x.memory == expected for x in (chat, brain, private, *others))
    conversation_store.conversations.clear()  # a restart
    assert conversation_store.get_conversation(1).memory == expected


def test_retry_during_the_end_of_a_call_is_answered(router):  # noqa: F811
    conversation, requests = router.prepare([RuntimeError('broken')], [['ok']])
    asyncio.run(LLMRouter.chat_message_handler(router.nav, make_message('failed')))

    async def scenario():
        async with conversation.lock:
            retry = asyncio.create_task(LLMRouter.get_reply(router.nav, make_message('')))
            await asyncio.sleep(.01)
            finish_call(conversation)
        await retry

    asyncio.run(scenario())
    assert get_texts(conversation) == [*CALL, 'failed', 'ok']


def test_chats_are_saved_to_different_files(router, monkeypatch):  # noqa: F811
    private, group = (conversation_store.start_conversation(1, x) for x in (1, -5))
    private.id = group.id = 100
    for conversation, text in ((private, 'private'), (group, 'group')):
        conversation.add_message(MessageRole.USER, text)
        conversation_store.save_conversation(1, conversation)
    saved = [open(os.path.join(conversation_store.CONV_PATH, x), encoding='utf-8').read()
             for x in os.listdir(conversation_store.CONV_PATH)]
    assert len(saved) == 2 and {json.loads(x)['messages'][0]['content'] for x in saved} == {'private', 'group'}


def test_failed_message_does_not_block_others():
    async def scenario():
        messages = IncomingMessages()
        with pytest.raises(RuntimeError), messages.receive(0):
            raise RuntimeError('download failed')
        await asyncio.wait_for(messages.wait_for_all(Arrival()), 1)

    asyncio.run(scenario())


def test_missed_message_does_not_delay_next_questions(monkeypatch):
    monkeypatch.setattr(incoming, 'MAX_WAIT', .1)

    async def scenario():
        messages = IncomingMessages()
        with messages.receive(0) as slow:
            await asyncio.wait_for(messages.wait_for_all(Arrival()), 1)
            assert slow.is_missed and messages.has_missed()
            monkeypatch.setattr(incoming, 'MAX_WAIT', 60)
            await asyncio.wait_for(messages.wait_for_all(Arrival()), 1)
        assert not messages.has_missed()

    asyncio.run(scenario())
