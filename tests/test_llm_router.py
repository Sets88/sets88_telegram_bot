"""From a message of the user to the answer in the chat, only the network is replaced"""
import asyncio
from types import SimpleNamespace

import pytest

import llm_module
from lib import user_settings
from lib.agent_loop import ProviderTurn, StepResult, ToolCall
from lib.structs import MessageRole
from llm_module import LLMRouter
from lib import conversation_store


class Bot:
    def __init__(self):
        self.sent = []

    def __getattr__(self, name):
        async def method(*args, **kwargs):
            self.sent.append((name, args, kwargs))
        return method

    def texts(self):
        return [x[1][1].markdown for x in self.sent if x[0] == 'send_rich_message']


class Nav:
    def clean_next_handler(self, message):
        message.state_data.pop('next_handler', None)

    def __init__(self):
        self.bot = Bot()
        self.buttons = []

    def get_user(self, message):
        return message.from_user

    async def send_chat_action(self, *args):
        pass

    async def await_coro_sending_action(self, chat_id, coro, action='typing'):
        return await coro

    async def print_buttons(self, chat_id, buttons, text='', **kwargs):
        self.buttons.append((text or kwargs.get('text'), buttons))


class Turn(ProviderTurn):
    def __init__(self, steps):
        self.steps = steps

    async def step(self, allow_tools):
        self.result = StepResult()
        for item in self.steps.pop(0):
            await asyncio.sleep(0.01)
            if isinstance(item, Exception):
                raise item
            if isinstance(item, ToolCall):
                self.result.tool_calls.append(item)
            else:
                yield item

    def add_tool_results(self, results):
        self.results = results


def make_message(text):
    return SimpleNamespace(
        content_type='text', text=text, state_data={}, media_group_id=None, message_id=1, date=1,
        chat=SimpleNamespace(id=1, type='private'), from_user=SimpleNamespace(id=1, is_bot=True)
    )


@pytest.fixture
def router(monkeypatch, tmp_path):
    monkeypatch.setattr(conversation_store, 'conversations', {})
    monkeypatch.setattr(conversation_store, 'CONV_PATH', str(tmp_path / 'conv'))
    monkeypatch.setattr(user_settings, 'SETTINGS_PATH', str(tmp_path / 'settings'))
    monkeypatch.setattr(user_settings, '_cache', {})
    monkeypatch.setattr(llm_module, 'MESSAGE_PAUSE', 0)
    monkeypatch.setattr(llm_module, 'ALBUM_PAUSE', 0)
    nav = Nav()

    def prepare(*turns):
        requests = []
        conversation = llm_module.get_or_create_conversation(nav, make_message(''))

        def start_turn(request_data):
            requests.append(request_data)
            return Turn(turns[len(requests) - 1])
        conversation.claude_instance = SimpleNamespace(start_turn=start_turn)
        return conversation, requests
    return SimpleNamespace(nav=nav, prepare=prepare)


def get_names(request):
    """Tools which are sent, and the ones from the list of rare tools"""
    names = {x['name'] for x in request['tools']}
    details = next((x['description'] for x in request['tools'] if x['name'] == 'get_tool_details'), '')
    return names, {x[2:].split(':')[0] for x in details.split('\n') if x.startswith('- ')}


def test_chart_and_answer(router):
    call = ToolCall('1', 'show_chart', {'chart_type': 'bar', 'title': 'T', 'labels': ['a'], 'series': {'S': [1]}})
    _, requests = router.prepare([['Look:', call], ['It ', 'grows']])
    asyncio.run(LLMRouter.chat_message_handler(router.nav, make_message('chart please')))

    methods = [x[0] for x in router.nav.bot.sent if not x[0].endswith('draft')]
    assert methods == ['send_rich_message', 'send_widget', 'send_rich_message']
    assert router.nav.bot.texts() == ['Look:', 'It grows']
    names, rare = get_names(requests[0])
    assert {'show_chart', 'show_widget', 'create_qr_code'} <= rare and not names & rare and 'run_tool' in names
    assert requests[0]['cache_control'] == {'type': 'ephemeral'}
    assert 'GitHub Flavored Markdown' in requests[0]['system']


def test_disabled_features_are_hidden_from_the_model(router):
    async def scenario():
        for key in ('charts', 'widgets', 'rich_messages', 'streaming'):
            await LLMRouter.toggle_telegram_feature(key, router.nav, make_message(''))
        await LLMRouter.switch_draft_interval(router.nav, make_message(''))
        await LLMRouter.chat_message_handler(router.nav, make_message('hi'))

    _, requests = router.prepare([['hello']])
    asyncio.run(scenario())
    assert not {'show_chart', 'show_widget'} & set.union(*get_names(requests[0]))
    assert 'GitHub' not in requests[0]['system']
    assert [x[0] for x in router.nav.bot.sent] == ['send_message']
    assert any('Charts ❌' in x for x in router.nav.buttons[-1][1])
    assert user_settings.get_settings(1)['draft_interval'] == 2.0


def test_widgets_are_hidden_when_the_library_is_old(router):
    class OldBot(Bot):
        def __getattr__(self, name):
            if name == 'send_widget':
                raise AttributeError(name)
            return super().__getattr__(name)

    router.nav.bot = OldBot()
    _, requests = router.prepare([['hello']])
    asyncio.run(LLMRouter.chat_message_handler(router.nav, make_message('hi')))
    _, rare = get_names(requests[0])
    assert 'show_widget' not in rare and 'show_chart' in rare


def test_error_keeps_the_question_and_can_be_retried(router):
    error = RuntimeError('boom')
    conversation, _ = router.prepare([[error]], [['fine']])

    async def scenario():
        await LLMRouter.chat_message_handler(router.nav, make_message('hi'))
        text, buttons = router.nav.buttons[-1]
        assert 'try again' in text
        await buttons['🔁 Retry'](router.nav, make_message(''))
        await buttons['🔁 Retry'](router.nav, make_message(''))  # pressed twice

    asyncio.run(scenario())
    assert router.nav.bot.texts() == ['fine']
    assert [x.content for x in conversation.messages] == ['hi', 'fine']


def test_messages_sent_during_the_answer_wait_for_it(router):
    conversation, requests = router.prepare([['one', ' two', ' three']], [['next']])

    async def scenario():
        first = asyncio.create_task(LLMRouter.chat_message_handler(router.nav, make_message('q1')))
        await asyncio.sleep(0.015)
        await asyncio.gather(first, *(
            LLMRouter.chat_message_handler(router.nav, make_message(x)) for x in ('q2', 'q3')
        ))

    asyncio.run(scenario())
    assert [x.content for x in conversation.messages] == ['q1', 'one two three', 'q2', 'q3', 'next']
    assert len(requests) == 2


def test_stop_does_not_mix_questions(router):
    conversation, _ = router.prepare([['a'] + ['b'] * 500])

    async def scenario():
        task = asyncio.create_task(LLMRouter.chat_message_handler(router.nav, make_message('q')))
        await asyncio.sleep(0.05)
        draft = next(x for x in router.nav.bot.sent if x[0] == 'send_rich_message_draft')
        await LLMRouter.stop_generation_handler(SimpleNamespace(chat=SimpleNamespace(id=1), draft_id=draft[1][1]))
        await asyncio.wait_for(task, 2)

    asyncio.run(scenario())
    assert conversation.messages[-1].role == MessageRole.ASSISTANT
    assert router.nav.bot.texts() == [conversation.messages[-1].content]
