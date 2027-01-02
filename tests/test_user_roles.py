"""Creating, changing and deleting roles with the buttons and messages"""
import asyncio
import json
import os
from types import SimpleNamespace

import pytest

import config
import llm_module
from lib import user_roles, user_settings
from greek_learning_module import get_greek_page
from live_call_module import get_call_page
from llm_module import DEFAULT_ROLE, LLMRouter
from telebot_nav import TeleBotNav
from lib import conversation_store


class Bot:
    def __init__(self):
        self.sent = []
        self.files = {}

    def __getattr__(self, name):
        async def method(*args, **kwargs):
            self.sent.append((name, args))
        return method

    async def get_file(self, file_id):
        return SimpleNamespace(file_path=file_id)

    async def download_file(self, path):
        return self.files[path]


class Chat:
    """The user who sees only the last menu"""
    set_next_handler = TeleBotNav.set_next_handler
    clean_next_handler = TeleBotNav.clean_next_handler

    def __init__(self):
        self.bot = Bot()
        self.state = {}
        self.text = ''
        self.buttons = {}

    def get_user(self, message):
        return SimpleNamespace(id=1)

    async def print_buttons(self, chat_id, buttons, text='', message_to_rewrite=None, **kwargs):
        assert len(text) <= 4096
        self.text, self.buttons = text, {x: y for x, y in buttons.items() if y}

    def make_message(self, is_bot, **kwargs):
        return SimpleNamespace(**{
            'chat': SimpleNamespace(id=1, type='private'), 'message_id': 1, 'state_data': self.state, 'text': None, 'content_type': 'text',
            'from_user': SimpleNamespace(id=1, is_bot=is_bot)
        } | kwargs)

    def press(self, title):
        name, = [x for x in self.buttons if title in x]
        asyncio.run(self.buttons[name](self, self.make_message(True)))

    def send(self, text=None, **kwargs):
        asyncio.run(self.state.pop('next_handler')(self, self.make_message(False, text=text, **kwargs)))

    @property
    def config(self):
        return conversation_store.conversations[1].config


@pytest.fixture
def chat(monkeypatch, tmp_path):
    monkeypatch.setattr(conversation_store, 'conversations', {})
    monkeypatch.setattr(user_settings, 'SETTINGS_PATH', str(tmp_path))
    monkeypatch.setattr(user_settings, '_cache', {})
    chat = Chat()
    asyncio.run(LLMRouter.show_roles_list(chat, chat.make_message(True)))
    return chat


def create(chat, name='Pirate', prompt='You are a pirate'):
    chat.press('New role')
    chat.send(name)
    chat.send(prompt)


def test_create_and_use(chat):
    create(chat)
    assert 'Pirate' in chat.text and 'You are a pirate' in chat.text and 'next_handler' not in chat.state
    chat.press('Model(')
    chat.press('claude-sonnet-5-6')
    chat.press('One Off ❌')
    chat.press('Thinking ✅')
    chat.press('Use this role')
    assert any('Role(Pirate)' in x for x in chat.buttons)
    config = chat.config
    assert (config.system_prompt, config.model.name, config.one_off, config.thinking) == (
        'You are a pirate', 'claude-sonnet-5-6', True, False
    )
    # Nothing of it stays in the next role
    chat.press('Role(')
    assert any('⭐ Pirate' == x for x in chat.buttons)
    chat.press('Assistant')
    assert chat.config.model.name == 'claude-haiku-5-5' and chat.config.thinking and not chat.config.one_off


def test_changes_of_the_current_role_work_at_once(chat):
    create(chat)
    chat.press('Use this role')
    chat.press('Role(')
    chat.press('Edit my roles')
    chat.press('Pirate')
    chat.press('System prompt')
    assert chat.bot.sent[-1] == ('send_message', (1, 'You are a pirate'))
    chat.send('You are a parrot')
    assert chat.config.system_prompt == 'You are a parrot'
    chat.press('Rename')
    chat.send('Parrot')
    assert conversation_store.conversations[1].role_name == 'Parrot' and list(user_roles.get_user_roles(1)) == ['Parrot']
    chat.press('Delete')
    chat.press('Cancel')
    chat.press('Delete')
    chat.press('Yes')
    assert not user_roles.get_user_roles(1) and conversation_store.conversations[1].role_name == DEFAULT_ROLE
    assert chat.config.system_prompt == conversation_store.CHAT_ROLES[DEFAULT_ROLE]['system_prompt']


def test_changes_of_the_role_work_in_all_chats(chat):
    create(chat)
    chat.press('Use this role')
    group, other = (conversation_store.start_conversation(1, x) for x in (-5, -6))
    stranger = conversation_store.start_conversation(2, -5)
    for user_id, conversation in ((1, group), (2, stranger)):
        conversation_store.apply_role(user_id, conversation, 'Pirate')
    stranger.role_name = 'Pirate'  # a role of another user with the same name
    default = other.config.system_prompt

    chat.press('Role(')
    chat.press('Edit my roles')
    chat.press('Pirate')
    chat.press('System prompt')
    chat.send('You are a parrot')
    assert group.config.system_prompt == chat.config.system_prompt == 'You are a parrot'
    chat.press('Rename')
    chat.send('Parrot')
    assert group.role_name == 'Parrot' and stranger.role_name == 'Pirate'
    chat.press('System prompt')
    chat.send('You are a big parrot')
    assert group.config.system_prompt == 'You are a big parrot'
    assert other.config.system_prompt == stranger.config.system_prompt == default
    chat.press('Delete')
    chat.press('Yes')
    assert group.role_name == DEFAULT_ROLE and group.config.system_prompt == default


def test_role_does_not_reset_what_is_changed_by_hand(chat):
    create(chat)
    chat.press('Use this role')
    group, follower = (conversation_store.start_conversation(1, x) for x in (-5, -6))
    for conversation in (group, follower):
        conversation_store.apply_role(1, conversation, 'Pirate')
    sonnet, = [x for x in conversation_store.AVAILABLE_LLM_MODELS.values() if x.name == 'claude-sonnet-5-6'][:1]
    message = chat.make_message(False, text='You are a cook', chat=SimpleNamespace(id=-5, type='supergroup'))
    asyncio.run(LLMRouter.set_system_prompt(chat, message))
    asyncio.run(LLMRouter.switch_llm_model(sonnet, chat, message))
    asyncio.run(LLMRouter.set_one_off(chat, message))
    before = group.config

    asyncio.run(llm_module.RoleEditor.show_role('Pirate', chat, chat.make_message(True)))
    chat.press('Max pause')
    chat.press('10s')
    chat.press('Thinking ✅')
    chat.press('System prompt')
    chat.send('You are a parrot')
    assert group.config == before and group.role_name == 'Pirate'
    for config_ in (chat.config, follower.config):
        assert (config_.max_pause, config_.thinking, config_.system_prompt) == (10, False, 'You are a parrot')

    # Only the changed parameter, also in the chat where the role is edited
    asyncio.run(LLMRouter.set_system_prompt(chat, chat.make_message(False, text='Mine')))
    asyncio.run(llm_module.RoleEditor.show_role('Pirate', chat, chat.make_message(True)))
    chat.press('One Off ❌')
    assert chat.config.one_off and follower.config.one_off and chat.config.system_prompt == 'Mine'
    chat.press('Model(')
    chat.press('claude-sonnet-5-6')
    assert follower.config.model is chat.config.model is sonnet and not follower.config.thinking

    asyncio.run(llm_module.RoleEditor.delete('Pirate', chat, chat.make_message(True)))
    default = conversation_store.CHAT_ROLES[DEFAULT_ROLE]['system_prompt']
    assert group.config.system_prompt == 'You are a cook' and follower.config.system_prompt == default
    assert {x.role_name for x in conversation_store.get_user_conversations(1)} == {DEFAULT_ROLE}


def test_imported_role_keeps_changes_of_other_chats(chat):
    create(chat)
    chat.press('Use this role')
    group = conversation_store.start_conversation(1, -5)
    conversation_store.apply_role(1, group, 'Pirate')
    group.set_config_param('system_prompt', 'You are a cook')
    role = user_roles.get_user_roles(1)['Pirate'] | {'system_prompt': 'You are a parrot', 'one_off': True}
    asyncio.run(llm_module.RoleEditor.save_imported('Pirate', role, '', chat, chat.make_message(True)))
    assert chat.config.system_prompt == 'You are a parrot' and chat.config.one_off
    assert group.config.system_prompt == 'You are a cook' and group.config.one_off


def test_parameters_of_calls(chat):
    create(chat)
    chat.press('Use this role')
    assert not chat.config.turn_prompt and chat.config.max_pause is None
    chat.press('Role(')
    chat.press('Edit my roles')
    chat.press('Pirate')
    chat.press('End of phrase')
    chat.send('x' * 2001)
    assert 'too long' in chat.text and 'next_handler' in chat.state
    chat.send('Speaks slowly')
    chat.press('Max pause in calls(2.5s)')
    chat.press('10s')
    assert (chat.config.turn_prompt, chat.config.max_pause) == ('Speaks slowly', 10)
    chat.press('End of phrase in calls ✅')
    assert 'Speaks slowly' in chat.text
    chat.press('Remove')
    chat.press('Max pause in calls(10s)')
    chat.press('Default')
    assert not chat.config.turn_prompt and chat.config.max_pause is None and 'next_handler' not in chat.state

    # Built-in roles have them too, and nothing stays in the next role
    asyncio.run(LLMRouter.set_role('Gr Teacher', chat, chat.make_message(True)))
    assert 'Greek' in chat.config.turn_prompt and chat.config.max_pause == 10
    asyncio.run(LLMRouter.set_role(DEFAULT_ROLE, chat, chat.make_message(True)))
    assert not chat.config.turn_prompt and chat.config.max_pause is None


def test_split_notes_for_jev(chat):
    create(chat)
    chat.press('End of phrase')
    for part in ('a' * 4096, 'b' * 904, 'c'):  # nothing of a long text is saved
        chat.send(part)
        assert 'too long' in chat.text and not user_roles.get_user_roles(1)['Pirate']['turn_prompt']
    chat.press('Send another')
    chat.send('Speaks slowly')
    assert user_roles.get_user_roles(1)['Pirate']['turn_prompt'] == 'Speaks slowly'


def test_own_system_prompt_resets_calls(chat):
    asyncio.run(LLMRouter.set_role('Gr Teacher', chat, chat.make_message(True)))
    assert chat.config.turn_prompt and chat.config.max_pause
    asyncio.run(LLMRouter.set_system_prompt(chat, chat.make_message(False, text='You teach English')))
    assert chat.config.system_prompt == 'You teach English'
    assert not chat.config.turn_prompt and chat.config.max_pause is None


@pytest.mark.parametrize('name', ['', None, 'x' * 33, '/start', 'a\nb', 'assistant', 'PIRATE'])
def test_wrong_name_is_asked_again(chat, name):
    create(chat)
    chat.press('Back')
    chat.press('New role')
    chat.send(name)
    assert 'Send a name' in chat.text and 'next_handler' in chat.state
    chat.press('Cancel')
    assert 'next_handler' not in chat.state and list(user_roles.get_user_roles(1)) == ['Pirate']


def test_name_can_be_changed_to_the_same_with_another_case(chat):
    create(chat)
    chat.press('Rename')
    chat.send('PIRATE')
    assert list(user_roles.get_user_roles(1)) == ['PIRATE']


def test_long_prompt(chat):
    chat.press('New role')
    chat.send('Long')
    chat.send('a' * 4096)
    assert 'next_handler' in chat.state and not user_roles.get_user_roles(1)
    chat.send('the end')
    assert user_roles.get_user_roles(1)['Long']['system_prompt'] == 'a' * 4096 + '\nthe end'
    chat.press('System prompt')
    assert chat.bot.sent[-1][0] == 'send_document'
    chat.send('b' * 4000)
    chat.press('That is all')
    assert user_roles.get_user_roles(1)['Long']['system_prompt'] == 'b' * 4000 and 'next_handler' not in chat.state


def test_prompt_from_a_file_and_a_copy(chat):
    chat.bot.files = {'good': 'Привет'.encode(), 'bad': b'\xff\xfe\x00'}
    chat.press('New role')
    chat.send('File')
    for file_id, size, error in (('bad', 3, 'UTF-8'), ('good', 10 ** 9, 'too big')):
        chat.send(content_type='document', document=SimpleNamespace(file_id=file_id, file_size=size))
        assert error in chat.text
    chat.send(content_type='photo')
    assert 'must be a text' in chat.text
    chat.send(content_type='document', document=SimpleNamespace(file_id='good', file_size=12))
    assert user_roles.get_user_roles(1)['File']['system_prompt'] == 'Привет'

    chat.press('Back')
    chat.press('New role')
    chat.send('Copy')
    chat.press('Copy the current')
    assert user_roles.get_user_roles(1)['Copy']['system_prompt'] == chat.config.system_prompt


def test_old_buttons_and_removed_models(chat):
    create(chat)
    old = dict(chat.buttons)
    user_roles.update_role(1, 'Pirate', model='removed-model')
    chat.press('Use this role')
    assert chat.config.model.name == 'claude-haiku-5-5'
    user_roles.delete_role(1, 'Pirate')
    for button in old.values():
        asyncio.run(button(chat, chat.make_message(True)))
        chat.state.pop('next_handler', None)
    assert not user_roles.get_user_roles(1) and conversation_store.conversations[1].role_name == DEFAULT_ROLE


def test_broken_file_is_not_overwritten(chat, tmp_path):
    path = os.path.join(tmp_path, '1_roles.json')
    with open(path, 'w') as fh:
        fh.write('{"a": ')
    with pytest.raises(ValueError):
        user_roles.add_role(1, 'b', 'c')
    with open(path) as fh:
        assert fh.read() == '{"a": '


def test_limit(chat, monkeypatch):
    monkeypatch.setattr(user_roles, 'MAX_ROLES', 1)
    create(chat)
    chat.press('Back')
    create(chat, 'Second')
    assert 'delete some' in chat.text and list(user_roles.get_user_roles(1)) == ['Pirate']


@pytest.mark.parametrize('chat_type,is_allowed,expected', [('private', True, True), ('group', True, False), ('private', False, False)])
def test_call_button(chat, monkeypatch, chat_type, is_allowed, expected):
    monkeypatch.setattr(llm_module.config, 'USER_PERMISSIONS', {'default': {'can_use_live_calls': is_allowed}})
    message = chat.make_message(True, chat=SimpleNamespace(id=1, type=chat_type))
    asyncio.run(LLMRouter.show_chat_options(chat, message))
    assert ('📞 Live call' in chat.buttons) is expected


def test_apps_open_at_once(monkeypatch):
    """The button is an app for Telegram, and there is none without https"""
    monkeypatch.setattr(config, 'WEBAPP_BASE_URL', 'https://bot.test/')
    nav = TeleBotNav('1:dummy')
    sent = []

    async def send_message(chat_id, text, reply_markup=None, **kwargs):
        sent.extend(x for row in reply_markup.keyboard for x in row)
    monkeypatch.setattr(nav.bot, 'send_message', send_message)

    async def handler(botnav, message):
        pass
    asyncio.run(nav.print_buttons(1, {'Call': get_call_page(), 'Usual': handler, 'Hidden': None}))
    call, usual = sent
    assert call.web_app.url == 'https://bot.test/call/index.html' and call.callback_data is None
    assert usual.web_app is None and nav.buttons[usual.callback_data] is handler

    monkeypatch.setattr(config, 'WEBAPP_BASE_URL', 'http://localhost:8180')
    assert get_call_page() is None

    monkeypatch.setattr(config, 'GREEK_LEARNING_WEBAPP_URL', 'https://bot.test/greek/', raising=False)
    assert get_greek_page().url == 'https://bot.test/greek/index.html'
    for address in ('http://localhost:8180/greek/', '', None):
        monkeypatch.setattr(config, 'GREEK_LEARNING_WEBAPP_URL', address)
        assert get_greek_page() is None


def test_builtin_role_turns_thinking_off(chat):
    chat.press('Greek')
    assert chat.config.thinking is False


def send_role(chat, data):
    asyncio.run(LLMRouter.show_roles_list(chat, chat.make_message(True)))
    chat.press('Import')
    chat.bot.files['f'] = data if isinstance(data, bytes) else json.dumps(data).encode()
    chat.send(content_type='document', document=SimpleNamespace(file_id='f', file_size=len(chat.bot.files['f'])))


def test_export_and_import(chat):
    create(chat, 'Пират "1"/2')
    params = {'model': 'claude-sonnet-5-6', 'one_off': True, 'thinking': False, 'turn_prompt': 'Slow', 'max_pause': 8}
    user_roles.update_role(1, 'Пират "1"/2', **params)
    chat.press('Export')
    name, (_, file) = chat.bot.sent[-1]
    assert name == 'send_document' and file.name == 'role_Пират_1_2.json'
    roles = user_roles.get_user_roles(1)
    user_roles.delete_role(1, 'Пират "1"/2')
    send_role(chat, file.getvalue())
    assert user_roles.get_user_roles(1) == roles and 'imported' in chat.text and 'next_handler' not in chat.state


def test_import_instead_of_the_current_role(chat):
    create(chat)
    chat.press('Use this role')
    data = {'name': 'pirate', 'system_prompt': 'You are a parrot', 'model': 'gone'}
    send_role(chat, data)
    chat.press('Cancel')
    assert chat.config.system_prompt == 'You are a pirate'
    send_role(chat, data)
    chat.press('Yes, replace')
    assert list(user_roles.get_user_roles(1)) == ['Pirate'] and chat.config.system_prompt == 'You are a parrot'
    assert '"gone" is not available' in chat.text


@pytest.mark.parametrize('data', [
    b'{', b'\xff\xfe', b'[' * 100000, b'[]', b'{}', b'{"name": "a", "system_prompt": "\\ud800"}',
    {'name': 'Assistant', 'system_prompt': 'a'}, {'name': 'a', 'system_prompt': ' '}, {'name': '', 'system_prompt': 'a'},
    {'name': 'a\tb', 'system_prompt': 'a'}, {'name': 'a\0b', 'system_prompt': 'a'},
    *({'name': 'a', 'system_prompt': 'a'} | x for x in (
        {'one_off': 1}, {'max_pause': -1}, {'max_pause': True}, {'turn_prompt': None}, {'turn_prompt': 'a' * 2001}
    ))
])
def test_wrong_import(chat, data):
    send_role(chat, data)
    assert 'Send the JSON file' in chat.text and 'next_handler' in chat.state and not user_roles.get_user_roles(1)


def test_import_of_a_wrong_message(chat):
    chat.press('Import')
    chat.send('{"name": "a", "system_prompt": "a"}')
    assert 'not a file' in chat.text and 'next_handler' in chat.state
    chat.send(content_type='document', document=SimpleNamespace(file_id='f', file_size=user_roles.MAX_FILE_SIZE + 1))
    assert 'too big' in chat.text and 'next_handler' in chat.state and not user_roles.get_user_roles(1)


def test_import_of_a_blank_turn_prompt_and_an_emoji(chat):
    send_role(chat, {'name': '👨‍💻 Dev', 'system_prompt': 'a', 'turn_prompt': ' \n'})
    assert user_roles.get_user_roles(1)['👨‍💻 Dev']['turn_prompt'] == ''


def test_import_over_the_limit(chat, monkeypatch):
    monkeypatch.setattr(user_roles, 'MAX_ROLES', 1)
    create(chat)
    send_role(chat, {'name': 'Second', 'system_prompt': 'a'})
    assert 'delete some' in chat.text and list(user_roles.get_user_roles(1)) == ['Pirate']
