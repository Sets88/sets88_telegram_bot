"""Switching off what the model can do"""
import asyncio

import pytest

import config
from lib import user_settings
from lib.agent_loop import ToolCall, ToolGuard
from lib.agents import ReplicateAgentTool, get_media_models
from llm_module import LLMRouter
from test_user_roles import Chat
from lib import conversation_store
from lib.tool_context import ToolContext


ADMIN = {'1': {'is_admin': True}, 'default': {}}


@pytest.fixture
def chat(monkeypatch, tmp_path):
    monkeypatch.setattr(conversation_store, 'conversations', {})
    monkeypatch.setattr(user_settings, 'SETTINGS_PATH', str(tmp_path))
    monkeypatch.setattr(user_settings, '_cache', {})
    monkeypatch.setattr(config, 'USER_PERMISSIONS', ADMIN)
    monkeypatch.setattr(config, 'REPLICATE_API_KEY', 'x')
    chat = Chat()
    show(chat)
    return chat


def show(chat):
    asyncio.run(LLMRouter.show_chat_options(chat, chat.make_message(True)))
    chat.press('Capabilities')


def get_tools():
    conversation = conversation_store.conversations[1]
    params = ToolContext(user_id=1, inline_images={})
    return {x.name for x in conversation.config.tools if x.is_enabled(conversation, params)}


def switch(chat, title):
    """Pages and apps are switched in the list, the others in their own menus"""
    chat.press(title)
    if any('Switch o' in x for x in chat.buttons):
        chat.press('Switch o')
        chat.press('Back')


@pytest.mark.parametrize('title,tool', [
    ('Web pages', 'fetch_http_content'), ('App creator', 'subagent_webapp'), ('Images', 'image_generation'), ('Memory', 'memory')
])
def test_switch(chat, title, tool):
    everything = get_tools()
    assert tool in everything
    switch(chat, title)
    assert everything - get_tools() == {tool}
    assert any(title in x and '❌' in x for x in chat.buttons)
    # It is kept after a restart
    user_settings._cache.clear()
    conversation_store.conversations.clear()
    show(chat)
    assert everything - get_tools() == {tool}
    switch(chat, title)
    assert get_tools() == everything


def test_kinds_of_media(chat):
    def describe():
        tool, conversation, params = ReplicateAgentTool(), conversation_store.conversations[1], ToolContext(user_id=1)
        return tool.get_summary(conversation, params) + tool.for_request(conversation, params).description

    everything = set(get_media_models(1))
    for title, gone in (
        ('Video', {'veo-3.1', 'gemini-omni-1.2-flash'}), ('Music', {'lyria-4', 'music-cover'}), ('Images', {'flux-3.1-image', 'image-upscale'})
    ):
        switch(chat, title)
        left = set(get_media_models(1))
        assert not gone & left and 'speech-2.8-turbo' in left and 'scribe-v2' in left
        text = describe()
        assert f'switched off: {title.lower()}' in text and not any(f'- {x} -> ' in text or f' - {x}' in text for x in gone)
        switch(chat, title)
        assert set(get_media_models(1)) == everything
    assert 'switched off' not in describe()


def test_switched_off_tool_is_not_executed(chat):
    """The model may repeat a call from the previous messages"""
    switch(chat, 'Web pages')
    call = ToolCall('1', 'fetch_http_content', {'url': 'https://site.test'})
    result = asyncio.run(ToolGuard().run(conversation_store.conversations[1], call, ToolContext(user_id=1)))
    assert result.is_error and 'switched off' in result.content


def test_interests(chat):
    chat.press('Interests ❌')
    assert 'not connected' in chat.text  # there is nothing to switch on without a token
    chat.press('Back')
    user_settings.set_setting(1, 'interests_token', 'int_' + 'a' * 43)
    show(chat)
    switch(chat, 'Interests')
    assert user_settings.get_settings(1)['interests_token'] and 'subagent_interests' not in get_tools()
    switch(chat, 'Interests')
    assert 'subagent_interests' in get_tools()


def test_only_allowed(chat, monkeypatch):
    monkeypatch.setattr(config, 'USER_PERMISSIONS', {'default': {'can_use_tools': True}})
    show(chat)
    assert not any(x in title for title in chat.buttons for x in ('Images', 'Video', 'Music', 'Memory'))
    asyncio.run(LLMRouter.toggle_capability('memory', chat, chat.make_message(True)))
    assert user_settings.get_settings(1)['memory']
    monkeypatch.setattr(config, 'USER_PERMISSIONS', {'default': {}})
    asyncio.run(LLMRouter.show_chat_options(chat, chat.make_message(True)))
    assert not any('Capabilities' in x for x in chat.buttons)


def test_models_for_calls(chat, monkeypatch):
    chat.press('Voice in calls(or/eleven-flash-v2.5)')
    chat.press('or/grok-voice-tts')
    assert 'next call' in chat.text and user_settings.get_settings(1)['call_tts_model'] == 'or/grok-voice-tts'
    chat.press('Back')
    chat.press('Recognition in calls(or/scribe-v3)')
    chat.press('or/gpt-4o-transcribe')
    chat.press('Back')
    assert any('Voice in calls(or/grok-voice-tts)' in x for x in chat.buttons)
    assert any('Recognition in calls(or/gpt-4o-transcribe)' in x for x in chat.buttons)
    assert user_settings.get_settings(1)['stt_model'] == 'whisper-1'
    monkeypatch.setattr(config, 'USER_PERMISSIONS', {'default': {'can_use_tools': True}})
    show(chat)
    assert not any('in calls' in x for x in chat.buttons)
