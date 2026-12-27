import asyncio
import json
import os
from types import SimpleNamespace

import pytest
from telebot.async_telebot import AsyncTeleBot

import logger as logger_module
from lib import storage, user_settings
from lib.state_storage import SharedStateStorage
from lib.utils import parse_json_answer
from lib import replicate_client


def test_failed_save_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / 'new' / 'data.json'
    storage.write_json(path, {'a': 'слово'}, ensure_ascii=False)
    assert json.loads(path.read_text(encoding='utf-8')) == {'a': 'слово'}

    os.chmod(path, 0o664)
    storage.write_json(path, [1])
    assert path.stat().st_mode & 0o777 == 0o664

    with pytest.raises(TypeError):
        storage.write_json(path, object())

    def crash(*args):
        raise OSError('disk is full')

    monkeypatch.setattr(storage.os, 'replace', crash)
    with pytest.raises(OSError):
        storage.write_json(path, [2])
    assert json.loads(path.read_text()) == [1]
    assert os.listdir(path.parent) == ['data.json']


def test_changes_made_during_a_long_handler_are_kept():
    async def run():
        bot = AsyncTeleBot('1:a', state_storage=SharedStateStorage())
        started, finish = asyncio.Event(), asyncio.Event()

        async def long_answer():
            await bot.set_state(1, '', 10)
            async with bot.retrieve_data(1, 10) as data:
                data['commands'] = {'start': 1}
                started.set()
                await finish.wait()
                data['answered'] = True

        task = asyncio.create_task(long_answer())
        await started.wait()
        await bot.set_state(1, '', 10)
        async with bot.retrieve_data(1, 10) as data:
            assert data['commands'] == {'start': 1}
            data['prettify_answers'] = False
        finish.set()
        await task

        async with bot.retrieve_data(1, 10) as data:
            assert data == {'commands': {'start': 1}, 'prettify_answers': False, 'answered': True}
        async with bot.retrieve_data(1, 11) as data:
            assert data == {}
        async with bot.retrieve_data(2, 10) as data:
            assert data == {}

    asyncio.run(run())


def test_log_is_rotated(tmp_path, monkeypatch):
    monkeypatch.setattr(logger_module, 'LOG_PATH', str(tmp_path / 'logs' / 'log.txt'))
    monkeypatch.setattr(logger_module, 'MAX_LOG_SIZE', 1000)
    monkeypatch.setattr(logger_module, 'LOG_BACKUPS', 2)
    log = logger_module.create_logger('rotation-test')
    try:
        for number in range(100):
            log.info('Сообщение %s', number)
    finally:
        for handler in list(log.handlers):
            handler.close()
            log.removeHandler(handler)
    files = sorted(os.listdir(tmp_path / 'logs'))
    assert files == ['log.txt', 'log.txt.1', 'log.txt.2']
    assert all((tmp_path / 'logs' / x).stat().st_size <= 1000 for x in files)
    assert 'Сообщение 99' in (tmp_path / 'logs' / 'log.txt').read_text(encoding='utf-8')


@pytest.fixture
def settings_path(tmp_path, monkeypatch):
    monkeypatch.setattr(user_settings, 'SETTINGS_PATH', str(tmp_path / 'user_settings'))
    monkeypatch.setattr(user_settings, '_cache', {})
    return tmp_path / 'user_settings'


def test_memory_is_kept_in_the_same_place(monkeypatch, tmp_path):
    from lib.llm import ConversationManager
    conversation = ConversationManager()
    conversation.set_user_id(1)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert conversation.get_memory_path() == os.path.join(root, 'memory', '1_memory.json')

    monkeypatch.setattr('lib.llm.conversation.PROJECT_PATH', str(tmp_path))
    conversation.load_memory()
    conversation.add_memory('name', 'x')
    other = ConversationManager()
    other.set_user_id(1)
    other.load_memory()
    assert other.memory == {'name': 'x'}


def test_greek_level(settings_path, tmp_path, monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    import greek_learning_module
    from lib import greek_learning

    prompts = []

    async def ask(model, prompt):
        prompts.append(prompt)
        if 'words"' in prompts[-1]:
            text = '{"words": [{"greek": "λέξη", "translation": "слово", "type": "noun"}]}'
        else:
            text = '{"sentence": "a [[b]]", "translation": "c [[d]]"}'
        return text

    monkeypatch.setattr(greek_learning, 'claude_instance', SimpleNamespace(ask=ask))
    for name in ('_get_words_path', '_get_learned_path', '_get_stats_path'):
        monkeypatch.setattr(
            greek_learning.GreekLearningManager, name, lambda self, name=name: str(tmp_path / f'{name}{self.user_id}.json')
        )
    monkeypatch.setattr(greek_learning_module, 'validate_init_data', lambda data: {'id': int(data)} if data else None)

    async def run():
        app = web.Application()
        greek_learning_module.GreekWebApp(None, app)
        async with TestClient(TestServer(app)) as client:
            url = '/greek/api/settings'
            first, second = ({'X-Telegram-Init-Data': x} for x in '12')
            assert (await client.get(url)).status == 401
            assert (await (await client.get(url, headers=first)).json())['level'] == 'A2'
            for body in ({'level': 'Z9'}, {'level': ['A1']}, {}, [], 'x'):
                assert (await client.post(url, headers=first, json=body)).status == 400
            assert (await client.post(url, headers=first, json={'level': 'C1'})).status == 200

            for headers, level in ((first, 'C1'), (second, 'A2')):
                prompts.clear()
                response = await client.post('/greek/api/fetch-words', headers=headers, json={'count': 1})
                word = (await response.json())['new_words'][0]
                assert word['level'] == level
                for direction in ('greek_to_russian', 'russian_to_greek'):
                    response = await client.get(
                        f'/greek/api/exercise?word_id={word["id"]}&direction={direction}', headers=headers
                    )
                    assert response.status == 200
                assert len(prompts) == 3
                other = {'C1': 'A2', 'A2': 'C1'}[level]
                assert all(f'{level} level' in x and other not in x for x in prompts)

    asyncio.run(run())

    # The level survives a restart
    user_settings._cache.clear()
    assert user_settings.get_settings(1)['greek_level'] == 'C1'
    assert set(greek_learning.LEVEL_GUIDES) == set(user_settings.GREEK_LEVELS)


def test_relearned_word_keeps_its_lists_and_schedule(tmp_path, monkeypatch):
    from lib import greek_learning
    for name in ('_get_words_path', '_get_learned_path'):
        monkeypatch.setattr(greek_learning.GreekLearningManager, name, lambda self, name=name: str(tmp_path / f'{name}.json'))

    async def run():
        manager = greek_learning.GreekLearningManager(1)
        word = greek_learning.Word.create('λέξη', 'слово', 'noun', 'B1')
        word.lists = ['Книги']
        await manager.add_words([word])
        await manager.update_word_srs(word.id, 5)
        [before] = await manager.load_words()

        assert await manager.mark_as_learned(word.id)
        assert await manager.load_words() == []
        assert await manager.move_to_learning(word.id)
        [after] = await manager.load_words()
        assert after.srs_next_review and after.srs_repetitions == 1
        after.added_at = before.added_at
        assert after == before

    asyncio.run(run())

    # Saved before these fields appeared
    old = {'id': '1', 'greek': 'a', 'russian': 'b', 'learned_at': '', 'level': 'A2', 'total_exercises': 0, 'total_correct': 0}
    assert greek_learning.LearnedWord.from_dict(old).srs_interval == 1


def test_greek_language(settings_path, tmp_path, monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    import greek_learning_module
    from lib import greek_learning

    prompts, speech = [], []

    async def ask(model, prompt):
        prompts.append(prompt)
        if 'words"' in prompts[-1]:
            text = '{"words": [{"greek": "λέξη", "translation": "w", "type": "noun"}]}'
        elif 'JSON array' in prompts[-1]:
            text = '[{"label": "Lemma", "greek": "λέξη", "translation": "f"}, {"label": "Participle", "greek": null}]'
        elif 'to Greek.' in prompts[-1]:
            text = '{"greek": "σπίτι", "word_type": "noun"}'
        else:
            text = '{"sentence": "a [[b]]", "translation": "c [[d]]", "word_type": "noun"}'
        return text

    def execute(model, data, stop=None):
        speech.append(data)
        if 'language_boost' in data and data['text'] == 'bad':
            raise ValueError('unknown language')
        return 'https://example.com/a.mp3'

    monkeypatch.setattr(greek_learning, 'claude_instance', SimpleNamespace(ask=ask))
    monkeypatch.setattr(greek_learning, '__file__', str(tmp_path / 'lib' / 'x.py'))
    monkeypatch.setattr(replicate_client, 'replicate_execute', execute)

    def execute_openrouter(model, data):
        speech.append(data)
        return greek_learning.speech_models.SpeechFile(b'mp3')
    monkeypatch.setattr(greek_learning.speech_models, '_execute_openrouter', execute_openrouter)
    monkeypatch.setattr(greek_learning_module, 'validate_init_data', lambda data: {'id': int(data)})

    async def no_download(self, url, path):
        return False
    monkeypatch.setattr(greek_learning.GreekLearningManager, '_download_and_cache_audio', no_download)

    async def run():
        app = web.Application()
        greek_learning_module.GreekWebApp(None, app)
        headers = {'X-Telegram-Init-Data': '1'}
        async with TestClient(TestServer(app), headers=headers) as client:
            async def post(path, status=200, **data):
                response = await client.post(f'/greek/api/{path}', json=data)
                assert response.status == status
                return await response.json()

            async def get(path):
                return await (await client.get(f'/greek/api/{path}')).json()

            async def use_everything():
                prompts.clear()
                [word] = (await post('fetch-words', count=1))['new_words']
                for direction in ('greek_to_russian', 'russian_to_greek'):
                    await get(f'exercise?word_id={word["id"]}&direction={direction}')
                details = await get(f'word-details/{word["id"]}')
                assert details['forms'][0] == {'label': 'Lemma', 'greek': 'λέξη', 'russian': 'f'}
                assert details['forms'][1]['greek'] == ''
                await post('validate', word_id=word['id'], user_answer='b', correct_answer='b', direction='greek_to_russian')
                return word

            settings = await get('settings')
            assert settings['language'] == 'ru' and 'el' not in settings['languages']
            for language in ('el', 'xx', None, ['en']):
                await post('settings', 400, language=language)

            await use_everything()
            assert len(prompts) == 4 and all('Russian' in x for x in prompts)
            assert (tmp_path / 'greek_words' / '1.json').exists()

            assert (await post('settings', language='en'))['language'] == 'en'
            # Every language has its own words, statistics and cached forms
            assert (await get('words'))['words'] == []
            assert (await get('stats'))['total_exercises'] == 0
            await use_everything()
            assert len(prompts) == 4 and all('English' in x and 'Russian' not in x for x in prompts)

            assert 'Greek or English' in (await post('add-word', 400, word='дом'))['error']
            word = (await post('add-word', word='house'))['word']
            assert (word['greek'], word['russian']) == ('σπίτι', 'house')
            await post('speak', text='house', language='russian')
            assert speech.pop()['language_boost'] == 'English'
            await post('speak', text='bad', language='russian')
            assert 'language_boost' not in speech.pop()
            speech.clear()
            await post('speak', text='σπίτι', language='greek')
            assert len(speech) == 1 and 'language_boost' not in speech[0]

            # The model is chosen in the bot, sounds of different models are not mixed up
            monkeypatch.setattr(greek_learning.speech_models, 'get_speech_models', lambda user_id: list(
                greek_learning.speech_models.SPEECH_MODELS
            ))
            user_settings.set_setting(1, 'tts_model', 'elevenlabs-v3')
            sentence = 'Το σπίτι είναι πολύ μεγάλο'
            for _ in range(2):
                await post('speak', text=sentence, language='greek')
            assert len(speech) == 2 and speech[1]['language_code'] == 'el' and speech[1]['prompt'] == sentence
            user_settings.set_setting(1, 'tts_model', 'gemini-3.8-flash-tts')
            await post('speak', text=sentence, language='greek')
            assert len(speech) == 3 and speech[2]['output_format'] == 'mp3'
            # OpenRouter gives a file instead of a link
            user_settings.set_setting(1, 'tts_model', 'or/grok-voice-tts')
            for _ in range(2):
                response = await client.post('/greek/api/speak', json={'text': sentence, 'language': 'greek'})
                assert response.content_type == 'audio/mpeg' and await response.read() == b'mp3'
            assert len(speech) == 4 and speech[3]['speed'] == .8
            user_settings.set_setting(1, 'tts_model', 'speech-2.8-turbo')

            await post('settings', language='ru')
            assert [x['greek'] for x in (await get('words'))['words']] == ['λέξη']
            assert (await get('stats'))['total_exercises'] == 1

    asyncio.run(run())
    user_settings._cache.clear()
    assert user_settings.get_settings(1)['greek_language'] == 'ru'


@pytest.mark.parametrize('text', [
    '{"a": [1]}', '```json\n{"a": [1]}\n```', 'Here is the JSON:\n\n```\n{"a": [1]}\n```\nDone {x}', ' {"a": [1]} '
])
def test_json_answer(text):
    assert parse_json_answer(text) == {'a': [1]}


@pytest.mark.parametrize('text', ['', 'Sorry, I can not', '```json\n{"a": [1\n```'])
def test_wrong_json_answer(text):
    with pytest.raises(json.JSONDecodeError):
        parse_json_answer(text)


def test_json_list_answer():
    assert parse_json_answer('```json\n[{"a": 1}, {"a": 2}]\n```') == [{'a': 1}, {'a': 2}]
