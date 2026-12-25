"""Conversation practice, only LLM and speech recognition are replaced"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from lib import greek_learning, greek_talk, user_settings
from lib.greek_talk import Talk, TalkError

WEBM = b'\x1a\x45\xdf\xa3 sound'
LINE = {'reply': 'Τι θα πάρετε;', 'translation': 'Что будете заказывать?'}


@pytest.fixture
def llm(monkeypatch, tmp_path):
    """Queue of answers of LLM: objects, texts or exceptions"""
    monkeypatch.setattr(greek_learning, '__file__', str(tmp_path / 'lib' / 'x.py'))
    monkeypatch.setattr(user_settings, 'SETTINGS_PATH', str(tmp_path / 'settings'))
    monkeypatch.setattr(user_settings, '_cache', {})
    state = SimpleNamespace(answers=[], prompts=[], audio=[], before=None)

    async def create(input, **kwargs):
        content = input[0]['content']
        if isinstance(content, list):
            state.audio.append(content[1])
            content = content[0]['text']
        assert kwargs['model'] == (greek_talk.TALK_MODEL if content is input[0]['content'] else greek_talk.VOICE_MODEL)
        state.prompts.append(content)
        if state.before:
            await state.before()
        answer = state.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(output_text=answer if isinstance(answer, str) else json.dumps(answer))

    monkeypatch.setattr(greek_talk, 'openrouter_instance', SimpleNamespace(
        client=SimpleNamespace(responses=SimpleNamespace(create=create))
    ))
    return state


def test_talk(llm):
    async def run():
        llm.answers = [
            LINE,
            {**LINE, 'correction': 'Θέλω έναν καφέ', 'note': 'Мужской род'},
            {**LINE, 'correction': 'Ναι, ευχαριστώ!', 'note': 'x'},  # only accents and punctuation
            '```json\n' + json.dumps({'summary': 'Хорошо', 'words': [
                {'greek': 'καφές', 'translation': 'кофе', 'type': 'noun'},
                {'greek': 'ζάχαρη', 'translation': 'сахар', 'type': 'noun'},
                {'greek': 'ζάχαρη', 'translation': 'сахар'}, {'greek': 'γάλα'}, 'x'
            ]}) + '\n```',
        ]
        talk = (await Talk(1).start('cafe'))['talk']
        assert talk['title'] == 'Café' and talk['messages'][0]['greek'] == LINE['reply']
        assert 'waiter' in llm.prompts[0] and 'A2' in llm.prompts[0]

        talk = (await Talk(1).say('Θέλω ένα καφέ "now"'))['talk']
        assert talk['messages'][1]['correction'] == {'greek': 'Θέλω έναν καφέ', 'note': 'Мужской род'}
        talk = (await Talk(1).say('ναι ευχαριστω'))['talk']
        assert talk['messages'][3]['correction'] is None and len(talk['messages']) == 5
        assert 'Learner: Θέλω ένα καφέ' in llm.prompts[-1] and f'You: {LINE["reply"]}' in llm.prompts[-1]
        assert (await Talk(1).get_state())['talk'] == talk  # restart

        manager = greek_learning.GreekLearningManager(1)
        await manager.add_words([greek_learning.Word.create(greek='ο Καφές', russian='кофе', word_type='noun')])
        review = (await Talk(1).finish())['talk']['review']
        assert [x['greek'] for x in review['words']] == ['ζάχαρη'] and review['summary'] == 'Хорошо'
        for _ in range(2):  # a double tap
            state = await Talk(1).add_word(0)
        assert state['talk']['review']['words'][0]['is_added']
        assert [x.greek for x in await manager.load_words()].count('ζάχαρη') == 1
        with pytest.raises(TalkError):
            await Talk(1).add_word(1)
        with pytest.raises(TalkError, match='over'):
            await Talk(1).say('ναι')
        assert (await Talk(1).close())['talk'] is None
    asyncio.run(run())


@pytest.mark.parametrize('answer', [ValueError('network'), 'not json', '[]', {'correction': 'x'}, {'reply': 5}])
def test_failed_answer_changes_nothing(llm, answer):
    async def run():
        llm.answers = [answer, LINE, answer, LINE]
        with pytest.raises(TalkError, match='try again'):
            await Talk(1).start('rent')
        assert (await Talk(1).get_state())['talk'] is None
        await Talk(1).start('my own topic')
        with pytest.raises(TalkError, match='try again'):
            await Talk(1).say('Γεια')
        assert len((await Talk(1).get_state())['talk']['messages']) == 1
        assert len((await Talk(1).say('Γεια'))['talk']['messages']) == 3
    asyncio.run(run())


def test_voice(llm, monkeypatch):
    def convert(data):
        if data != WEBM:
            raise ValueError('broken')
        return b'mp3'
    monkeypatch.setattr(greek_talk, 'convert_to_mp3', convert)
    heard = {
        **LINE, 'heard': ' Θέλω  ένα καφέ', 'pronunciation': 'Ударение: καφέ', 'correction': 'Θέλω έναν καφέ', 'note': 'x'
    }

    async def run():
        llm.answers = [LINE, heard, {**heard, 'heard': ' … '}, {'heard': 'Ναι'}, heard, LINE, {'summary': 's', 'words': []}]
        await Talk(1).start('cafe')
        for data in (b'text', WEBM + b'x'):
            with pytest.raises(TalkError, match='read'):
                await Talk(1).say_audio(data)
        with pytest.raises(TalkError, match='nothing'):
            await Talk(1).undo()
        assert not llm.audio

        message = (await Talk(1).say_audio(WEBM))['talk']['messages'][1]
        assert llm.audio == [{'type': 'input_audio', 'input_audio': {'data': 'bXAz', 'format': 'mp3'}}]
        assert message['greek'] == 'Θέλω ένα καφέ' and message['is_voice'] and message['pronunciation'] == 'Ударение: καφέ'
        assert message['correction'] == {'greek': 'Θέλω έναν καφέ', 'note': 'x'}

        assert len((await Talk(1).undo())['talk']['messages']) == 1
        for error in ('Nothing was heard', 'No answer'):
            with pytest.raises(TalkError, match=error):
                await Talk(1).say_audio(WEBM)
        assert len((await Talk(1).get_state())['talk']['messages']) == 1

        await Talk(1).say_audio(WEBM)
        await Talk(1).say('Ναι')
        await Talk(1).finish()
        assert '- Ударение: καφέ' in llm.prompts[-1]
        for action in (Talk(1).undo(), Talk(1).say_audio(WEBM)):
            with pytest.raises(TalkError, match='over'):
                await action
    asyncio.run(run())


def test_questions(llm, monkeypatch):
    async def run():
        monkeypatch.setattr(greek_talk, 'MAX_QUESTIONS', 2)
        llm.answers = [LINE, {**LINE, 'correction': 'Θέλω έναν καφέ', 'note': 'Мужской род'}, LINE]
        await Talk(1).start('cafe')
        await Talk(1).say('Θέλω ένα καφέ')
        messages = (await Talk(1).say('Ναι'))['talk']['messages']
        wrong, correct = messages[1]['id'], messages[3]['id']
        for message_id, text in ((wrong, ' '), (wrong, 'x' * 501), (correct, 'Почему?'), (messages[0]['id'], 'x'), ('x', 'x')):
            with pytest.raises(TalkError):
                await Talk(1).ask_about(message_id, text)
        assert len(llm.prompts) == 3

        llm.answers = [{'answer': ' '}, {'answer': 'Потому что ο καφές'}]
        with pytest.raises(TalkError, match='try again'):
            await Talk(1).ask_about(wrong, 'Почему?')
        message = (await Talk(1).ask_about(wrong, 'Почему?'))['talk']['messages'][1]
        assert message['questions'] == [{'question': 'Почему?', 'answer': 'Потому что ο καφές'}]
        assert 'Мужской род' in llm.prompts[-1] and 'Θέλω έναν καφέ' in llm.prompts[-1]

        llm.answers = [{'summary': 's', 'words': []}, {'answer': 'Да'}]
        await Talk(1).finish()
        assert 'Почему?' not in llm.prompts[-1]
        message = (await Talk(1).ask_about(wrong, 'Всегда?'))['talk']['messages'][1]  # in the review too
        assert len(message['questions']) == 2 and 'Teacher: Потому что ο καφές' in llm.prompts[-1]
        with pytest.raises(TalkError, match='too many'):
            await Talk(1).ask_about(wrong, 'x')
    asyncio.run(run())


def test_talk_is_closed_while_question_is_answered(llm):
    async def run():
        llm.answers = [LINE, {**LINE, 'correction': 'Θέλω έναν καφέ'}, {'answer': 'x'}]
        await Talk(1).start('cafe')
        message = (await Talk(1).say('Θέλω ένα καφέ'))['talk']['messages'][1]
        llm.before = Talk(1).close
        with pytest.raises(TalkError, match='changed'):
            await Talk(1).ask_about(message['id'], 'Почему?')
        assert (await Talk(1).get_state())['talk'] is None
    asyncio.run(run())


def test_answer_is_taken_back_while_llm_thinks(llm):
    async def run():
        llm.answers = [LINE] * 4
        await Talk(1).start('cafe')
        await Talk(1).say('Γεια')

        async def replace():
            llm.before = None
            await Talk(1).undo()
            await Talk(1).say('Ναι')
        llm.before = replace
        with pytest.raises(TalkError, match='changed'):  # the number of messages is the same
            await Talk(1).say('Όχι')
        assert [x['greek'] for x in (await Talk(1).get_state())['talk']['messages'][1::2]] == ['Ναι']
    asyncio.run(run())


def test_talk_changes_while_llm_thinks(llm):
    async def run():
        llm.answers = [LINE, LINE, LINE]
        await Talk(1).start('cafe')

        async def restart():
            llm.before = None
            await Talk(1).start('hotel')
        llm.before = restart
        with pytest.raises(TalkError, match='changed'):
            await Talk(1).say('Γεια')
        talk = (await Talk(1).get_state())['talk']
        assert talk['title'] == 'Hotel' and len(talk['messages']) == 1
    asyncio.run(run())


def test_limits(llm, monkeypatch):
    async def run():
        monkeypatch.setattr(greek_talk, 'MAX_ANSWERS', 1)
        for topic in ('', '  ', 'x' * 201):
            with pytest.raises(TalkError):
                await Talk(1).start(topic)
        llm.answers = [LINE, LINE]
        await Talk(1).start('cafe')
        for text in ('', ' \n', 'x' * 501):
            with pytest.raises(TalkError):
                await Talk(1).say(text)
        await Talk(1).say('Γεια')
        with pytest.raises(TalkError, match='long enough'):
            await Talk(1).say('Γεια')
        llm.answers = [LINE]
        await Talk(1).start('cafe')
        assert (await Talk(1).finish())['talk'] is None  # nothing to review, no request to LLM
        assert len(llm.prompts) == 3
    asyncio.run(run())


def test_api(llm, monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    import greek_learning_module
    monkeypatch.setattr(greek_learning_module, 'validate_init_data', lambda data: {'id': int(data)} if data else None)
    files, texts = [], ['Θέλω καφέ', '', 'Υπότιτλοι AUTHORWAVE', 'Ευχαριστώ που παρακολουθήσατε!', ValueError('x')]

    async def recognize(user_id, file, language):
        files.append((user_id, file.name, file.getvalue(), language))
        text = texts.pop(0)
        if isinstance(text, Exception):
            raise text
        return text
    monkeypatch.setattr(greek_talk, 'recognize_speech', recognize)

    async def run():
        app = web.Application(client_max_size=1000)
        greek_learning_module.GreekWebApp(None, app)
        async with TestClient(TestServer(app)) as client:
            url, headers = '/greek/api/talk', {'X-Telegram-Init-Data': '1'}
            for method, path in (('GET', ''), ('POST', '/recognize'), ('POST', '/say-audio'), ('POST', '/start')):
                assert (await client.request(method, url + path)).status == 401
            state = await (await client.get(url, headers=headers)).json()
            assert state['talk'] is None and state['topics']['cafe'] == 'Café'

            async def post(path, status, **kwargs):
                response = await client.post(f'{url}/{path}', headers=headers, **kwargs)
                assert response.status == status
                return await response.json()

            assert (await post('recognize', 200, data=WEBM))['text'] == 'Θέλω καφέ'
            assert files == [(1, 'voice.webm', WEBM, 'el')]
            for _ in range(3):
                assert 'Nothing was heard' in (await post('recognize', 409, data=WEBM))['error']
            assert 'recognize' in (await post('recognize', 409, data=WEBM))['error']
            assert 'read' in (await post('recognize', 409, data=b'text'))['error']
            await post('recognize', 413, data=WEBM + b'x' * 2000)

            await post('say-audio', 413, data=WEBM + b'x' * 2000)
            await post('say-audio', 409, data=WEBM)  # there is no talk

            await post('dance', 404)
            for data in ({}, {'topic': 5}, []):
                await post('start', 400, json=data)
            await post('start', 400, data=b'{')
            await post('say', 409, json={'text': 'Γεια'})
            llm.answers = [LINE, LINE]
            await post('start', 200, json={'topic': 'cafe'})
            assert len((await post('say', 200, json={'text': 'Γεια'}))['talk']['messages']) == 3
            monkeypatch.setattr(greek_talk, 'convert_to_mp3', lambda data: b'mp3')
            llm.answers = [{**LINE, 'heard': 'Ναι'}]
            assert len((await post('say-audio', 200, data=WEBM))['talk']['messages']) == 5
            assert len((await post('undo', 200))['talk']['messages']) == 3
            for data in ({'text': 'x'}, {'message_id': 1, 'text': 'x'}):
                await post('ask', 400, json=data)
            await post('ask', 409, json={'message_id': 'x', 'text': 'x'})
            await post('add-word', 409, json={'number': 0})
            assert (await post('close', 200))['talk'] is None
    asyncio.run(run())
