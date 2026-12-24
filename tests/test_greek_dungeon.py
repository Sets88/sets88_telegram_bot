import asyncio
import json
import random
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from lib import greek_dungeon, greek_learning, user_settings
from lib.greek_dungeon import Dungeon, DungeonError, Word, check_spelling, is_one_typo, pick_words


@pytest.fixture
def game(tmp_path, monkeypatch):
    """Files of the user are in a temporary directory, LLM is fake"""
    monkeypatch.setattr(user_settings, 'SETTINGS_PATH', str(tmp_path / 'user_settings'))
    monkeypatch.setattr(user_settings, '_cache', {})
    monkeypatch.setattr(greek_learning, '__file__', str(tmp_path / 'lib' / 'x.py'))
    monkeypatch.setattr(greek_dungeon, 'is_sound_available', lambda: True)
    llm = SimpleNamespace(is_broken=False, prompts=[])

    async def ask(model, prompt):
        llm.prompts.append(prompt)
        await asyncio.sleep(0)
        if llm.is_broken:
            raise RuntimeError('no money')
        if '"phrases"' in prompt:
            text = json.dumps({'phrases': [
                {'number': i, 'greek': f'Σήμερα θέλω πολύ λέξη{x}.', 'variants': [f'θέλω πολύ λέξη{x} σήμερα', 'άλλο'],
                 'translation': f'phrase {x}'} for i, x in enumerate('αβγδε')
            ] + [{'number': 77}, {'number': 0, 'greek': 'Ναι', 'translation': 'yes'}, None]})
        else:
            labels = greek_learning.VERB_FORM_LABELS if 'Greek verb' in prompt else greek_learning.NOUN_FORM_LABELS
            text = json.dumps([
                {'label': x, 'greek': f'τύπος{chr(945 + i)}', 'translation': x} for i, x in enumerate(labels)
            ])
        return text

    monkeypatch.setattr(greek_learning, 'claude_instance', SimpleNamespace(ask=ask))
    return llm


async def add_words(count=30):
    words = [
        Word.create(f'λέξη{chr(945 + i // 5)}{chr(945 + i % 5)}ψ', f'word{i}', ('noun', 'verb')[i % 2]) for i in range(count)
    ]
    await Dungeon(1).manager.add_words(words)
    return words


def get_task():
    """The task with its answer, the app never sees it"""
    with open(Dungeon(1).path, encoding='utf-8') as fh:
        return json.load(fh)['run']['turn']['task']


async def play(state, attack='write', is_right=lambda: True):
    """Plays the run to the end, returns results of all turns and rooms"""
    results, rooms = [], []
    while state['run']['phase'] not in ('won', 'lost'):
        run = state['run']
        if run['phase'] == 'map':
            floor = len(run['path'])
            index = random.randrange(len(run['floors'][floor]))
            rooms.append(run['floors'][floor][index])
            state = await Dungeon(1).enter(floor, index)
        elif run['phase'] == 'merchant':
            state = await Dungeon(1).leave_merchant()
        elif not run['turn']['task']:
            names = [x['name'] for x in run['turn']['attacks']]
            state = await Dungeon(1).attack(attack if attack in names else names[0])
            assert not {'answer', 'accepted'} & state['run']['turn']['task'].keys()
        else:
            task = get_task()
            state = await Dungeon(1).answer(task['id'], task['answer'] if is_right() else 'xxx')
            results.append(state['result'])
        assert len(results) < 200
    return state, results, rooms


def test_spelling():
    assert check_spelling(' Σπίτι! ', ['σπίτι'], False) == 'exact'
    assert check_spelling('το σπίτι', ['σπίτι'], False) == 'exact'
    assert check_spelling('σπίτι', ['το σπίτι'], False) == 'exact'
    assert check_spelling('λογοσ', ['λόγος'], False) == 'accent'
    assert check_spelling('αγαπάω', ['αγαπώ', 'αγαπάω'], False) == 'exact'
    assert check_spelling('σπίτη', ['σπίτι'], True) == 'typo'
    assert check_spelling('σπίτη', ['σπίτι'], False) == 'wrong'
    assert check_spelling('και', ['ναι'], True) == 'wrong'  # Too short to forgive
    assert check_spelling('', ['σπίτι'], True) == 'wrong'

    assert all(is_one_typo('abcde', x) for x in ('abxde', 'abde', 'abcdef', 'xabcde', 'bacde', 'abced', 'bcde'))
    assert not any(is_one_typo('abcde', x) for x in ('abcde', 'abxxe', 'abc', 'edcba', 'xbcdex', 'cbade'))


def test_pick_words():
    now = datetime.utcnow()

    def make(name, days=None, ease=2.5):
        word = Word.create(name, name, 'noun')
        if days is not None:
            word.srs_next_review = (now + timedelta(days=days)).isoformat() + 'Z'
            word.srs_ease_factor = ease
            word.exercise_count = word.correct_count = 1
        return word

    due = [make(f'due{i}', -i - 1) for i in range(20)]
    hard = [make(f'hard{i}', -0.1, 1.5) for i in range(5)]
    later = [make(f'later{i}', i + 1) for i in range(20)]
    new = [make(f'new{i}') for i in range(50)]
    words = later + new + due + hard

    names = [x.greek for x in pick_words(words, 20, 8)]
    assert len(set(names)) == 20
    assert {x.greek for x in hard} <= set(names)
    assert sum(x.startswith('new') for x in names) == 8
    assert {f'due{i}' for i in range(13, 20)} <= set(names)  # The most overdue

    # Not enough words to repeat: the nearest ones are repeated in advance, only then more new ones
    names = [x.greek for x in pick_words(later[::-1] + new, 12, 8)]
    assert names[8:] == [f'later{i}' for i in range(4)]
    assert len(pick_words(new, 24, 8)) == 24
    assert pick_words([], 24, 8) == []


def test_levels():
    assert [greek_dungeon.get_level(x) for x in (0, 99, 100, 299, 300)] == [1, 1, 2, 2, 3]
    assert greek_dungeon.get_max_hp(0) == 5
    assert greek_dungeon.get_max_hp(300) == 6
    assert greek_dungeon.get_max_hp(10 ** 6) == greek_dungeon.MAX_HP


@pytest.mark.parametrize('seed', range(12))
@pytest.mark.parametrize('attack', ['quick', 'sound', 'write'])
def test_won_run(game, seed, attack):
    random.seed(seed)

    async def run():
        await add_words()
        state, results, rooms = await play(await Dungeon(1).start(), attack)
        assert state['run']['phase'] == 'won'
        assert len(rooms) == 7 and rooms[-1] in greek_dungeon.BOSSES
        assert all(x['check'] in ('exact', 'accent') and x['damage'] > 0 and not x['hearts'] for x in results)
        # The boss asks forms, the sphinx phrases
        assert any(x['answer'].startswith('τύπος') for x in results)
        assert ('sphinx' in rooms) == any('translation' in x for x in results)

        hero = state['hero']
        assert (hero['runs'], hero['wins']) == (1, 1)
        assert {x['kind']: x['count'] for x in hero['trophies']}[rooms[-1]] == 1
        assert state['run']['stats']['xp'] == sum(x['xp'] for x in results) > greek_dungeon.WIN_XP
        # Other bosses go first now
        assert (await Dungeon(1).start())['run']['floors'][-1] != [rooms[-1]]
    asyncio.run(run())


@pytest.mark.parametrize('seed', range(8))
def test_random_runs(game, seed):
    random.seed(seed)

    async def run():
        await add_words(8 + seed)
        for _ in range(4):
            state, results, _ = await play(
                await Dungeon(1).start(), random.choice(['quick', 'sound', 'write']), lambda: random.random() < 0.8
            )
            assert 0 <= state['run']['hp'] <= state['run']['max_hp']
            assert (state['run']['phase'] == 'lost') == (state['run']['hp'] == 0)
            assert state['run']['gold'] >= 0
    asyncio.run(run())


def test_lost_run_changes_schedule(game):
    async def run():
        await add_words()
        state, results, _ = await play(await Dungeon(1).start(), is_right=lambda: False)
        assert state['run']['phase'] == 'lost' and state['run']['stats']['xp'] == 0
        words = {x.id: x for x in await Dungeon(1).manager.load_words()}
        for result in results:
            assert words[result['word_id']].exercise_count > 0 and words[result['word_id']].correct_count == 0
        assert (await Dungeon(1).manager.load_stats()).total_exercises == len(results)
        assert state['run']['stats']['mistakes']
        assert (await Dungeon(1).give_up())['run'] is None
    asyncio.run(run())


def test_schedule_moves_only_in_time(game):
    async def run():
        [word, *_] = await add_words(10)
        await Dungeon(1).start()

        async def ask(attack, answer=None, monster='cyclops'):
            dungeon = Dungeon(1)
            await dungeon._load()
            run = dungeon.data['run']
            run['queue'].insert(0, word.id)
            dungeon._start_fight(run, monster)
            dungeon._save()
            await Dungeon(1).attack(attack)
            task = get_task()
            result = (await Dungeon(1).answer(task['id'], answer or task['answer']))['result']
            # Neither a double tap nor an old page can answer once more
            with pytest.raises(DungeonError):
                await Dungeon(1).answer(task['id'], task['answer'])
            return result, await Dungeon(1).manager.get_word_by_id(word.id)

        result, first = await ask('write')
        assert result['xp'] == 12 and first.srs_repetitions == 1 and first.srs_interval == 4
        # Too early to repeat: the interval stays, experience is small
        result, second = await ask('write')
        assert result['xp'] == greek_dungeon.REPEAT_XP and result['damage'] == 3
        assert second.srs_next_review == first.srs_next_review and second.exercise_count == 2
        # A typo changes nothing, a mistake starts from the beginning
        result, third = await ask('write', word.greek[:-1])
        assert (result['check'], result['damage'], result['hearts']) == ('typo', 1, 0)
        assert third.srs_next_review == first.srs_next_review
        result, fourth = await ask('sound', 'xxx')
        assert result['hearts'] == 2 and fourth.srs_repetitions == 0 and fourth.srs_interval == 1

        # The word comes back in the same run
        with open(Dungeon(1).path, encoding='utf-8') as fh:
            assert word.id in json.load(fh)['run']['queue'][:4]
        # Traits of monsters
        assert (await ask('quick', monster='harpy'))[0]['damage'] == 2
        assert (await ask('sound', monster='siren'))[0]['damage'] == 3
    asyncio.run(run())


def test_synonym_is_not_a_mistake(game):
    async def run():
        words = await add_words(8)
        await Dungeon(1).manager.add_words([Word.create('άλλος', 'word0, extra', 'noun')])
        dungeon = Dungeon(1)
        await dungeon.start()
        dungeon.data['run']['queue'] = [words[0].id]
        dungeon._start_fight(dungeon.data['run'], 'satyr')
        dungeon._save()
        await Dungeon(1).attack('write')
        result = (await Dungeon(1).answer(get_task()['id'], 'άλλος'))['result']
        assert result['check'] == 'synonym' and result['hearts'] == 0
        assert (await Dungeon(1).manager.get_word_by_id(words[0].id)).srs_next_review is None

        # It must not be among the wrong options as well
        await dungeon._load()
        for _ in range(20):
            assert 'άλλος' not in dungeon._get_wrong_options(dungeon.words[words[0].id], 'greek')
    asyncio.run(run())


def test_items(game):
    async def run():
        words = await add_words()
        dungeon = Dungeon(1)
        await dungeon.start()
        run = dungeon.data['run']
        run.update(gold=30, phase='merchant', hp=2)
        dungeon._save()

        state = await Dungeon(1).buy('shield')
        assert state['run']['gold'] == 12 and state['run']['items']['shield'] == 1
        with pytest.raises(DungeonError):
            await Dungeon(1).buy('shield')
        with pytest.raises(DungeonError):
            await Dungeon(1).use_item('owl')  # There is no task
        await Dungeon(1).leave_merchant()
        assert (await Dungeon(1).use_item('potion'))['run']['hp'] == 4
        with pytest.raises(DungeonError):
            await Dungeon(1).use_item('potion')
        assert (await Dungeon(1).use_item('shield'))['run']['is_shielded']

        await dungeon._load()
        dungeon.data['run']['items']['owl'] = 2
        dungeon._start_fight(dungeon.data['run'], 'cyclops')
        dungeon._save()
        await Dungeon(1).attack('quick')
        task = (await Dungeon(1).use_item('owl'))['run']['turn']['task']
        answer = get_task()['answer']
        assert len(task['options']) == 4 and len(task['hint']) == 2
        assert answer not in [task['options'][x] for x in task['hint']]
        with pytest.raises(DungeonError):
            await Dungeon(1).use_item('owl')

        state = await Dungeon(1).answer(task['id'], 'xxx')
        assert state['result']['is_blocked'] and state['run']['hp'] == 4 and not state['run']['is_shielded']
        # A dictation may be replaced if there is no sound
        await Dungeon(1).attack('sound')
        assert await Dungeon(1).get_audio_text() == get_task()['answer']
        assert (await Dungeon(1).mute())['run']['turn']['task']['type'] == 'write'
        assert len(words) == 30
    asyncio.run(run())


def test_llm_is_broken(game):
    game.is_broken = True

    async def run():
        await add_words()
        state, results, rooms = await play(await Dungeon(1).start())
        assert state['run']['phase'] == 'won'
        assert all(x['answer'].startswith('λέξη') for x in results)
    asyncio.run(run())


def test_slow_llm_and_restart(game, monkeypatch):
    monkeypatch.setattr(greek_dungeon, 'PREPARE_TIMEOUT', 0.01)

    async def run():
        await add_words()
        gate = asyncio.Event()
        make_forms = Dungeon._make_forms

        async def slow(self, *args):
            await gate.wait()
            return await make_forms(self, *args)
        monkeypatch.setattr(Dungeon, '_make_forms', slow)

        dungeon = Dungeon(1)
        await dungeon.start()
        # The bot is restarted, preparation is lost
        [task] = greek_dungeon._preparations.values()
        task.cancel()
        await asyncio.wait([task])
        await asyncio.sleep(0)
        dungeon.data['run'].update(path=[0] * 6, special={})
        dungeon._save()
        state = await Dungeon(1).enter(6, 0)
        assert state['run']['turn']['kind'] == 'word'

        # The tasks are ready in the middle of the fight
        gate.set()
        await asyncio.gather(*greek_dungeon._preparations.values())
        await Dungeon(1).attack('quick')
        task = get_task()
        state = await Dungeon(1).answer(task['id'], task['answer'])
        assert state['run']['turn']['kind'] == 'form' and state['run']['monster']['hp'] == 9
    asyncio.run(run())


def test_words_disappear_during_a_run(game):
    async def run():
        words = await add_words(8)
        dungeon = Dungeon(1)
        await dungeon.start()
        dungeon._start_fight(dungeon.data['run'], 'satyr')
        dungeon._save()
        current = dungeon.data['run']['turn']['word_id']
        await dungeon.manager.mark_as_learned(current)
        state = await Dungeon(1).get_state()
        assert state['run']['phase'] == 'fight'
        await Dungeon(1).attack('write')
        assert get_task()
        for word in words:
            await dungeon.manager.delete_word(word.id)
        assert (await Dungeon(1).get_state())['run'] is None
        with pytest.raises(DungeonError):
            await Dungeon(1).start()
    asyncio.run(run())


def test_api(game, monkeypatch, tmp_path):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    import greek_learning_module
    monkeypatch.setattr(greek_learning_module, 'validate_init_data', lambda data: {'id': int(data)} if data else None)
    sound = tmp_path / 'a.mp3'
    sound.write_bytes(b'mp3')
    texts = []

    async def generate_speech(self, text, language='auto'):
        texts.append(text)
        return {'type': 'file', 'path': str(sound)} if len(texts) == 1 else None
    monkeypatch.setattr(greek_learning.GreekLearningManager, 'generate_speech', generate_speech)

    async def run():
        await add_words()
        app = web.Application()
        greek_learning_module.GreekWebApp(None, app)
        async with TestClient(TestServer(app)) as client:
            url, headers = '/greek/api/dungeon', {'X-Telegram-Init-Data': '1'}
            for method, path in (('GET', ''), ('GET', '/audio'), ('POST', '/start')):
                assert (await client.request(method, url + path)).status == 401
            state = await (await client.get(url, headers=headers)).json()
            assert state['run'] is None and state['words'] == 30

            async def post(action, **data):
                response = await client.post(f'{url}/{action}', headers=headers, json=data)
                return response.status, await response.json()

            assert (await post('attack', attack='quick'))[0] == 409
            assert (await post('dance'))[0] == 404
            assert (await post('start'))[0] == 200
            for data in ({}, {'floor': '0', 'room': 0}, {'floor': 0, 'room': True}):
                assert (await post('enter', **data))[0] == 400
            for floor, room in ((1, 0), (0, 5), (0, -1)):
                assert (await post('enter', floor=floor, room=room))[0] == 409
            assert (await post('enter', floor=0, room=0))[0] == 200
            assert (await client.get(f'{url}/audio', headers=headers)).status == 409
            assert (await post('attack', attack='sound'))[0] == 200
            response = await client.get(f'{url}/audio', headers=headers)
            assert await response.read() == b'mp3' and response.headers['Cache-Control'] == 'no-store'
            assert texts == [get_task()['answer']]
            assert (await client.get(f'{url}/audio', headers=headers)).status == 500
            status, state = await post('answer', task_id=get_task()['id'], answer=texts[0])
            assert status == 200 and state['result']['check'] == 'exact'
    asyncio.run(run())
