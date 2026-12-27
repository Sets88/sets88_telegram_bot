import asyncio
import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from lib import greek_dungeon, greek_learning, greek_talk, quiz, user_settings
from lib.greek_dungeon import Dungeon
from lib.greek_learning import MAX_SRS_INTERVAL, ExerciseDirection, GreekLearningManager, Word, calculate_srs, is_review_due
from lib.quiz import Quiz, QuizManager


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(user_settings, 'SETTINGS_PATH', str(tmp_path / 'user_settings'))
    monkeypatch.setattr(user_settings, '_cache', {})
    for module in (greek_learning, quiz):
        monkeypatch.setattr(module, '__file__', str(tmp_path / 'lib' / 'x.py'))
    return tmp_path


def slow_down(monkeypatch, cls, *names):
    """Reading really waits, as if it was done in a thread"""
    for name in names:
        method = getattr(cls, name)

        async def wrapper(self, *args, method=method):
            result = await method(self, *args)
            await asyncio.sleep(.001)
            return result
        monkeypatch.setattr(cls, name, wrapper)


def in_days(days):
    return (datetime.utcnow() + timedelta(days=days)).isoformat() + 'Z'


def get_days(next_review):
    return round((datetime.fromisoformat(next_review.rstrip('Z')) - datetime.utcnow()).total_seconds() / 86400)


# Schedule

def test_interval_grows_only_in_time():
    word = {}
    intervals = []
    for _ in range(12):
        calculate_srs(word, 5)
        intervals.append(word['srs_interval'])
        before = dict(word)
        assert calculate_srs(word, 5) == before and calculate_srs(word, 3) == before
        word['srs_next_review'] = in_days(-1)
    assert intervals[:3] == [4, 8, round(round(8 * 2.8) * 1.3)]
    assert intervals == sorted(intervals) and intervals[-1] == MAX_SRS_INTERVAL

    good = calculate_srs({}, 3)
    assert good['srs_interval'] == 3
    good['srs_next_review'] = in_days(0)
    assert calculate_srs(good, 3)['srs_interval'] == 6


def test_again_works_before_the_time():
    word = {'srs_interval': 30, 'srs_ease_factor': 2.5, 'srs_repetitions': 4, 'srs_next_review': in_days(20)}
    calculate_srs(word, 0)
    assert (word['srs_interval'], word['srs_repetitions'], word['srs_ease_factor']) == (1, 0, 2.3)
    assert get_days(word['srs_next_review']) == 1


@pytest.mark.parametrize('rating', (0, 3, 5))
def test_inflated_schedule(files, rating):
    async def run():
        manager = GreekLearningManager(1)
        words = [Word.create(x, x, 'noun') for x in 'αβγ']
        for word, interval, rated in zip(words, (19453, 2_000_000, 400), (0, 0, -380)):
            word.srs_repetitions, word.srs_interval, word.srs_next_review = 9, interval, in_days(interval + rated)
        await manager.add_words(words)

        # The word was rated just now, so it comes in a year and not in half a century
        loaded = await manager.load_words()
        assert [x.srs_interval for x in loaded] == [MAX_SRS_INTERVAL] * 3
        assert [get_days(x.srs_next_review) for x in loaded] == [365, 365, -15]
        assert [is_review_due(x.srs_next_review) for x in loaded] == [False, False, True]

        for word in words:
            schedule = await manager.update_word_srs(word.id, rating)
            assert schedule['srs_interval'] == (MAX_SRS_INTERVAL if rating else 1)
        assert await manager.update_word_srs('unknown', rating) is None

    asyncio.run(run())


def test_dungeon_uses_the_same_schedule(files):
    async def run():
        manager = GreekLearningManager(1)
        word = Word.create('λέξη', 'word', 'noun')
        await manager.add_words([word])
        await manager.record_answer(word.id, True, 5)
        [first] = await manager.load_words()
        assert not greek_dungeon.is_due(first)
        await manager.record_answer(word.id, True, 5)
        [second] = await manager.load_words()
        assert second.srs_next_review == first.srs_next_review and second.exercise_count == 2

    asyncio.run(run())


# Simultaneous requests, every one has its own manager

def test_no_lost_words_and_statistics(files, monkeypatch):
    slow_down(monkeypatch, GreekLearningManager, 'load_words', 'load_learned_words', 'load_stats')

    async def run():
        words = [Word.create(f'λέξη{i}', f'word{i}', 'noun') for i in range(6)]
        await asyncio.gather(*(GreekLearningManager(1).add_words([x]) for x in words))
        ids = [x.id for x in words]
        await asyncio.gather(
            GreekLearningManager(1).mark_as_learned(ids[0]),
            GreekLearningManager(1).delete_word(ids[1]),
            GreekLearningManager(1).update_word(ids[2], {'lists': ['a']}),
            GreekLearningManager(1).update_word_srs(ids[2], 3),
            *(GreekLearningManager(1).update_word_stats(ids[2], True) for _ in range(5)),
            *(GreekLearningManager(1).record_answer(ids[3], True) for _ in range(5)),
            *(GreekLearningManager(1).update_user_stats(ExerciseDirection.GREEK_TO_RUSSIAN, True) for _ in range(5)),
        )
        manager = GreekLearningManager(1)
        left = {x.id: x for x in await manager.load_words()}
        assert set(left) == set(ids[2:])
        assert (left[ids[2]].lists, left[ids[2]].exercise_count, left[ids[2]].srs_interval) == (['a'], 5, 3)
        assert left[ids[3]].exercise_count == 5
        assert [x.id for x in await manager.load_learned_words()] == [ids[0]]
        assert (await manager.load_stats()).total_exercises == 5

    # Locks belong to an event loop, the next one gets its own
    asyncio.run(asyncio.wait_for(run(), 20))
    (files / 'greek_words' / '1.json').unlink()
    (files / 'greek_learned' / '1.json').unlink()
    (files / 'greek_stats' / '1.json').unlink()
    asyncio.run(asyncio.wait_for(run(), 20))


def test_custom_word_is_added_once(files, monkeypatch):
    slow_down(monkeypatch, GreekLearningManager, 'load_words')

    async def ask(model, prompt):
        await asyncio.sleep(0)
        return '{"greek": "γάτα", "translation": "cat", "word_type": "noun"}'

    monkeypatch.setattr(greek_learning, 'claude_instance', SimpleNamespace(ask=ask))

    async def run():
        results = await asyncio.gather(*(GreekLearningManager(1).add_custom_word('γάτα') for _ in range(3)))
        assert sorted(x['success'] for x in results) == [False, False, True]
        assert len(await GreekLearningManager(1).load_words()) == 1

    asyncio.run(asyncio.wait_for(run(), 20))


def test_dungeon_moves_one_after_another(files, monkeypatch):
    slow_down(monkeypatch, GreekLearningManager, 'load_words')
    monkeypatch.setattr(Dungeon, '_prepare', lambda self, run: None)

    async def run():
        await GreekLearningManager(1).add_words([Word.create(f'λέξη{i}', f'word{i}', 'noun') for i in range(10)])
        await Dungeon(1).start()
        path = Dungeon(1).path
        with open(path, encoding='utf-8') as fh:
            data = json.load(fh)
        data['run'].update(phase='merchant', gold=36)
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(data, fh)
        await asyncio.gather(*(Dungeon(1).buy('potion') for _ in range(3)))
        run = (await Dungeon(1).get_state())['run']
        assert run['gold'] == 0 and run['items']['potion'] == 4

    asyncio.run(asyncio.wait_for(run(), 20))


def test_word_of_a_talk_is_added_once(files, monkeypatch):
    slow_down(monkeypatch, GreekLearningManager, 'load_words')

    async def run():
        talk = greek_talk.Talk(1)
        talk._save({
            'id': 'x', 'phase': 'review', 'level': 'A2', 'messages': [],
            'review': {'words': [{'greek': x, 'translation': x, 'type': 'noun', 'is_added': False} for x in ('γάτα', 'σκύλος')]}
        })
        await asyncio.gather(*(greek_talk.Talk(1).add_word(x) for x in (0, 1, 0)))
        assert all(x['is_added'] for x in greek_talk.Talk(1)._load()['review']['words'])
        assert len(await GreekLearningManager(1).load_words()) == 2

    asyncio.run(asyncio.wait_for(run(), 20))


def test_quiz_generation_keeps_results(files, monkeypatch):
    slow_down(monkeypatch, QuizManager, 'load_quiz')

    async def make(self, chunk, count, *args):
        await asyncio.sleep(.002)
        return [quiz.QuizQuestion.create(chunk[:20], ['a', 'b', 'c', 'd'], 0, '')]

    monkeypatch.setattr(QuizManager, '_generate_chunk', make)
    content = '\n\n'.join(f'# Part {i}\n\n' + f'text{i} ' * 300 for i in range(6))

    async def run():
        created = await QuizManager(1).create_quiz('title', content)
        await asyncio.gather(
            QuizManager(1).generate(created.id, content), *(QuizManager(1).record_result(created.id, x, 5) for x in range(5))
        )
        done = await QuizManager(1).load_quiz(created.id)
        assert isinstance(done, Quiz) and done.status == 'ready'
        assert done.chunks_done == done.chunks_total > 1 and done.attempts == 5 and done.best_score == 4

        # A deleted quiz doesn't come back
        other = await QuizManager(1).create_quiz('title', content)
        job = asyncio.create_task(QuizManager(1).generate(other.id, content))
        await asyncio.sleep(.003)
        assert await QuizManager(1).delete_quiz(other.id)
        await job
        assert await QuizManager(1).load_quiz(other.id) is None

    asyncio.run(asyncio.wait_for(run(), 20))


# Forms of words

def test_forms_are_requested_once_and_not_all_at_once(files, monkeypatch):
    active = SimpleNamespace(now=0, most=0, count=0)

    async def ask(model, prompt):
        active.now += 1
        active.count += 1
        active.most = max(active.most, active.now)
        await asyncio.sleep(.01)
        active.now -= 1
        return '[{"label": "Lemma", "greek": "x", "translation": "y"}]'

    monkeypatch.setattr(greek_learning, 'claude_instance', SimpleNamespace(ask=ask))

    async def run():
        same = await asyncio.gather(*(GreekLearningManager(x % 3 + 1).generate_word_forms('τρώω', 'eat', 'verb') for x in range(9)))
        assert active.count == 1 and all(x == same[0] and x for x in same)

        await asyncio.gather(*(GreekLearningManager(1).generate_word_forms(f'λέξη{i}', '', 'verb') for i in range(12)))
        assert active.count == 13 and active.most == greek_learning.MAX_FORM_REQUESTS

    asyncio.run(asyncio.wait_for(run(), 20))
