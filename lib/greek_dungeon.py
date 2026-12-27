"""
Labyrinth: a role-playing game made of the words the user learns

A run is a map of floors with a choice of rooms and a boss at the end. A turn of a fight is an exercise: the harder
the exercise, the stronger the hit. The state is kept in a file, so a run may be continued later. Answers never leave
the server before the turn is over
"""
import asyncio
import functools
import json
import os
import random
import re
import unicodedata
import uuid
from typing import Any, Callable

import config
from logger import logger
from lib import greek_learning
from lib.greek_learning import LEVEL_GUIDES, ExerciseDirection, GreekLearningManager, Word, get_file_lock, is_review_due
from lib.storage import write_json
from lib.utils import parse_json_answer


MIN_WORDS = 8
RUN_WORDS = 24
NEW_WORDS = 8           # New words of a run, if there is something to repeat
RETRY_AFTER = 3         # A word with a mistake comes back after so many others
PREPARE_TIMEOUT = 40    # Seconds, tasks made by LLM are replaced with the usual ones after it
BOSS_WORDS = 4
PHRASES = 5

START_HP = 5
MAX_HP = 9
WIN_XP = 50
REPEAT_XP = 2           # For a word it is too early to repeat, so easy words can't be farmed

# hits: damage of the hero by an attack, on top of the usual one. bite: hearts lost by a mistake
MONSTERS: dict[str, dict[str, Any]] = {
    'satyr': {'name': 'Satyr', 'hp': 4, 'gold': 10, 'trait': 'Steals 3 gold when you make a mistake', 'steals': 3},
    'harpy': {'name': 'Harpy', 'hp': 4, 'gold': 10, 'trait': 'Too fast: a quick strike hits for 1 more',
              'hits': {'quick': 1}},
    'siren': {'name': 'Siren', 'hp': 6, 'gold': 14, 'trait': 'Listen to her: a sound strike hits for 1 more',
              'hits': {'sound': 1}},
    'cyclops': {'name': 'Cyclops', 'hp': 7, 'gold': 20, 'trait': 'A mistake costs 2 hearts', 'bite': 2},
    'sphinx': {'name': 'Sphinx', 'hp': 6, 'gold': 20, 'trait': 'Asks riddles: put a phrase together'},
}

# forms: labels of word forms the boss asks for, see *_FORM_LABELS
BOSSES: dict[str, dict[str, Any]] = {
    'minotaur': {'name': 'Minotaur', 'hp': 10, 'trait': 'Lives in the past: verbs in the aorist',
                 'word_type': 'verb', 'forms': ('Aorist / ',)},
    'medusa': {'name': 'Medusa', 'hp': 10, 'trait': 'Whose stone is it? Nouns in the genitive',
               'word_type': 'noun', 'forms': ('Genitive ',)},
    'hydra': {'name': 'Hydra', 'hp': 10, 'trait': 'Cut one head, get two: nouns in the plural',
              'word_type': 'noun', 'forms': ('Nominative plural', 'Accusative plural')},
}

ATTACKS = {
    'quick': {'damage': 1, 'xp': 5},    # Choose from four
    'sound': {'damage': 2, 'xp': 8},    # Dictation
    'write': {'damage': 3, 'xp': 12},
    'phrase': {'damage': 2, 'xp': 12},  # Put words of a phrase in order
}

ITEMS = {
    'potion': {'price': 12},  # +2 hearts
    'owl': {'price': 10},     # A hint
    'shield': {'price': 18},  # The next mistake costs nothing
}


class DungeonError(Exception):
    """The text is shown to the user"""


# ========== Texts ==========

def normalize(text: str) -> str:
    """Case, punctuation and the article don't matter"""
    text = unicodedata.normalize('NFC', text).lower().replace('ς', 'σ')
    text = ' '.join(re.sub(r'[^\w\s]|_', ' ', text).split())
    return re.sub(r'^(ο|η|το|οι|τα|του|τησ|των|τον|την|τη|τουσ|τισ)\s+(?=\S)', '', text)


def strip_accents(text: str) -> str:
    return ''.join(x for x in unicodedata.normalize('NFD', text) if not unicodedata.combining(x))


def split_variants(text: str) -> list[str]:
    """Several translations or spellings may be kept in one field"""
    text = re.sub(r'\([^)]*\)', ' ', text)
    return [x.strip() for x in re.split(r'[,/;]', text) if x.strip()]


def is_one_typo(first: str, second: str) -> bool:
    """One letter is changed, missing or extra, or two neighbours are swapped"""
    if first == second or abs(len(first) - len(second)) > 1:
        return False
    start = 0
    while start < min(len(first), len(second)) and first[start] == second[start]:
        start += 1
    first, second = first[start:], second[start:]
    return (first[1:] == second[1:] or first[1:] == second or first == second[1:]
            or (first[:2] == second[1::-1] and first[2:] == second[2:]))


def check_spelling(answer: str, expected: list[str], allow_typo: bool) -> str:
    """'exact', 'accent' (only accents are wrong), 'typo' or 'wrong'"""
    answer = normalize(answer)
    expected = [normalize(x) for x in expected]
    if answer in expected:
        return 'exact'
    answer, expected = strip_accents(answer), [strip_accents(x) for x in expected]
    if answer in expected:
        return 'accent'
    if allow_typo and any(len(x) >= 5 and is_one_typo(answer, x) for x in expected):
        return 'typo'
    return 'wrong'


# ========== Words ==========

def is_seen(word: Word) -> bool:
    return bool(word.exercise_count or word.srs_next_review)


def is_due(word: Word) -> bool:
    """New words are always due"""
    return is_review_due(word.srs_next_review)


def is_hard(word: Word) -> bool:
    if not is_seen(word):
        return False
    return word.srs_ease_factor < 2.3 or (word.exercise_count >= 2 and word.correct_count / word.exercise_count < 0.6)


def get_word_mark(word: Word) -> str:
    if not is_seen(word):
        return 'new'
    if is_hard(word):
        return 'hard'
    return 'strong' if word.srs_repetitions >= 3 else 'familiar'


def pick_words(words: list[Word], count: int = RUN_WORDS, new_count: int = NEW_WORDS) -> list[Word]:
    """Words it is time to repeat (hard ones first) and some new ones. If it is not enough, the next in the schedule"""
    seen = [x for x in words if is_seen(x)]
    new = [x for x in words if not is_seen(x)]
    random.shuffle(new)
    due = sorted((x for x in seen if is_due(x)), key=lambda x: (not is_hard(x), x.srs_next_review or ''))
    later = sorted((x for x in seen if not is_due(x)), key=lambda x: x.srs_next_review)

    new_count = min(new_count, len(new))
    main = due[:count - new_count] + new[:new_count]
    random.shuffle(main)
    return (main + later + new[new_count:])[:count]


# ========== Game ==========

def get_level(xp: int) -> int:
    """100 XP for the second level, 200 more for the third one and so on"""
    level = 1
    while xp >= get_level_xp(level + 1):
        level += 1
    return level


def get_level_xp(level: int) -> int:
    return 50 * level * (level - 1)


def get_max_hp(xp: int) -> int:
    return min(MAX_HP, START_HP + (get_level(xp) - 1) // 2)


def is_sound_available() -> bool:
    return bool(config.REPLICATE_API_KEY)


def make_floors(boss: str) -> list[list[str]]:
    easy = ['satyr', 'harpy'] + (['siren'] if is_sound_available() else [])
    hard = ['cyclops', 'sphinx']

    def shuffled(rooms: list[str]) -> list[str]:
        return random.sample(rooms, len(rooms))

    return [
        random.sample(easy, 2),
        shuffled([random.choice(easy), random.choice(hard)]),
        shuffled(['chest', random.choice(easy)]),
        shuffled(hard),
        shuffled(['altar', 'merchant']),
        shuffled([random.choice(easy), random.choice(hard)]),
        [boss],
    ]


# Tasks of LLM are being made for these runs: run id -> task
_preparations: dict[str, asyncio.Task] = {}


def exclusive(method: Callable[..., Any]) -> Callable[..., Any]:
    """From loading to saving nobody else changes the file. Such methods must not call each other or wait for LLM"""
    @functools.wraps(method)
    async def wrapper(self: 'Dungeon', *args: Any) -> Any:
        async with get_file_lock(self.path):
            return await method(self, *args)
    return wrapper


class Dungeon:
    def __init__(self, user_id: int):
        self.manager = GreekLearningManager(user_id)
        self.path = os.path.abspath(os.path.join(
            os.path.dirname(greek_learning.__file__), '..', 'greek_dungeon', self.manager._get_filename(user_id)
        ))
        self.data: dict[str, Any] = {}
        self.words: dict[str, Word] = {}

    async def _load(self) -> None:
        self.data = {'xp': 0, 'runs': 0, 'wins': 0, 'trophies': {}, 'run': None}
        try:
            with open(self.path, 'r', encoding='utf-8') as fh:
                self.data.update(json.load(fh))
        except FileNotFoundError:
            pass
        except ValueError as exc:
            logger.error(f'Labyrinth of user {self.manager.user_id} is broken: {exc}')
        self.words = {x.id: x for x in await self.manager.load_words()}

    def _save(self) -> None:
        write_json(self.path, self.data, ensure_ascii=False)

    def _get_run(self, *phases: str) -> dict[str, Any]:
        run = self.data['run']
        if not run or run['phase'] not in phases:
            raise DungeonError('This is not possible now')
        return run

    # ---------- Runs ----------

    @exclusive
    async def get_state(self) -> dict[str, Any]:
        await self._load()
        run = self.data['run']
        # The word could be learned or deleted in the meantime
        if run and run['phase'] == 'fight' and self._is_turn_broken(run):
            try:
                self._next_turn(run)
            except DungeonError:
                self.data['run'] = None
            self._save()
        return self._view()

    def _is_turn_broken(self, run: dict[str, Any]) -> bool:
        return run['turn']['word_id'] not in self.words

    @exclusive
    async def start(self) -> dict[str, Any]:
        await self._load()
        if len(self.words) < MIN_WORDS:
            raise DungeonError(f'The labyrinth needs {MIN_WORDS} words to learn, you have {len(self.words)}')

        # The boss which was beaten less than the others
        types = {x.word_type for x in self.words.values()}
        bosses = [x for x in BOSSES if BOSSES[x]['word_type'] in types] or list(BOSSES)
        random.shuffle(bosses)
        boss = min(bosses, key=lambda x: self.data['trophies'].get(x, 0))

        max_hp = get_max_hp(self.data['xp'])
        self.data['runs'] += 1
        self.data['run'] = run = {
            'id': uuid.uuid4().hex,
            'phase': 'map',
            'floors': make_floors(boss),
            'path': [],          # Chosen room of every passed floor
            'hp': max_hp,
            'max_hp': max_hp,
            'gold': 0,
            'items': {'potion': 1, 'owl': 1, 'shield': 0},
            'queue': [x.id for x in pick_words(list(self.words.values()))],
            'special': {},       # Tasks made by LLM: 'forms' and 'phrases'
            'monster': None,
            'turn': None,
            'stats': {'correct': 0, 'mistakes': [], 'xp': 0},
        }
        self._save()
        self._prepare(run)
        return self._view()

    @exclusive
    async def give_up(self) -> dict[str, Any]:
        await self._load()
        self.data['run'] = None
        self._save()
        return self._view()

    async def _load_room(self, floor: int, room_index: int) -> tuple[dict[str, Any], str]:
        await self._load()
        run = self._get_run('map')
        rooms = run['floors'][len(run['path'])]
        if floor != len(run['path']) or room_index not in range(len(rooms)):
            raise DungeonError('This room is closed')
        return run, rooms[room_index]

    async def enter(self, floor: int, room_index: int) -> dict[str, Any]:
        # Without the lock: the tasks which are waited for are saved to the same file
        run, room = await self._load_room(floor, room_index)
        special = 'forms' if room in BOSSES else 'phrases' if room == 'sphinx' else None
        if special and special not in run['special']:
            await self._wait_for_preparation(run)
        return await self._enter(floor, room_index)

    @exclusive
    async def _enter(self, floor: int, room_index: int) -> dict[str, Any]:
        run, room = await self._load_room(floor, room_index)
        run['path'].append(room_index)
        reward = None
        if room in MONSTERS or room in BOSSES:
            self._start_fight(run, room)
        elif room == 'chest':
            item = random.choice(list(ITEMS))
            reward = {'room': room, 'gold': random.randint(8, 15), 'item': item}
            run['gold'] += reward['gold']
            run['items'][item] += 1
        elif room == 'altar':
            healed = min(3, run['max_hp'] - run['hp'])
            run['hp'] += healed
            reward = {'room': room, 'hp': healed}
        else:
            run['phase'] = 'merchant'
        self._save()
        return {**self._view(), 'reward': reward}

    @exclusive
    async def buy(self, item: str) -> dict[str, Any]:
        await self._load()
        run = self._get_run('merchant')
        if item not in ITEMS:
            raise DungeonError('No such item')
        if run['gold'] < ITEMS[item]['price']:
            raise DungeonError('Not enough gold')
        run['gold'] -= ITEMS[item]['price']
        run['items'][item] += 1
        self._save()
        return self._view()

    @exclusive
    async def leave_merchant(self) -> dict[str, Any]:
        await self._load()
        self._get_run('merchant')['phase'] = 'map'
        self._save()
        return self._view()

    @exclusive
    async def use_item(self, item: str) -> dict[str, Any]:
        await self._load()
        run = self._get_run('map', 'fight', 'merchant')
        if not run['items'].get(item):
            raise DungeonError('You don’t have it')

        if item == 'potion':
            if run['hp'] >= run['max_hp']:
                raise DungeonError('You are healthy')
            run['hp'] = min(run['max_hp'], run['hp'] + 2)
        elif item == 'shield':
            if run.get('is_shielded'):
                raise DungeonError('The shield is already up')
            run['is_shielded'] = True
        elif item == 'owl':
            task = run['phase'] == 'fight' and run['turn']['task']
            if not task:
                raise DungeonError('Choose a strike first')
            if task['hint']:
                raise DungeonError('The owl has already helped')
            task['hint'] = self._make_hint(task)
        else:
            raise DungeonError('No such item')
        run['items'][item] -= 1
        self._save()
        return self._view()

    @staticmethod
    def _make_hint(task: dict[str, Any]) -> Any:
        if task['type'] == 'quick':
            wrong = [i for i, x in enumerate(task['options']) if x != task['answer']]
            return random.sample(wrong, max(0, len(wrong) - 1))
        if task['type'] == 'phrase':
            return ' '.join(task['answer'].split()[:2]) + ' …'
        return task['answer'][:(len(task['answer']) + 1) // 2] + '…'

    # ---------- Fight ----------

    def _start_fight(self, run: dict[str, Any], kind: str) -> None:
        hp = (MONSTERS.get(kind) or BOSSES[kind])['hp']
        # A monster feeds on the mistakes of the user
        rage = 0
        if kind in MONSTERS:
            rage = min(2, sum(is_hard(self.words[x]) for x in run['queue'][:4] if x in self.words))
        run['phase'] = 'fight'
        run['monster'] = {'kind': kind, 'hp': hp + rage, 'max_hp': hp + rage, 'rage': rage}
        self._next_turn(run)

    def _next_turn(self, run: dict[str, Any]) -> None:
        kind = run['monster']['kind']
        special = run['special'].get('forms' if kind in BOSSES else 'phrases' if kind == 'sphinx' else '')
        while special:
            source = special.pop(0)
            if source['word_id'] in self.words:
                run['turn'] = {**source, 'source': source, 'task': None}
                if source['kind'] == 'phrase':
                    self._make_task(run, 'phrase')
                return

        run['queue'] = [x for x in run['queue'] if x in self.words]
        if not run['queue']:
            run['queue'] = [x.id for x in pick_words(list(self.words.values()))]
        if not run['queue']:
            raise DungeonError('There are no words to learn left')
        run['turn'] = {'kind': 'word', 'word_id': run['queue'].pop(0), 'task': None}

    def _get_attacks(self, turn: dict[str, Any]) -> list[str]:
        if turn['kind'] == 'phrase':
            return ['phrase']
        if turn['kind'] == 'form':
            return ['quick', 'write']
        return ['quick', 'sound', 'write'] if is_sound_available() else ['quick', 'write']

    @exclusive
    async def attack(self, attack: str) -> dict[str, Any]:
        await self._load()
        run = self._get_run('fight')
        if self._is_turn_broken(run):
            self._next_turn(run)
        elif not run['turn']['task']:
            if attack not in self._get_attacks(run['turn']):
                raise DungeonError('No such strike')
            self._make_task(run, attack)
        self._save()
        return self._view()

    def _make_task(self, run: dict[str, Any], attack: str) -> None:
        turn = run['turn']
        word = self.words[turn['word_id']]
        task: dict[str, Any] = {'id': uuid.uuid4().hex, 'type': attack, 'hint': None}
        greek = split_variants(word.greek) or [word.greek]

        if turn['kind'] == 'phrase':
            tiles = turn['answer'].split()
            while len(set(tiles)) > 1 and tiles == turn['answer'].split():
                random.shuffle(tiles)
            task.update(prompt=turn['translation'], tiles=tiles, answer=turn['answer'], accepted=turn['accepted'])
        elif turn['kind'] == 'form':
            task.update(
                prompt=word.greek, prompt_language='greek', label=turn['label'], note=turn['translation'],
                answer=turn['answer'], accepted=turn['accepted']
            )
            if attack == 'quick':
                others = random.sample(turn['others'], min(3, len(turn['others'])))
                task['options'] = random.sample([turn['answer'], *others], len(others) + 1)
                task['options_language'] = 'greek'
        elif attack == 'quick':
            # New words are shown in Greek, it is easier
            to_greek = is_seen(word) and random.random() < 0.5
            field = 'greek' if to_greek else 'russian'
            answer = getattr(word, field)
            task.update(
                prompt=word.russian if to_greek else word.greek,
                prompt_language='translation' if to_greek else 'greek',
                answer=answer, accepted=[answer],
                options=random.sample(options := [answer, *self._get_wrong_options(word, field)], len(options)),
                options_language='greek' if to_greek else 'translation'
            )
        else:
            task.update(prompt=word.russian, prompt_language='translation', answer=greek[0], accepted=greek)
        turn['task'] = task

    def _get_wrong_options(self, word: Word, field: str) -> list[str]:
        translations = {x.lower() for x in split_variants(word.russian)}
        texts = {getattr(word, field)}
        same_type, others = [], []
        for other in random.sample(list(self.words.values()), len(self.words)):
            text = getattr(other, field)
            # A synonym is also a right answer
            if text in texts or translations & {x.lower() for x in split_variants(other.russian)}:
                continue
            texts.add(text)
            (same_type if other.word_type == word.word_type else others).append(text)
        return (same_type + others)[:3]

    @exclusive
    async def mute(self) -> dict[str, Any]:
        """The sound can't be played, so the word has to be written by its translation"""
        await self._load()
        run = self._get_run('fight')
        task = run['turn']['task']
        if not task or task['type'] != 'sound':
            raise DungeonError('This is not possible now')
        task['type'] = 'write'
        self._save()
        return self._view()

    async def get_audio_text(self) -> str:
        await self._load()
        task = self._get_run('fight')['turn']['task']
        if not task or task['type'] != 'sound':
            raise DungeonError('This is not possible now')
        return task['answer']

    @exclusive
    async def answer(self, task_id: str, answer: str) -> dict[str, Any]:
        await self._load()
        run = self._get_run('fight')
        turn, task = run['turn'], run['turn']['task']
        if not task or task['id'] != task_id:
            raise DungeonError('This turn is over')
        if self._is_turn_broken(run):
            self._next_turn(run)
            self._save()
            return {**self._view(), 'result': None}

        word = self.words[turn['word_id']]
        check = self._check(turn, task, word, answer)
        is_correct = check != 'wrong'
        monster = run['monster']
        traits = MONSTERS.get(monster['kind'], {})
        result: dict[str, Any] = {
            'check': check, 'answer': task['answer'], 'word_id': word.id, 'greek': word.greek, 'russian': word.russian,
            'damage': 0, 'xp': 0, 'hearts': 0, 'stolen': 0, 'is_blocked': False, 'gold': 0, 'is_level_up': False
        }
        if turn['kind'] == 'phrase':
            result['translation'] = turn['translation']

        if is_correct:
            attack = ATTACKS[task['type']]
            damage = 1 if check == 'typo' else attack['damage'] + traits.get('hits', {}).get(task['type'], 0)
            result['damage'] = min(damage, monster['hp'])
            monster['hp'] -= result['damage']
            if turn['kind'] == 'word' and not is_due(word):
                result['xp'] = REPEAT_XP
            else:
                result['xp'] = ATTACKS['quick']['xp'] if check == 'typo' else attack['xp']
            run['stats']['correct'] += 1
        elif run.pop('is_shielded', False):
            result['is_blocked'] = True
        else:
            result['hearts'] = min(run['hp'], traits.get('bite', 1))
            run['hp'] -= result['hearts']
            result['stolen'] = min(run['gold'], traits.get('steals', 0))
            run['gold'] -= result['stolen']

        if not is_correct and word.greek not in run['stats']['mistakes']:
            run['stats']['mistakes'].append(word.greek)
        self._put_back(run, turn, word, check)
        await self._record(turn, task, word, check)

        if monster['hp'] <= 0:
            self._finish_fight(run, monster['kind'], result)
        elif run['hp'] <= 0:
            run['phase'] = 'lost'
        else:
            self._next_turn(run)

        level = get_level(self.data['xp'])
        self.data['xp'] += result['xp']
        run['stats']['xp'] += result['xp']
        result['is_level_up'] = get_level(self.data['xp']) > level
        self._save()
        return {**self._view(), 'result': result}

    def _check(self, turn: dict[str, Any], task: dict[str, Any], word: Word, answer: str) -> str:
        if task['type'] == 'quick':
            return 'exact' if answer == task['answer'] else 'wrong'
        if task['type'] == 'phrase':
            return 'exact' if normalize(answer) in [normalize(x) for x in task['accepted']] else 'wrong'

        # The ending is the point of a form, so a typo there is a mistake
        check = check_spelling(answer, task['accepted'], allow_typo=turn['kind'] == 'word')
        if check == 'exact' or task['type'] != 'write' or turn['kind'] != 'word':
            return check
        translations = {x.lower() for x in split_variants(word.russian)}
        for other in self.words.values():
            if other.id != word.id and translations & {x.lower() for x in split_variants(other.russian)} \
                    and check_spelling(answer, split_variants(other.greek), False) != 'wrong':
                return 'synonym'
        return check

    @staticmethod
    def _put_back(run: dict[str, Any], turn: dict[str, Any], word: Word, check: str) -> None:
        """Mistakes and new words are asked once more in the same run"""
        if turn['kind'] != 'word':
            if check == 'wrong':
                run['special']['forms' if turn['kind'] == 'form' else 'phrases'].insert(RETRY_AFTER, turn['source'])
        elif check in ('wrong', 'typo', 'synonym') or not is_seen(word):
            run['queue'].insert(RETRY_AFTER, word.id)

    async def _record(self, turn: dict[str, Any], task: dict[str, Any], word: Word, check: str) -> None:
        is_correct = check != 'wrong'
        rating = None
        # A form or a phrase tells little about the word itself, it could be built without knowing the meaning
        if turn['kind'] == 'word' and check not in ('typo', 'synonym'):
            if not is_correct:
                rating = 0
            elif is_due(word):
                rating = 5 if task['type'] == 'write' and not task['hint'] else 3
        await self.manager.record_answer(word.id, is_correct, rating)
        is_to_translation = task.get('options_language') == 'translation'
        await self.manager.update_user_stats(
            ExerciseDirection.GREEK_TO_RUSSIAN if is_to_translation else ExerciseDirection.RUSSIAN_TO_GREEK, is_correct
        )

    def _finish_fight(self, run: dict[str, Any], kind: str, result: dict[str, Any]) -> None:
        run['turn'] = None
        if kind in BOSSES:
            run['phase'] = 'won'
            result['xp'] += WIN_XP
            self.data['wins'] += 1
            self.data['trophies'][kind] = self.data['trophies'].get(kind, 0) + 1
            return
        result['gold'] = MONSTERS[kind]['gold'] + 5 * run['monster']['rage']
        run['gold'] += result['gold']
        run['phase'] = 'map'

    # ---------- Tasks made by LLM ----------

    def _prepare(self, run: dict[str, Any]) -> asyncio.Task:
        run_id = run['id']
        if run_id not in _preparations:
            task = asyncio.create_task(self._make_special(run))
            _preparations[run_id] = task
            task.add_done_callback(lambda _: _preparations.pop(run_id, None))
        return _preparations[run_id]

    async def _wait_for_preparation(self, run: dict[str, Any]) -> None:
        # The bot could be restarted since the start of the run
        try:
            await asyncio.wait_for(asyncio.shield(self._prepare(run)), PREPARE_TIMEOUT)
        except asyncio.TimeoutError:
            logger.warning('Tasks for the labyrinth are not ready in time')

    async def _make_special(self, run: dict[str, Any]) -> None:
        words = [self.words[x] for x in run['queue'] if x in self.words]
        words += random.sample(rest := [x for x in self.words.values() if x not in words], len(rest))
        jobs = {'forms': self._make_forms(run['floors'][-1][0], words)}
        if any('sphinx' in x for x in run['floors']):
            jobs['phrases'] = self._make_phrases(words)

        async def make(name: str, job: Any) -> None:
            try:
                tasks = await job
            except Exception as exc:
                logger.error(f'Labyrinth: {name} are not made: {exc}')
                tasks = []
            # The run has moved on since then
            dungeon = Dungeon(self.manager.user_id)
            dungeon.path = self.path
            await dungeon._add_special(run['id'], name, tasks)

        await asyncio.gather(*(make(name, job) for name, job in jobs.items()))

    @exclusive
    async def _add_special(self, run_id: str, name: str, tasks: list[dict[str, Any]]) -> None:
        await self._load()
        run = self.data['run']
        if run and run['id'] == run_id and name not in run['special']:
            run['special'][name] = tasks
            self._save()

    async def _make_forms(self, boss: str, words: list[Word]) -> list[dict[str, Any]]:
        info = BOSSES[boss]
        words = [x for x in words if x.word_type == info['word_type'] and len(x.greek.split()) == 1][:BOSS_WORDS]
        tables = await asyncio.gather(
            *(self.manager.generate_word_forms(x.greek, x.russian, x.word_type) for x in words), return_exceptions=True
        )
        result = []
        for word, forms in zip(words, tables):
            if isinstance(forms, BaseException):
                logger.error(f'Labyrinth: no forms of {word.greek}: {forms}')
                continue
            forms = [(x['label'], x['greek'].strip(), x['russian'].strip()) for x in forms if x['greek'].strip()]
            asked = [x for x in forms if x[0].startswith(info['forms']) and normalize(x[1]) != normalize(word.greek)]
            for label, greek, translation in random.sample(asked, min(2, len(asked))):
                accepted = split_variants(greek) or [greek]
                right = {normalize(x) for x in accepted}
                others = {normalize(x[1]): x[1] for x in forms if not right & {normalize(y) for y in split_variants(x[1])}}
                if len(others) >= 2:
                    result.append({
                        'kind': 'form', 'word_id': word.id, 'label': label, 'translation': translation,
                        'answer': accepted[0], 'accepted': accepted, 'others': list(others.values())
                    })
        random.shuffle(result)
        return result

    async def _make_phrases(self, words: list[Word]) -> list[dict[str, Any]]:
        words = words[:PHRASES]
        level = self.manager.get_level()
        language = self.manager.language
        word_list = '\n'.join(f'{i}. {x.greek} ({x.russian})' for i, x in enumerate(words))
        prompt = f"""A learner of Modern Greek at {level} level (CEFR) puts scrambled words of a phrase in order.
Write one natural Greek phrase for each of these words (translations are in {language}):
{word_list}

Requirements:
1. Each phrase has 4 to 7 words and uses the given word in any form
2. Language: {LEVEL_GUIDES[level].language}
3. No commas, dashes or quotes inside of the phrase
4. "variants" has EVERY other natural order of exactly the same words, or is empty if there is none
5. "translation" is the translation of the phrase into {language}

Format as a valid JSON object:
{{"phrases": [{{"number": 0, "greek": "...", "variants": ["..."], "translation": "..."}}]}}

Respond ONLY with the JSON object, no additional text."""
        content = await greek_learning.claude_instance.ask(greek_learning.DEFAULT_MODEL, prompt)

        result = []
        for phrase in parse_json_answer(content)['phrases']:
            try:
                word = words[int(phrase['number'])]
                # Punctuation and the capital letter would tell where the phrase begins and ends
                greek = re.sub(r'[^\w\s\'’]', '', phrase['greek']).strip()
                greek = greek[:1].lower() + greek[1:]
                translation = phrase['translation'].strip()
                variants = [x for x in phrase.get('variants') or [] if isinstance(x, str)]
            except (KeyError, IndexError, TypeError, ValueError, AttributeError):
                continue
            tiles = sorted(normalize(x) for x in greek.split())
            if not translation or not 3 <= len(tiles) <= 9:
                continue
            accepted = [greek] + [x for x in variants if sorted(normalize(y) for y in x.split()) == tiles]
            result.append({
                'kind': 'phrase', 'word_id': word.id, 'answer': greek, 'accepted': accepted, 'translation': translation
            })
        return result

    # ---------- What the app sees ----------

    def _view(self) -> dict[str, Any]:
        xp = self.data['xp']
        level = get_level(xp)
        return {
            'hero': {
                'level': level,
                'xp': xp - get_level_xp(level),
                'next_xp': get_level_xp(level + 1) - get_level_xp(level),
                'max_hp': get_max_hp(xp),
                'runs': self.data['runs'],
                'wins': self.data['wins'],
                'trophies': [
                    {'kind': x, 'name': BOSSES[x]['name'], 'count': self.data['trophies'].get(x, 0)} for x in BOSSES
                ],
            },
            'words': len(self.words),
            'min_words': MIN_WORDS,
            'due': sum(is_seen(x) and is_due(x) for x in self.words.values()),
            'run': self._view_run(self.data['run']) if self.data['run'] else None,
        }

    def _view_run(self, run: dict[str, Any]) -> dict[str, Any]:
        view = {x: run[x] for x in ('id', 'phase', 'floors', 'path', 'hp', 'max_hp', 'gold', 'items', 'stats')}
        view['is_shielded'] = run.get('is_shielded', False)
        view['prices'] = {x: ITEMS[x]['price'] for x in ITEMS}
        view['rooms'] = {
            x: {'name': info['name'], 'trait': info['trait']} for x, info in {**MONSTERS, **BOSSES}.items()
        }
        if run['monster']:
            view['monster'] = {**run['monster'], **view['rooms'][run['monster']['kind']]}
        if run['phase'] != 'fight':
            return view

        turn, task = run['turn'], run['turn']['task']
        hits = MONSTERS.get(run['monster']['kind'], {}).get('hits', {})
        word = self.words[turn['word_id']]
        view['turn'] = {
            'kind': turn['kind'],
            'mark': get_word_mark(word),
            'attacks': [
                {'name': x, 'damage': ATTACKS[x]['damage'] + hits.get(x, 0)} for x in self._get_attacks(turn)
            ],
            'task': None
        }
        if task:
            view['turn']['task'] = {x: y for x, y in task.items() if x not in ('answer', 'accepted')}
            if task['type'] in ('write', 'sound'):
                view['turn']['task']['length'] = len(task['answer'])
        return view
