"""
Greek Learning Module - Core Business Logic
Manages Greek word learning: storage, OpenAI integration, exercises
"""

import os
import json
import uuid
import asyncio
import random
import re
import hashlib
import weakref
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Callable
from enum import Enum
from random import choice

from logger import logger
from lib import speech_models
from lib.languages import LANGUAGES
from lib.llm import claude_instance
from lib.storage import write_bytes, write_json
from lib.user_settings import get_settings
from lib.utils import parse_json_answer
from replicate.helpers import FileOutput
import aiohttp


DEFAULT_MODEL = "claude-sonnet-5-6"
DEFAULT_SPEECH_MODEL = "speech-2.8-turbo"
MAX_SRS_INTERVAL = 365  # days
SRS_FIELDS = ('srs_interval', 'srs_ease_factor', 'srs_repetitions', 'srs_next_review')
MAX_FORM_REQUESTS = 4  # to LLM at once, for one user

# Event loop -> key -> lock or semaphore. They live only while somebody uses them
_shared: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _get_shared(key: Any, make: Callable[[], Any]) -> Any:
    items = _shared.setdefault(asyncio.get_running_loop(), weakref.WeakValueDictionary())
    item = items.get(key)
    if item is None:
        items[key] = item = make()
    return item


def get_file_lock(path: str) -> asyncio.Lock:
    """
    One lock for everybody who works with the file, managers are created anew for every request. It has to be held
    from reading to writing, and it can't be taken twice by the same task
    """
    return _get_shared(('file', path), asyncio.Lock)


@dataclass(frozen=True)
class LevelGuide:
    """What the model has to know about a language level of the user"""
    vocabulary: str
    language: str
    sentence_length: str = "20-30"


LEVEL_GUIDES: Dict[str, LevelGuide] = {
    "A1": LevelGuide(
        "the most basic words: family, food, numbers, home, simple actions",
        "very simple, short main clauses, mostly present tense",
        "8-15"
    ),
    "A2": LevelGuide("common, practical everyday vocabulary", "simple, clear, everyday language"),
    "B1": LevelGuide(
        "work, travel, health, feelings and opinions; avoid the basic words every beginner knows",
        "connected speech with common subordinate clauses and different tenses"
    ),
    "B2": LevelGuide(
        "abstract notions, society, media, common idioms and collocations; avoid basic everyday words",
        "complex sentences, passive voice, participles and idiomatic expressions"
    ),
    "C1": LevelGuide(
        "less frequent, precise, formal and academic words, idioms; avoid words known at B1 and below",
        "sophisticated syntax, nuanced and formal style, idioms"
    ),
    "C2": LevelGuide(
        "rare, literary and highly specialised words, subtle synonyms, learned expressions of Modern Greek",
        "the language of an educated native speaker: literary or journalistic style, rich idioms"
    ),
}


VERB_FORM_LABELS: list[str] = [
    "Lemma",
    "Present / εγώ", "Present / εσύ", "Present / αυτός",
    "Present / εμείς", "Present / εσείς", "Present / αυτοί",
    "Aorist / εγώ", "Aorist / εσύ", "Aorist / αυτός",
    "Aorist / εμείς", "Aorist / εσείς", "Aorist / αυτοί",
    "Future / εγώ", "Future / εσύ", "Future / αυτός",
    "Future / εμείς", "Future / εσείς", "Future / αυτοί",
    "Imperative singular", "Imperative plural",
    "Participle",
]

NOUN_FORM_LABELS: list[str] = [
    "Lemma",
    "Nominative singular", "Nominative plural",
    "Genitive singular", "Genitive plural",
    "Accusative singular", "Accusative plural",
    "Vocative singular", "Vocative plural",
]

ADJECTIVE_FORM_LABELS: list[str] = [
    "Lemma",
    "Masculine singular", "Masculine plural",
    "Feminine singular", "Feminine plural",
    "Neuter singular", "Neuter plural",
    "Masculine genitive singular", "Feminine genitive singular", "Neuter genitive singular",
    "Masculine accusative singular", "Feminine accusative singular", "Neuter accusative singular",
]


# Greek used to be learned only from Russian. The files of the users and the API still call the translation
# "russian", whatever language it is in.

class ExerciseDirection(Enum):
    """Direction of translation exercise"""
    GREEK_TO_RUSSIAN = "greek_to_russian"
    RUSSIAN_TO_GREEK = "russian_to_greek"


class ExerciseType(Enum):
    """Type of exercise"""
    SENTENCE_CONTEXT = "sentence_context"  # Find word in sentence context (current type)
    MATCHING_CARDS = "matching_cards"      # Match 10 pairs of words


@dataclass
class Word:
    """Represents a Greek word and its translation"""
    id: str
    greek: str
    russian: str
    added_at: str
    level: str = "A2"
    exercise_count: int = 0
    correct_count: int = 0
    word_type: str = ""  # e.g., noun, verb, adjective
    last_practiced: Optional[str] = None
    lists: List[str] = None  # List of list IDs this word belongs to
    srs_interval: int = 1
    srs_ease_factor: float = 2.5
    srs_repetitions: int = 0
    srs_next_review: Optional[str] = None

    def __post_init__(self):
        if self.lists is None:
            self.lists = []

    @staticmethod
    def create(greek: str, russian: str, word_type: str, level: str = "A2") -> "Word":
        """Factory method to create a new word"""
        return Word(
            id=str(uuid.uuid4()),
            greek=greek,
            russian=russian,
            added_at=datetime.utcnow().isoformat() + "Z",
            level=level,
            word_type=word_type
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Word":
        """Create Word from dictionary"""
        known = {f for f in Word.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known}
        return Word(**limit_schedule(filtered))


@dataclass
class LearnedWord:
    """Represents a learned word"""
    id: str
    greek: str
    russian: str
    learned_at: str
    level: str
    total_exercises: int
    total_correct: int
    word_type: str = ""
    lists: List[str] = None  # List of list IDs this word belongs to
    # Kept for the case the word is learned again
    srs_interval: int = 1
    srs_ease_factor: float = 2.5
    srs_repetitions: int = 0
    srs_next_review: Optional[str] = None

    def __post_init__(self):
        if self.lists is None:
            self.lists = []

    @staticmethod
    def from_word(word: Word) -> "LearnedWord":
        """Convert a Word to LearnedWord"""
        return LearnedWord(
            id=word.id,
            greek=word.greek,
            russian=word.russian,
            word_type=word.word_type,
            learned_at=datetime.utcnow().isoformat() + "Z",
            level=word.level,
            total_exercises=word.exercise_count,
            total_correct=word.correct_count,
            lists=word.lists.copy() if word.lists else [],
            srs_interval=word.srs_interval,
            srs_ease_factor=word.srs_ease_factor,
            srs_repetitions=word.srs_repetitions,
            srs_next_review=word.srs_next_review
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "LearnedWord":
        """Create LearnedWord from dictionary"""
        return LearnedWord(**limit_schedule(dict(data)))


def limit_schedule(word_dict: dict) -> dict:
    """Intervals used to grow without a limit, such words would never come back. Modifies word_dict in-place"""
    extra = (word_dict.get('srs_interval') or 0) - MAX_SRS_INTERVAL
    if extra > 0:
        word_dict['srs_interval'] = MAX_SRS_INTERVAL
        try:
            next_review = datetime.fromisoformat(word_dict['srs_next_review'].rstrip('Z'))
            word_dict['srs_next_review'] = (next_review - timedelta(days=extra)).isoformat() + "Z"
        except (KeyError, AttributeError, ValueError, OverflowError):
            word_dict['srs_next_review'] = None
    return word_dict


def is_review_due(next_review: Optional[str]) -> bool:
    """New words are always due"""
    return not next_review or datetime.fromisoformat(next_review.rstrip('Z')) <= datetime.utcnow()


def calculate_srs(word_dict: dict, rating: int) -> dict:
    """
    Apply SM-2 spaced repetition to word_dict.
    rating: 0=Again, 3=Good, 5=Easy
    A good answer before the time proves nothing, so then only "Again" changes the schedule.
    Modifies word_dict in-place and returns it.
    """
    limit_schedule(word_dict)
    if rating != 0 and not is_review_due(word_dict.get('srs_next_review')):
        return word_dict

    ef = word_dict.get('srs_ease_factor', 2.5)
    reps = word_dict.get('srs_repetitions', 0)
    interval = word_dict.get('srs_interval', 1)

    if rating == 0:  # Again - forgot the word
        reps = 0
        interval = 1
        ef = max(1.3, ef - 0.2)
    else:
        if reps == 0:
            interval = 3 if rating == 3 else 4
        elif reps == 1:
            interval = 6 if rating == 3 else 8
        else:
            interval = round(interval * ef)
            if rating == 5:
                interval = round(interval * 1.3)
        reps += 1
        if rating == 5:
            ef = min(3.0, ef + 0.15)

    interval = min(interval, MAX_SRS_INTERVAL)
    next_review = (datetime.utcnow() + timedelta(days=interval)).isoformat() + "Z"
    word_dict['srs_interval'] = interval
    word_dict['srs_ease_factor'] = round(ef, 2)
    word_dict['srs_repetitions'] = reps
    word_dict['srs_next_review'] = next_review
    return word_dict


@dataclass
class UserStats:
    """User exercise statistics"""
    total_exercises: int = 0
    total_correct: int = 0
    accuracy: float = 0.0
    greek_to_russian: Dict[str, int] = None
    russian_to_greek: Dict[str, int] = None
    last_session: Optional[str] = None
    streak_days: int = 0

    def __post_init__(self):
        if self.greek_to_russian is None:
            self.greek_to_russian = {"total": 0, "correct": 0}
        if self.russian_to_greek is None:
            self.russian_to_greek = {"total": 0, "correct": 0}

    def update_stats(self, direction: ExerciseDirection, is_correct: bool) -> None:
        """Update statistics after an exercise"""
        self.total_exercises += 1
        if is_correct:
            self.total_correct += 1

        if direction == ExerciseDirection.GREEK_TO_RUSSIAN:
            self.greek_to_russian["total"] += 1
            if is_correct:
                self.greek_to_russian["correct"] += 1
        else:
            self.russian_to_greek["total"] += 1
            if is_correct:
                self.russian_to_greek["correct"] += 1

        # Calculate accuracy
        if self.total_exercises > 0:
            self.accuracy = round(self.total_correct / self.total_exercises, 3)

        self.last_session = datetime.utcnow().isoformat() + "Z"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "UserStats":
        """Create UserStats from dictionary"""
        return UserStats(**data)


@dataclass
class Exercise:
    """Represents a generated sentence context exercise"""
    word_id: str
    direction: str
    sentence: str
    sentence_translation: str
    translated_word: str
    correct_answer: str
    internal_marker: str  # The [[marked]] word from OpenAI


@dataclass
class MatchingCardsExercise:
    """Represents a matching cards exercise with word pairs"""
    exercise_type: str = "matching_cards"
    direction: str = ""  # greek_to_russian or russian_to_greek
    pairs: List[Dict[str, str]] = None  # List of {"greek": "word", "russian": "translation", "word_id": "id"}

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "exercise_type": self.exercise_type,
            "direction": self.direction,
            "pairs": self.pairs
        }


def get_word_hash(greek_word: str) -> str:
    """
    Generate a hash for a Greek word to use as cache filename
    Normalizes the word (lowercase, strip) before hashing
    """
    normalized = greek_word.lower().strip()
    hash_obj = hashlib.md5(normalized.encode('utf-8'))
    return hash_obj.hexdigest()


# Simple in-memory cache for sentence audio URLs with size limit
class SentenceAudioCache:
    """LRU-like cache for sentence audio URLs"""
    def __init__(self, maxsize: int = 100):
        self.maxsize = maxsize
        self.cache = {}  # {text: url}
        self.access_order = []  # Track access order for LRU

    def get(self, text: str) -> Optional[str]:
        """Get cached URL for text"""
        if text in self.cache:
            # Update access order (move to end = most recently used)
            if text in self.access_order:
                self.access_order.remove(text)
            self.access_order.append(text)
            return self.cache[text]
        return None

    def set(self, text: str, url: str) -> None:
        """Cache URL for text"""
        # If already exists, update access order
        if text in self.cache:
            if text in self.access_order:
                self.access_order.remove(text)
        else:
            # If cache is full, remove least recently used
            if len(self.cache) >= self.maxsize:
                if self.access_order:
                    lru_text = self.access_order.pop(0)
                    self.cache.pop(lru_text, None)

        # Add/update cache
        self.cache[text] = url
        self.access_order.append(text)


# Global cache instance
_sentence_audio_cache = SentenceAudioCache(maxsize=100)




class GreekLearningManager:
    """
    Manages Greek word learning for a user
    Handles JSON storage, OpenAI integration, exercise generation
    """

    def __init__(self, user_id: int):
        self.user_id = user_id
        # Fixed here, so a long request ends in the language it was started with
        self.language_code = get_settings(user_id)['greek_language']
        self.language, self.script = LANGUAGES[self.language_code]

    def get_level(self) -> str:
        """Language level chosen by the user in the app"""
        return get_settings(self.user_id)['greek_level']

    def _detect_language(self, text: str) -> Optional[str]:
        """'greek', 'translation' or None if it is neither of them or both"""
        is_greek = bool(re.search(r'[\u0370-\u03FF\u1F00-\u1FFF]', text))
        pattern = r'[\u0400-\u04FF]' if self.script == 'cyrillic' else r'[A-Za-z\u00C0-\u024F]'
        is_translation = bool(re.search(pattern, text))
        if is_greek == is_translation:
            return None
        return 'greek' if is_greek else 'translation'

    @property
    def _lock(self) -> asyncio.Lock:
        """Common for all files of the user, a word moves from one to another. Methods with _ in the name need it held"""
        return get_file_lock(self._get_words_path())

    # ========== File Path Helpers ==========

    def _get_filename(self, name: Any) -> str:
        """Every language has its own files, the ones without a suffix are Russian"""
        suffix = '' if self.language_code == 'ru' else f'_{self.language_code}'
        return os.path.basename(f'{name}{suffix}.json')

    def _get_words_path(self) -> str:
        """Get path to user's current learning words file"""
        filename = self._get_filename(self.user_id)
        return os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'greek_words', filename)
        )

    def _get_learned_path(self) -> str:
        """Get path to user's learned words file"""
        filename = self._get_filename(self.user_id)
        return os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'greek_learned', filename)
        )

    def _get_stats_path(self) -> str:
        """Get path to user's statistics file"""
        filename = self._get_filename(self.user_id)
        return os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'greek_stats', filename)
        )

    def _get_word_forms_cache_path(self, greek_word: str) -> str:
        """Get path to cached word forms file based on word hash"""
        word_hash = get_word_hash(greek_word)
        filename = self._get_filename(word_hash)
        return os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'greek_word_forms', filename)
        )

    def _get_audio_cache_dir(self) -> str:
        """Get path to audio cache directory"""
        return os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'greek_audio_cache')
        )

    def _get_speech_model(self) -> str:
        """The model chosen in "Capabilities" of the bot"""
        preferred = get_settings(self.user_id)['tts_model']
        available = speech_models.get_speech_models(self.user_id)
        # The app has the default voice even for users who can not run Replicate models
        return preferred if preferred in available else DEFAULT_SPEECH_MODEL

    @staticmethod
    def _get_audio_key(text: str, language: str, model: str) -> str:
        """Keys of the default model have no name, so the files made before the choice of models are still used"""
        return f'{text}:{language}' + ('' if model == DEFAULT_SPEECH_MODEL else f':{model}')

    def _get_audio_cache_path(self, key: str) -> str:
        """Get path to cached audio file based on the hash of its key"""
        text_hash = hashlib.md5(key.encode('utf-8')).hexdigest()
        filename = os.path.basename(f'{text_hash}.mp3')
        return os.path.join(self._get_audio_cache_dir(), filename)

    async def _download_and_cache_audio(self, audio_url: str, cache_path: str) -> bool:
        """Download audio from URL and save to cache path"""
        try:
            # Create cache directory if it doesn't exist
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)

            # Download audio file
            async with aiohttp.ClientSession() as session:
                async with session.get(audio_url) as response:
                    if response.status != 200:
                        logger.error(f"Failed to download audio: HTTP {response.status}")
                        return False

                    # Save to file
                    write_bytes(cache_path, await response.read())

            logger.info(f"Cached audio file: {cache_path}")
            return True

        except Exception as exc:
            logger.error(f"Error downloading and caching audio: {exc}")
            return False

    # ========== JSON Load/Save Operations ==========

    async def load_words(self) -> List[Word]:
        """Load current learning words from JSON file"""
        path = self._get_words_path()

        if not os.path.exists(path):
            return []

        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return [Word.from_dict(w) for w in data.get('words', [])]
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            logger.error(f"Error loading words for user {self.user_id}: {exc}")
            return []

    async def _save_words(self, words: List[Word]) -> None:
        """Save current learning words to JSON file"""
        path = self._get_words_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)

        data = {
            "words": [w.to_dict() for w in words],
            "total_count": len(words),
            "last_fetch_at": datetime.utcnow().isoformat() + "Z"
        }

        try:
            write_json(path, data, ensure_ascii=False, indent=2)
        except Exception as exc:
            logger.error(f"Error saving words for user {self.user_id}: {exc}")

    async def load_learned_words(self) -> List[LearnedWord]:
        """Load learned words from JSON file"""
        path = self._get_learned_path()

        if not os.path.exists(path):
            return []

        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return [LearnedWord.from_dict(w) for w in data.get('words', [])]
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            logger.error(f"Error loading learned words for user {self.user_id}: {exc}")
            return []

    async def _save_learned_words(self, learned_words: List[LearnedWord]) -> None:
        """Save learned words to JSON file"""
        path = self._get_learned_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)

        data = {
            "words": [w.to_dict() for w in learned_words],
            "total_count": len(learned_words)
        }

        try:
            write_json(path, data, ensure_ascii=False, indent=2)
        except Exception as exc:
            logger.error(f"Error saving learned words for user {self.user_id}: {exc}")

    async def load_stats(self) -> UserStats:
        """Load user statistics from JSON file"""
        path = self._get_stats_path()

        if not os.path.exists(path):
            return UserStats()

        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return UserStats.from_dict(data)
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            logger.error(f"Error loading stats for user {self.user_id}: {exc}")
            return UserStats()

    async def _save_stats(self, stats: UserStats) -> None:
        """Save user statistics to JSON file"""
        path = self._get_stats_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)

        try:
            write_json(path, stats.to_dict(), ensure_ascii=False, indent=2)
        except Exception as exc:
            logger.error(f"Error saving stats for user {self.user_id}: {exc}")

    # ========== Word Management Operations ==========

    async def add_words(self, new_words: List[Word]) -> None:
        """Add new words to learning list"""
        async with self._lock:
            await self._add_words(new_words)

    async def _add_words(self, new_words: List[Word]) -> None:
        current_words = await self.load_words()
        current_words.extend(new_words)
        await self._save_words(current_words)

    async def get_word_by_id(self, word_id: str) -> Optional[Word]:
        """Get a specific word by ID"""
        words = await self.load_words()
        for word in words:
            if word.id == word_id:
                return word
        return None

    async def delete_word(self, word_id: str) -> bool:
        """Delete a word from learning list"""
        async with self._lock:
            words = await self.load_words()
            original_count = len(words)
            words = [w for w in words if w.id != word_id]

            if len(words) < original_count:
                await self._save_words(words)
                return True
            return False

    async def update_word(self, word_id: str, updates: Dict[str, Any]) -> Optional[Word]:
        """Update a word in learning or learned list"""
        async with self._lock:
            # Try learning words first
            words = await self.load_words()
            for word in words:
                if word.id == word_id:
                    # Update fields
                    for key, value in updates.items():
                        if hasattr(word, key):
                            setattr(word, key, value)
                    await self._save_words(words)
                    return word

            # Try learned words
            learned_words = await self.load_learned_words()
            for word in learned_words:
                if word.id == word_id:
                    # Update fields
                    for key, value in updates.items():
                        if hasattr(word, key):
                            setattr(word, key, value)
                    await self._save_learned_words(learned_words)
                    return word

            return None

    async def mark_as_learned(self, word_id: str) -> bool:
        """Move word from learning to learned list"""
        async with self._lock:
            words = await self.load_words()
            learned_words = await self.load_learned_words()

            # Find word in learning list
            word_to_learn = None
            remaining_words = []
            for word in words:
                if word.id == word_id:
                    word_to_learn = word
                else:
                    remaining_words.append(word)

            if not word_to_learn:
                return False

            # Convert to learned word and add to learned list
            learned_word = LearnedWord.from_word(word_to_learn)
            learned_words.append(learned_word)

            # Save both lists
            await self._save_words(remaining_words)
            await self._save_learned_words(learned_words)

            return True

    async def move_to_learning(self, word_id: str) -> bool:
        """Move word from learned back to learning list"""
        async with self._lock:
            learned_words = await self.load_learned_words()
            words = await self.load_words()

            # Find word in learned list
            learned_word = None
            remaining_learned = []
            for lw in learned_words:
                if lw.id == word_id:
                    learned_word = lw
                else:
                    remaining_learned.append(lw)

            if not learned_word:
                return False

            # Convert back to Word
            word = Word(
                id=learned_word.id,
                greek=learned_word.greek,
                russian=learned_word.russian,
                added_at=datetime.utcnow().isoformat() + "Z",
                level=learned_word.level,
                word_type=learned_word.word_type,
                exercise_count=learned_word.total_exercises,
                correct_count=learned_word.total_correct,
                lists=learned_word.lists.copy(),
                srs_interval=learned_word.srs_interval,
                srs_ease_factor=learned_word.srs_ease_factor,
                srs_repetitions=learned_word.srs_repetitions,
                srs_next_review=learned_word.srs_next_review,
                last_practiced=None
            )
            words.append(word)

            # Save both lists
            await self._save_words(words)
            await self._save_learned_words(remaining_learned)

            return True

    async def update_word_stats(self, word_id: str, is_correct: bool) -> None:
        """Update word statistics after an exercise"""
        async with self._lock:
            words = await self.load_words()

            for word in words:
                if word.id == word_id:
                    word.exercise_count += 1
                    if is_correct:
                        word.correct_count += 1
                    word.last_practiced = datetime.utcnow().isoformat() + "Z"
                    break

            await self._save_words(words)

    async def record_answer(self, word_id: str, is_correct: bool, rating: Optional[int] = None) -> None:
        """Statistics and schedule of a word at once. Without a rating the schedule stays as it is"""
        async with self._lock:
            words = await self.load_words()
            word = next((x for x in words if x.id == word_id), None)
            if word is None:
                return

            word.exercise_count += 1
            word.correct_count += int(is_correct)
            word.last_practiced = datetime.utcnow().isoformat() + "Z"
            if rating is not None:
                schedule = calculate_srs(word.to_dict(), rating)
                for key in SRS_FIELDS:
                    setattr(word, key, schedule[key])
            await self._save_words(words)

    async def update_word_srs(self, word_id: str, rating: int) -> Optional[Dict[str, Any]]:
        """Update SRS fields for a word after Anki rating: 0=Again, 3=Good, 5=Easy. Returns the new schedule"""
        path = self._get_words_path()

        async with self._lock:
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                return None

            word = next((w for w in data.get('words', []) if w.get('id') == word_id), None)
            if word is None:
                return None
            calculate_srs(word, rating)

            try:
                write_json(path, data, ensure_ascii=False, indent=2)
            except Exception as exc:
                logger.error(f"Error saving SRS for user {self.user_id}: {exc}")
                return None
        return {key: word.get(key) for key in SRS_FIELDS}

    async def update_user_stats(self, direction: ExerciseDirection, is_correct: bool) -> None:
        """Update user statistics after an exercise"""
        async with self._lock:
            stats = await self.load_stats()
            stats.update_stats(direction, is_correct)
            await self._save_stats(stats)

    async def get_all_learned_word_texts(self) -> List[str]:
        """Get list of all learned Greek words (for exclusion in OpenAI requests)"""
        learned_words = await self.load_learned_words()
        return [w.greek for w in learned_words]

    async def load_word_forms_cache(self, greek_word: str) -> Optional[List[Dict[str, str]]]:
        """Load cached word forms from file based on word hash"""
        path = self._get_word_forms_cache_path(greek_word)

        if not os.path.exists(path):
            return None

        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                word_hash = get_word_hash(greek_word)
                logger.info(f"Loaded word forms from cache for '{greek_word}' (hash: {word_hash})")
                return data.get('forms', [])
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            logger.error(f"Error loading word forms cache for '{greek_word}': {exc}")
            return None

    async def get_word_forms_cached_only(self, word_id: str) -> Optional[List[Dict[str, str]]]:
        """Return cached word forms without calling AI. Returns None if word not found, [] if no cache."""
        word = await self.get_word_by_id(word_id)
        if not word:
            learned = await self.load_learned_words()
            word = next((w for w in learned if w.id == word_id), None)
        if not word:
            return None
        return await self.load_word_forms_cache(word.greek)

    async def _save_word_forms_cache(self, greek: str, russian: str, word_type: str, forms: List[Dict[str, str]]) -> None:
        """Save word forms to cache file based on word hash"""
        path = self._get_word_forms_cache_path(greek)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        word_hash = get_word_hash(greek)
        data = {
            "word_hash": word_hash,
            "greek": greek,
            "russian": russian,
            "word_type": word_type,
            "forms": forms,
            "cached_at": datetime.utcnow().isoformat() + "Z"
        }

        try:
            write_json(path, data, ensure_ascii=False, indent=2)
            logger.info(f"Saved word forms to cache for '{greek}' (hash: {word_hash})")
        except Exception as exc:
            logger.error(f"Error saving word forms cache for '{greek}': {exc}")

    def _filter_words_by_types(self, words: List[Word], word_types: Optional[List[str]]) -> List[Word]:
        """
        Filter words by word types.

        Args:
            words: List of words to filter
            word_types: List of word types (e.g., ['noun', 'verb']).
                       None or empty list = no filtering (all words)

        Returns:
            Filtered list of words
        """
        if not word_types:
            return words

        # Case-insensitive comparison
        normalized_types = [wt.lower() for wt in word_types]

        return [
            word for word in words
            if word.word_type.lower() in normalized_types
        ]

    async def get_random_word(self, word_types: Optional[List[str]] = None) -> Optional[Word]:
        """
        Get random word from learning list, optionally filtered by type.

        Args:
            word_types: Optional list of word types to filter by

        Returns:
            Random word or None if no words available after filtering
        """
        words = await self.load_words()

        if not words:
            return None

        if word_types:
            words = self._filter_words_by_types(words, word_types)

        if not words:
            return None

        return random.choice(words)

    # ========== Requests to LLM ==========

    async def fetch_words_from_openai(self, count: int = 5, topic: Optional[str] = None) -> List[Word]:
        """
        Fetch new Greek words with translations of the user's level from LLM
        """
        level = self.get_level()
        # Get already learned words to exclude
        learned_greek_words = await self.get_all_learned_word_texts()
        current_words = await self.load_words()
        current_greek_words = [w.greek for w in current_words]

        # Combine for exclusion list
        all_known_words = learned_greek_words + current_greek_words

        # Build exclusion text
        exclusion_text = ""
        if all_known_words:
            exclusion_text = f"\n\nExclude these words that the user already knows:\n{', '.join(all_known_words[:100])}"

        # Build topic instruction
        topic_instruction = ""
        if topic and topic.strip():
            topic_instruction = f"\n- Words must be related to the topic: \"{topic.strip()}\" (use vocabulary specific to this topic/theme)"

        # Build prompt
        prompt = f"""You are a Greek language teacher. Generate {count} Greek words at {level} level (CEFR) with {self.language} translations.

Requirements:
- Only {level} level words ({LEVEL_GUIDES[level].vocabulary})
- Accurate {self.language} translations
- No duplicates from the excluded list{exclusion_text}
- Modern Greek words (avoid archaic/ancient terms){topic_instruction}
- Word types are important, possible values are: noun, verb, adjective, adverb, pronoun, preposition, conjunction, interjection, other

Format your response as a valid JSON object with this structure:
{{
  "words": [
    {{"greek": "word_in_greek", "translation": "translation_in_{self.language}", "level": "{level}", "type": "verb"}},
    {{"greek": "word_in_greek2", "translation": "translation_in_{self.language}2", "level": "{level}", "type": "adjective"}},
    {{"greek": "word_in_greek3", "translation": "translation_in_{self.language}3", "level": "{level}", "type": "noun"}}
  ]
}}

Respond ONLY with the JSON object, no additional text."""

        try:
            content = await claude_instance.ask(DEFAULT_MODEL, prompt)
            logger.info(f"LLM response for fetch_words: {content}")

            # Extract JSON from response
            data = parse_json_answer(content)

            # Convert to Word objects
            new_words = []
            for word_data in data.get('words', []):
                word = Word.create(
                    greek=word_data['greek'],
                    russian=word_data['translation'],
                    level=word_data.get('level') or level,
                    word_type=word_data.get('type', 'unknown')
                )
                new_words.append(word)

            logger.info(f"Fetched {len(new_words)} new Greek words for user {self.user_id}")
            return new_words

        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse JSON of LLM: {exc}")
            logger.error(f"Response was: {content}")
            return []
        except Exception as exc:
            logger.error(f"Error fetching words: {exc}")
            return []

    async def generate_matching_cards_exercise(
        self,
        direction: ExerciseDirection,
        word_types: Optional[List[str]] = None
    ) -> Optional[MatchingCardsExercise]:
        """
        Generate matching cards exercise with 10 random word pairs
        Frontend will shuffle and validate the matches

        Args:
            direction: Translation direction
            word_types: Optional filter by word types
        """
        words = await self.load_words()

        # Apply filter if provided
        if word_types:
            words = self._filter_words_by_types(words, word_types)
            logger.info(f"Filtered to {len(words)} words of types: {word_types}")

        if len(words) == 0:
            logger.warning(f"No words available for matching exercise after filtering")
            return None

        # Select 10 words (with repetitions if needed)
        if len(words) < 10:
            logger.info(f"Only {len(words)} words available, using repetitions for matching")
            selected_words = random.choices(words, k=10)
        else:
            selected_words = random.sample(words, 10)

        # Create pairs
        pairs = []
        for word in selected_words:
            pairs.append({
                "word_id": word.id,
                "greek": word.greek,
                "russian": word.russian
            })

        exercise = MatchingCardsExercise(
            exercise_type="matching_cards",
            direction=direction.value,
            pairs=pairs
        )

        logger.info(f"Generated matching cards exercise with {len(pairs)} pairs for user {self.user_id}")
        return exercise

    async def generate_exercise(
        self,
        word: Word,
        direction: ExerciseDirection,
        verb_preferences: Optional[Dict[str, List[str]]] = None,
        topic: Optional[str] = None
    ) -> Exercise:
        """
        Generate exercise sentence using LLM
        Direction: from Greek or to Greek
        verb_preferences: Optional dict with 'tenses' and 'persons' lists
        topic: Optional topic to bias the sentence context (e.g. 'vacation', 'hospital')
        """
        level = self.get_level()
        guide = LEVEL_GUIDES[level]

        # Build topic instruction if provided
        topic_instruction = ""
        if topic and topic.strip():
            topic_instruction = f"\n\nTOPIC: The sentence must be set in the context of \"{topic.strip()}\" (use vocabulary, situations, and scenarios related to this topic)."

        # Build verb form instructions if applicable
        verb_instructions = ""
        if word.word_type.lower() == 'verb' and verb_preferences:
            tenses = verb_preferences.get('tenses', [])
            persons = verb_preferences.get('persons', [])

            if tenses or persons:
                verb_instructions = "\n\nVERB FORM REQUIREMENTS:\n"

                if tenses:
                    tense_map = {
                        'present': 'present tense (ενεστώτας)',
                        'past': 'past tense/aorist (αόριστος)',
                        'future': 'future tense (μέλλοντας)',
                        'imperative': 'imperative mood (προστακτική)',
                        'other': 'other tenses or moods (e.g., perfect, subjunctive)'
                    }
                    tense_descriptions = [tense_map.get(t, t) for t in tenses]
                    verb_instructions += f"- Use the verb in ONE of these tenses: {' OR '.join(tense_descriptions)}\n"

                # Imperative mood only uses 2nd person — skip person selection in that case
                only_imperative = tenses == ['imperative']
                if persons and not only_imperative:
                    person_map = {
                        '1st': '1st person (εγώ, εμείς)',
                        '2nd': '2nd person (εσύ, εσείς)',
                        '3rd': '3rd person (αυτός/αυτή/αυτό, αυτοί/αυτές)',
                        'mixed': 'any person (you choose)'
                    }

                    if 'mixed' in persons or len(persons) > 1:
                        person_descriptions = [person_map.get(p, p) for p in persons]
                        verb_instructions += f"- Use ONE of these grammatical persons: {' OR '.join(person_descriptions)}\n"
                    else:
                        # Only one specific person requested
                        person_descriptions = [person_map.get(p, p) for p in persons]
                        verb_instructions += f"- Use this grammatical person: {person_descriptions[0]}\n"
                elif only_imperative:
                    verb_instructions += "- Use 2nd person singular or plural (imperative has no other persons)\n"

        if direction == ExerciseDirection.GREEK_TO_RUSSIAN:
            # Generate Greek sentence, ask to find the word in it
            translated_word = choice([x.strip() for x in re.split('[,/]', word.russian) if x.strip()])
            prompt = f"""Generate a Greek sentence at {level} level (CEFR) using the word "{word.greek}" (meaning in {self.language}: {translated_word}).

Requirements:
1. Sentence must be at {level} level ({guide.language}), even if the target word itself is of another level
2. Sentence must be {guide.sentence_length} words long to provide good context
3. Mark ONLY the target word "{word.greek}"(in ANY form of the word) with double square brackets: [[{word.greek}]]
4. The marked word can be in any form(plural, case, tense, third person) or a common inflected form
5. Provide {self.language} translation of the entire sentence
6. Generate correct translation of the marked word into {self.language}{verb_instructions}
7. Modern Greek (avoid archaic/ancient terms){topic_instruction}

Format as a valid JSON object:
{{
  "sentence": "Greek sentence with [[target_word]]",
  "translation": "{self.language} translation of whole sentence with [[translated_word]]"
}}

Respond ONLY with the JSON object, no additional text."""

        else:  # RUSSIAN_TO_GREEK
            # Generate a sentence in the language of the user, ask to find the word in it
            translated_word = choice([x.strip() for x in re.split('[,/]', word.russian) if x.strip()])
            prompt = f"""Generate a sentence in {self.language} for a learner of Greek at {level} level (CEFR) using the word "{translated_word}" (Greek translation: {word.greek})

Requirements:
1. Sentence and its Greek translation must be at {level} level ({guide.language}), even if the target word itself is of another level
2. Sentence must be {guide.sentence_length} words long to provide good context
3. Mark ONLY the target word "{translated_word}"(in ANY form of the word) with double square brackets: [[{translated_word}]]. Mark it exactly once, as one unbroken piece of the sentence
4. The marked word can be in any form(plural, case, tense, third person) or a common inflected form
5. Provide Greek translation of the entire sentence
6. In the Greek translation, mark the corresponding Greek word with brackets: [[{word.greek}]]
7. Generate correct Greek translation of the marked word{verb_instructions}
8. Modern Greek (avoid archaic/ancient terms){topic_instruction}

Format as a valid JSON object:
{{
  "sentence": "{self.language} sentence with [[target_word]]",
  "translation": "Greek translation with [[greek_word]]"
}}

Respond ONLY with the JSON object, no additional text."""

        try:
            content = await claude_instance.ask(DEFAULT_MODEL, prompt)
            logger.info(f"LLM response for exercise: {content}")

            # Parse JSON
            data = parse_json_answer(content)

            sentence = data['sentence']
            translation = data['translation']

            # Extract marked word from sentence using regex
            marked_pattern = r'\[\[([^\]]+)\]\]'
            marked_matches = re.findall(marked_pattern, sentence)

            if not marked_matches:
                logger.error("No marked word found in sentence")
                raise ValueError("No marked word in sentence")

            internal_marker = f"[[{marked_matches[0]}]]"
            correct_answer = marked_matches[0]
            translated_word = re.findall(marked_pattern, translation)

            # Remove brackets from sentence for display
            display_sentence = re.sub(marked_pattern, r'\1', sentence)
            display_translation = re.sub(marked_pattern, r'\1', translation)

            exercise = Exercise(
                word_id=word.id,
                direction=direction.value,
                sentence=display_sentence,
                sentence_translation=display_translation,
                translated_word=translated_word,
                correct_answer=correct_answer,
                internal_marker=internal_marker
            )

            logger.info(f"Generated exercise for word {word.greek}/{word.russian}, direction: {direction.value}")
            return exercise

        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse exercise JSON: {exc}")
            logger.error(f"Response was: {content}")
            raise
        except Exception as exc:
            logger.error(f"Error generating exercise: {exc}")
            raise

    async def generate_word_forms(self, greek_word: str, russian_word: str, word_type: str) -> List[Dict[str, str]]:
        """
        Generate various forms of a Greek word with translations using LLM
        Returns list of forms with labels
        Uses file cache (based on word hash) to avoid repeated API calls
        """
        cached_forms = await self.load_word_forms_cache(greek_word)
        if cached_forms is not None:
            return cached_forms

        # The file is common for all users. Those who wait for the same word find it ready
        async with get_file_lock(self._get_word_forms_cache_path(greek_word)):
            cached_forms = await self.load_word_forms_cache(greek_word)
            if cached_forms is not None:
                return cached_forms
            async with _get_shared(('forms', self.user_id), lambda: asyncio.Semaphore(MAX_FORM_REQUESTS)):
                return await self._request_word_forms(greek_word, russian_word, word_type)

    async def _request_word_forms(self, greek_word: str, russian_word: str, word_type: str) -> List[Dict[str, str]]:
        """Ask LLM and keep the answer in the cache, the lock of its file has to be held"""
        meaning = f'{self.language}: {russian_word}' if russian_word else f'translate the forms into {self.language}'
        # Build prompt based on word type
        if word_type.lower() == 'verb':
            labels_json = '\n'.join(
                f'  {{"label": "{lbl}", "greek": "...", "translation": "..."}}'
                for lbl in VERB_FORM_LABELS
            )
            prompt = f"""Generate the grammatical forms of the Greek verb "{greek_word}" ({meaning}).

Rules:
1. The input may be any conjugated form — find the lemma (1st person singular present active).
2. Return EXACTLY these {len(VERB_FORM_LABELS)} entries in this exact order, using the label names verbatim.
3. If a form does not exist for this verb, use empty strings for "greek" and "translation".
4. Do NOT add any extra entries beyond this list.
5. Modern Greek only (no archaic forms).

Required JSON array:
[
{labels_json}
]

Respond ONLY with the JSON array, no other text."""

        elif word_type.lower() == 'noun':
            labels_json = '\n'.join(
                f'  {{"label": "{lbl}", "greek": "...", "translation": "..."}}'
                for lbl in NOUN_FORM_LABELS
            )
            prompt = f"""Generate the grammatical forms of the Greek noun "{greek_word}" ({meaning}).

Rules:
1. The input may be any inflected form — find the lemma (nominative singular).
2. Return EXACTLY these {len(NOUN_FORM_LABELS)} entries in this exact order, using the label names verbatim.
3. If a form does not exist (e.g. no plural), use empty strings for "greek" and "translation".
4. Do NOT add any extra entries beyond this list.
5. Modern Greek only (no archaic forms).

Required JSON array:
[
{labels_json}
]

Respond ONLY with the JSON array, no other text."""

        elif word_type.lower() == 'adjective':
            labels_json = '\n'.join(
                f'  {{"label": "{lbl}", "greek": "...", "translation": "..."}}'
                for lbl in ADJECTIVE_FORM_LABELS
            )
            prompt = f"""Generate the grammatical forms of the Greek adjective "{greek_word}" ({meaning}).

Rules:
1. The input may be any inflected form — find the lemma (masculine nominative singular).
2. Return EXACTLY these {len(ADJECTIVE_FORM_LABELS)} entries in this exact order, using the label names verbatim.
3. If a form does not exist, use empty strings for "greek" and "translation".
4. Do NOT add any extra entries beyond this list.
5. Modern Greek only (no archaic forms).

Required JSON array:
[
{labels_json}
]

Respond ONLY with the JSON array, no other text."""

        else:
            # Unknown word type — ask AI to determine it and produce forms
            prompt = f"""Analyze the Greek word "{greek_word}" ({meaning}) and provide its grammatical forms.

Rules:
1. The input may be any inflected form — find and return the base form (lemma) FIRST.
2. Return a JSON array. Each entry must have exactly three keys: "label", "greek", "translation".
3. Do NOT include meta-entries like "Type", "Note", "Notes on usage" — only actual word forms.
4. Keep labels short and consistent (e.g. "Nominative singular", "Present / εγώ").
5. Modern Greek only (no archaic forms).

Respond ONLY with the JSON array, no other text."""

        try:
            content = await claude_instance.ask(DEFAULT_MODEL, prompt)
            logger.info(f"LLM response for word forms: {content}")

            # Parse JSON
            forms = parse_json_answer(content)

            if not isinstance(forms, list):
                logger.error(f"Expected list, got: {type(forms)}")
                return []

            forms = [
                {
                    'label': form.get('label') or '',
                    'greek': form.get('greek') or '',
                    'russian': form.get('translation') or ''
                }
                for form in forms if isinstance(form, dict)
            ]

            logger.info(f"Generated {len(forms)} forms for word '{greek_word}'")

            # Save to cache for future use (indexed by word hash)
            await self._save_word_forms_cache(greek_word, russian_word, word_type, forms)

            return forms

        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse word forms JSON: {exc}")
            logger.error(f"Response was: {content}")
            return []
        except Exception as exc:
            logger.error(f"Error generating word forms: {exc}")
            return []

    async def translate_to_greek(self, text: str) -> Dict[str, str]:
        """
        Translate a word of the user's language to Greek using OpenAI
        Returns dict with 'greek', 'russian', 'word_type'
        """
        prompt = f"""Translate the {self.language} word "{text}" to Greek.

Provide:
1. The Greek translation (base form)
2. The word type (noun/verb/adjective/etc.)
3. Modern Greek form (avoid archaic/ancient terms)

Format as a valid JSON object:
{{
  "greek": "greek_word",
  "word_type": "noun/verb/adjective/etc"
}}

Respond ONLY with the JSON object, no additional text."""

        try:
            content = await claude_instance.ask(DEFAULT_MODEL, prompt)
            logger.info(f"LLM response for translation: {content}")

            # Parse JSON
            translation = parse_json_answer(content)

            logger.info(f"Translated '{text}' to '{translation.get('greek')}'")
            return {
                'greek': translation.get('greek') or '',
                'russian': text,
                'word_type': translation.get('word_type') or 'unknown'
            }

        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse translation JSON: {exc}")
            logger.error(f"Response was: {content}")
            return {}
        except Exception as exc:
            logger.error(f"Error translating to Greek: {exc}")
            return {}

    async def add_custom_word(self, word_text: str, language: str = 'auto') -> Dict[str, Any]:
        """
        Add a custom word entered by user (in Greek or in the user's language)

        Args:
            word_text: The word to add
            language: 'greek', 'translation', or 'auto' to detect automatically

        Returns:
            Dict with 'success' and 'word' (Word object as dict) or 'error'
        """
        try:
            word_text = word_text.strip()

            if not word_text:
                return {'success': False, 'error': 'Enter a word'}

            # Auto-detect language if needed
            if language == 'auto':
                language = self._detect_language(word_text)
                if not language:
                    return {'success': False, 'error': f'Enter a word in Greek or {self.language}'}

            if language == 'translation':
                translation = await self.translate_to_greek(word_text)

                if not translation or not translation.get('greek'):
                    return {'success': False, 'error': 'Couldn’t translate the word into Greek'}

                greek_word = translation['greek']
                russian_word = word_text
                word_type = translation.get('word_type', 'unknown')

            elif language == 'greek':
                # Get translation and word type from OpenAI
                prompt = f"""Translate the Greek word "{word_text}" to {self.language} and determine its word type.

Provide:
1. The {self.language} translation
2. The word type (noun/verb/adjective/etc.)
3. Modern Greek form (avoid archaic/ancient terms)
4. Word types are important, possible values are: noun, verb, adjective, adverb, pronoun, preposition, conjunction, interjection, other

Format as a valid JSON object:
{{
  "greek": "{word_text}",
  "translation": "translation_in_{self.language}",
  "word_type": "noun/verb/adjective/etc"
}}

Respond ONLY with the JSON object, no additional text."""

                content = await claude_instance.ask(DEFAULT_MODEL, prompt)
                logger.info(f"LLM response for Greek word info: {content}")

                translation = parse_json_answer(content)

                if not translation or not translation.get('translation'):
                    return {'success': False, 'error': f'Couldn’t translate the word into {self.language}'}

                greek_word = word_text
                russian_word = translation['translation']
                word_type = translation.get('word_type', 'unknown')

            else:
                return {'success': False, 'error': 'Invalid language parameter'}

            async with self._lock:
                # Check if word already exists
                current_words = await self.load_words()
                learned_words = await self.load_learned_words()

                # Check in current learning words
                for w in current_words:
                    if w.greek.lower() == greek_word.lower():
                        return {'success': False, 'error': f'The word “{greek_word}” is already in learning'}

                # Check in learned words
                for w in learned_words:
                    if w.greek.lower() == greek_word.lower():
                        return {'success': False, 'error': f'The word “{greek_word}” is already learned'}

                # Create new word
                new_word = Word.create(
                    greek=greek_word,
                    russian=russian_word,
                    word_type=word_type,
                    level=self.get_level()
                )

                # Add to learning list
                await self._add_words([new_word])

            logger.info(f"Added custom word for user {self.user_id}: {greek_word} ({russian_word})")

            return {
                'success': True,
                'word': new_word.to_dict()
            }

        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse OpenAI JSON response: {exc}")
            return {'success': False, 'error': 'Couldn’t process the word, please try again'}
        except Exception as exc:
            logger.error(f"Error adding custom word: {exc}")
            return {'success': False, 'error': 'Couldn’t add the word, please try again'}

    def _is_single_word(self, text: str) -> bool:
        """
        Determine if text is a single word or short phrase (≤3 words)
        Single words are cached to disk, sentences use LRU cache for URL
        """
        word_count = len(text.strip().split())
        return word_count <= 3

    async def generate_speech(self, text: str, language: str = 'auto') -> Optional[Dict[str, Any]]:
        """
        Generate speech audio from text using the model chosen by the user
        - Single words (≤3 words): cached to disk, returns {'type': 'file', 'path': local_path}
        - Sentences (>3 words): cached URL in LRU memory, returns {'type': 'url', 'path': remote_url}

        Args:
            text: Text to convert to speech
            language: 'greek', 'translation', or 'auto' to detect automatically

        Returns:
            Dict with 'type' ('file' or 'url') and 'path', or None if generation failed
        """
        try:
            # Auto-detect language if needed
            if language == 'auto':
                language = self._detect_language(text) or 'greek'
            # The name is a part of the cache key: the same letters sound differently in different languages
            language = 'greek' if language == 'greek' else self.language.lower()

            # Determine if this is a word or sentence
            is_word = self._is_single_word(text)
            model_name = self._get_speech_model()
            audio_key = self._get_audio_key(text, language, model_name)

            if is_word:
                # Check disk cache for words
                cache_path = self._get_audio_cache_path(audio_key)
                if os.path.exists(cache_path):
                    logger.info(f"Audio cache HIT (disk) for word: {text}")
                    return {'type': 'file', 'path': cache_path}
            else:
                # Check LRU cache for sentences
                cached_url = _sentence_audio_cache.get(audio_key)
                cache_path = self._get_audio_cache_path(audio_key)
                if os.path.exists(cache_path):  # of a model which gives no links
                    return {'type': 'file', 'path': cache_path}
                if cached_url:
                    logger.info(f"Audio cache HIT (LRU) for sentence: {text[:50]}...")
                    return {'type': 'url', 'path': cached_url}

            is_greek = language == 'greek'
            input_data, hint = speech_models.make_study_speech_input(
                model_name, text, 'Greek' if is_greek else self.language, 'el' if is_greek else self.language_code
            )

            logger.info(f"Generating speech for text: {text[:50]}... (model: {model_name}, language: {language}, is_word: {is_word})")

            result = None
            # MiniMax recognizes Greek and Cyrillic by itself, but a single Latin word does not tell what language it is in.
            # ElevenLabs reads everything as English without the code
            if hint and ('language_code' in hint or not is_greek and self.script == 'latin'):
                try:
                    result = await speech_models.execute_in_thread(model_name, {**input_data, **hint})
                except Exception as exc:
                    logger.warning(f'Speech with the language hint {hint} failed: {exc}')
            if not result:
                result = await speech_models.execute_in_thread(model_name, input_data)

            if isinstance(result, speech_models.SpeechFile):
                write_bytes(cache_path, result.read())
                return {'type': 'file', 'path': cache_path}

            # Extract URL from result
            audio_url = None

            if isinstance(result, str):
                # Result is a URL string
                audio_url = result
            elif isinstance(result, FileOutput):
                # Result is FileOutput object with url attribute
                audio_url = result.url
            elif isinstance(result, list) and len(result) > 0:
                # Result is a list, take first item
                first_item = result[0]
                if isinstance(first_item, str):
                    audio_url = first_item
                elif hasattr(first_item, 'url'):
                    audio_url = first_item.url

            if not audio_url:
                logger.error(f"Could not extract audio URL from result: {type(result)}")
                return None

            logger.info(f"Generated speech audio: {audio_url}")

            if is_word:
                # Download and cache to disk for words
                cache_path = self._get_audio_cache_path(audio_key)
                success = await self._download_and_cache_audio(audio_url, cache_path)
                if success:
                    return {'type': 'file', 'path': cache_path}
                else:
                    # Failed to cache, return URL anyway
                    return {'type': 'url', 'path': audio_url}
            else:
                # For sentences, cache URL in LRU and return URL
                _sentence_audio_cache.set(audio_key, audio_url)
                return {'type': 'url', 'path': audio_url}

        except Exception as exc:
            logger.error(f"Error generating speech: {exc}")
            return None
