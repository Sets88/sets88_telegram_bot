"""
Greek Learning Module - Telegram Bot Interface
Provides bot commands and navigation for Greek word learning
"""

from telebot.types import Message, WebAppInfo
from telebot import types
import os

import config
from typing import Any
from telebot_nav import TeleBotNav
from logger import logger
from lib.greek_learning import GreekLearningManager, ExerciseDirection
from lib.user_helpers import get_user_display_name


async def start_greek(botnav: TeleBotNav, message: Message) -> None:

    try:
        # Web App URL (will be configured in Phase 4)
        web_app_url = getattr(config, 'GREEK_LEARNING_WEBAPP_URL', 'http://localhost:8080/greek/') + 'index.html'

        # Create inline keyboard with Web App button
        markup = types.InlineKeyboardMarkup()
        web_app_button = types.InlineKeyboardButton(
            text="🇬🇷 Open Greek Learning App",
            web_app=WebAppInfo(url=web_app_url)
        )
        markup.add(web_app_button)

        await botnav.bot.send_message(
            message.chat.id,
            "Click the button below to open the Greek Learning Web App! 🎓",
            reply_markup=markup
        )

    except Exception as exc:
        logger.exception(f"Error opening Web App: {exc}")
        await botnav.bot.send_message(
            message.chat.id,
            "Web App is not available yet. Please try again later."
        )

    botnav.wipe_commands(message, preserve=['start'])
    botnav.add_command(message, 'greek', '🇬🇷 Greek Learning', start_greek)
    await botnav.send_commands(message)


# ========== Web App Server & API ==========

import random
import asyncio
from aiohttp import web
import os

from lib.greek_dungeon import Dungeon, DungeonError
from lib.greek_talk import Talk, TalkError
from lib.languages import STUDY_LANGUAGES
from lib.user_settings import GREEK_LEVELS, get_settings, set_setting
from lib.webapp_auth import is_user_allowed, validate_init_data
from lib.quiz import QuizManager, MAX_SOURCE_CHARS, SESSION_SIZE, DEFAULT_LANGUAGE


# Strong references to background quiz-generation tasks so they are not garbage collected
_BACKGROUND_TASKS: set = set()


class GreekWebApp:
    """
    Greek Learning API routes registered onto a shared aiohttp Application.
    Provides REST API endpoints for Greek word learning.
    """

    def __init__(self, botnav: TeleBotNav, app: web.Application):
        self.botnav = botnav
        self.app = app
        self._setup_routes()

    def _setup_routes(self):
        """Setup API routes"""
        # Health check endpoint (no auth required)
        self.app.router.add_get('/greek/api/health', self.health_check)

        # API endpoints
        self.app.router.add_get('/greek/api/words', self.get_words)
        self.app.router.add_get('/greek/api/learned', self.get_learned)
        self.app.router.add_post('/greek/api/fetch-words', self.fetch_words)
        self.app.router.add_post('/greek/api/add-word', self.add_custom_word)
        self.app.router.add_get('/greek/api/exercise', self.get_exercise)
        self.app.router.add_get('/greek/api/exercise/matching', self.get_matching_exercise)
        self.app.router.add_post('/greek/api/validate', self.validate_answer)
        self.app.router.add_post('/greek/api/validate-matching', self.validate_matching_answers)
        self.app.router.add_post('/greek/api/mark-learned', self.mark_learned)
        self.app.router.add_post('/greek/api/move-to-learning', self.move_to_learning)
        self.app.router.add_delete('/greek/api/words/{word_id}', self.delete_word)
        self.app.router.add_patch('/greek/api/words/{word_id}', self.update_word)
        self.app.router.add_get('/greek/api/stats', self.get_stats)
        self.app.router.add_get('/greek/api/word-details/{word_id}', self.get_word_details)
        self.app.router.add_get('/greek/api/word-forms-cached/{word_id}', self.get_word_forms_cached)
        self.app.router.add_post('/greek/api/word-forms', self.get_word_forms_by_text)
        self.app.router.add_post('/greek/api/translate', self.translate_to_greek)
        self.app.router.add_post('/greek/api/speak', self.generate_speech)
        self.app.router.add_post('/greek/api/anki-rate', self.rate_anki_card)

        self.app.router.add_get('/greek/api/settings', self.get_user_settings)
        self.app.router.add_post('/greek/api/settings', self.update_user_settings)

        # Quiz endpoints
        self.app.router.add_get('/greek/api/quizzes', self.list_quizzes)
        self.app.router.add_post('/greek/api/quizzes', self.create_quiz)
        self.app.router.add_get('/greek/api/quizzes/{quiz_id}', self.get_quiz)
        self.app.router.add_delete('/greek/api/quizzes/{quiz_id}', self.delete_quiz)
        self.app.router.add_get('/greek/api/quizzes/{quiz_id}/session', self.get_quiz_session)
        self.app.router.add_post('/greek/api/quizzes/{quiz_id}/result', self.record_quiz_result)

        # Labyrinth
        self.app.router.add_get('/greek/api/dungeon', self.get_dungeon)
        self.app.router.add_get('/greek/api/dungeon/audio', self.get_dungeon_audio)
        self.app.router.add_post('/greek/api/dungeon/{action}', self.play_dungeon)

        # Conversation practice
        self.app.router.add_get('/greek/api/talk', self.get_talk)
        self.app.router.add_post('/greek/api/talk/recognize', self.recognize_talk)
        self.app.router.add_post('/greek/api/talk/say-audio', self.say_audio_in_talk)
        self.app.router.add_post('/greek/api/talk/{action}', self.play_talk)

        logger.info("Greek Learning API routes configured")

    async def _authenticate(self, request: web.Request) -> dict | None:
        """Authenticate request using Telegram initData"""
        init_data = request.headers.get('X-Telegram-Init-Data')

        logger.info(f"Authentication attempt for {request.path}")

        if not init_data:
            logger.error("No X-Telegram-Init-Data header")
            return None

        logger.info(f"Validating initData (length: {len(init_data)})")
        user = validate_init_data(init_data)

        if user:
            user_id = user['id']
            if not is_user_allowed(user_id):
                logger.error(f"Forbidden user {user_id}")
                return None
            user_display_name = get_user_display_name(user_id)
            logger.info(f"Authentication successful for user {user_display_name} ({user_id})")
        else:
            logger.error("Authentication failed: invalid or expired initData")

        return user

    # ========== API Endpoints ==========

    async def health_check(self, request: web.Request) -> web.Response:
        """GET /api/greek/health - Health check endpoint (no auth)"""
        return web.json_response({
            'status': 'ok',
            'service': 'Greek Learning API',
            'version': '1.0.0'
        })

    async def get_words(self, request: web.Request) -> web.Response:
        """GET /api/greek/words - Get current learning words"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            manager = GreekLearningManager(user['id'])
            words = await manager.load_words()

            words_data = [w.to_dict() for w in words]
            return web.json_response({
                'words': words_data,
                'total_count': len(words_data)
            })

        except Exception as exc:
            logger.exception(f"Error getting words: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def get_learned(self, request: web.Request) -> web.Response:
        """GET /api/greek/learned - Get learned words"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            manager = GreekLearningManager(user['id'])
            learned = await manager.load_learned_words()

            learned_data = [w.to_dict() for w in learned]
            return web.json_response({
                'words': learned_data,
                'total_count': len(learned_data)
            })

        except Exception as exc:
            logger.exception(f"Error getting learned words: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def fetch_words(self, request: web.Request) -> web.Response:
        """POST /api/greek/fetch-words - Fetch new words from OpenAI"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            data = await request.json()
            count = data.get('count', 5)
            topic = data.get('topic', '').strip() or None

            if count < 1 or count > 600:
                return web.json_response({'error': 'Count must be between 1 and 600'}, status=400)

            manager = GreekLearningManager(user['id'])
            new_words = await manager.fetch_words_from_openai(count, topic=topic)

            if not new_words:
                return web.json_response({'error': 'Failed to fetch words'}, status=500)

            await manager.add_words(new_words)

            # Get updated word list
            all_words = await manager.load_words()

            return web.json_response({
                'new_words': [w.to_dict() for w in new_words],
                'total_count': len(all_words)
            })

        except Exception as exc:
            logger.exception(f"Error fetching words: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def get_exercise(self, request: web.Request) -> web.Response:
        """GET /api/greek/exercise - Generate exercise sentence"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            # Get word_id from query params (optional - random if not provided)
            word_id = request.rel_url.query.get('word_id')
            direction_str = request.rel_url.query.get('direction', 'random')

            # Get word_type filter (optional)
            word_type = request.rel_url.query.get('word_type', '').strip()
            word_types = [word_type] if word_type else None

            # Get verb form preferences (optional)
            verb_tenses_str = request.rel_url.query.get('verb_tenses', '')
            verb_persons_str = request.rel_url.query.get('verb_persons', '')

            verb_preferences = None
            if word_type == 'verb' and (verb_tenses_str or verb_persons_str):
                verb_preferences = {
                    'tenses': verb_tenses_str.split(',') if verb_tenses_str else [],
                    'persons': verb_persons_str.split(',') if verb_persons_str else []
                }
                logger.info(f"Verb preferences: {verb_preferences}")

            # Get topic bias (optional)
            topic = request.rel_url.query.get('topic', '').strip() or None

            manager = GreekLearningManager(user['id'])

            # Select word
            if word_id:
                word = await manager.get_word_by_id(word_id)
                if not word:
                    return web.json_response({'error': 'Word not found'}, status=404)
            else:
                # Use new method with filtering
                word = await manager.get_random_word(word_types=word_types)
                if not word:
                    error_msg = 'No words available'
                    if word_types:
                        error_msg += f' for type: {word_type}'
                    return web.json_response({'error': error_msg}, status=404)

            # Select direction
            if direction_str == 'random':
                direction = random.choice([ExerciseDirection.GREEK_TO_RUSSIAN, ExerciseDirection.RUSSIAN_TO_GREEK])
            else:
                try:
                    direction = ExerciseDirection(direction_str)
                except ValueError:
                    return web.json_response({'error': 'Invalid direction'}, status=400)

            # Generate exercise
            exercise = await manager.generate_exercise(word, direction, verb_preferences=verb_preferences, topic=topic)

            return web.json_response({
                'word_id': exercise.word_id,
                'direction': exercise.direction,
                'sentence': exercise.sentence,
                'sentence_translation': exercise.sentence_translation,
                'correct_answer': exercise.correct_answer,
                'translated_word': exercise.translated_word,
            })

        except Exception as exc:
            logger.exception(f"Error generating exercise: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def validate_answer(self, request: web.Request) -> web.Response:
        """POST /api/greek/validate - Validate user's answer"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            data = await request.json()
            word_id = data.get('word_id')
            user_answer = data.get('user_answer')
            correct_answer = data.get('correct_answer')  # Sent from client
            direction_str = data.get('direction')

            if not all([word_id, user_answer, correct_answer, direction_str]):
                return web.json_response({'error': 'Missing required fields'}, status=400)

            # Normalize answers for comparison (remove punctuation, lowercase, strip whitespace)
            import re
            def normalize_answer(text):
                # Remove common punctuation
                text = re.sub(r'[.,!?;:»«"""\'()—–\-\[\]]', '', text)
                # Remove extra whitespace and convert to lowercase
                return text.strip().lower()

            user_normalized = normalize_answer(user_answer)
            correct_normalized = normalize_answer(correct_answer)

            # Log for debugging
            logger.info(f"Answer validation: user='{user_answer}' (normalized: '{user_normalized}'), correct='{correct_answer}' (normalized: '{correct_normalized}')")

            # Validate answer
            is_correct = user_normalized == correct_normalized

            # Update statistics
            manager = GreekLearningManager(user['id'])
            direction = ExerciseDirection(direction_str)

            await manager.update_word_stats(word_id, is_correct)
            await manager.update_user_stats(direction, is_correct)

            # Get word for explanation
            word = await manager.get_word_by_id(word_id)
            if word:
                explanation = f"{'Correct' if is_correct else 'Incorrect'}! {word.greek} means '{word.russian}'"
            else:
                explanation = "Correct!" if is_correct else "Incorrect!"

            return web.json_response({
                'correct': is_correct,
                'correct_answer': correct_answer,
                'explanation': explanation
            })

        except Exception as exc:
            logger.exception(f"Error validating answer: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def mark_learned(self, request: web.Request) -> web.Response:
        """POST /api/greek/mark-learned - Mark word as learned"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            data = await request.json()
            word_id = data.get('word_id')

            if not word_id:
                return web.json_response({'error': 'Missing word_id'}, status=400)

            manager = GreekLearningManager(user['id'])
            success = await manager.mark_as_learned(word_id)

            if success:
                return web.json_response({
                    'success': True,
                    'message': 'Word marked as learned'
                })
            else:
                return web.json_response({'error': 'Word not found'}, status=404)

        except Exception as exc:
            logger.exception(f"Error marking learned: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def move_to_learning(self, request: web.Request) -> web.Response:
        """POST /api/greek/move-to-learning - Move word back to learning"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            data = await request.json()
            word_id = data.get('word_id')

            if not word_id:
                return web.json_response({'error': 'Missing word_id'}, status=400)

            manager = GreekLearningManager(user['id'])
            success = await manager.move_to_learning(word_id)

            if success:
                return web.json_response({
                    'success': True,
                    'message': 'Word moved back to learning'
                })
            else:
                return web.json_response({'error': 'Word not found'}, status=404)

        except Exception as exc:
            logger.exception(f"Error moving to learning: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def delete_word(self, request: web.Request) -> web.Response:
        """DELETE /api/greek/words/{word_id} - Delete word"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            word_id = request.match_info['word_id']

            manager = GreekLearningManager(user['id'])
            success = await manager.delete_word(word_id)

            if success:
                return web.json_response({'success': True})
            else:
                return web.json_response({'error': 'Word not found'}, status=404)

        except Exception as exc:
            logger.exception(f"Error deleting word: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def update_word(self, request: web.Request) -> web.Response:
        """PATCH /api/greek/words/{word_id} - Update word fields (e.g., lists)"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            word_id = request.match_info['word_id']
            data = await request.json()

            manager = GreekLearningManager(user['id'])
            updated_word = await manager.update_word(word_id, data)

            if updated_word:
                return web.json_response({
                    'success': True,
                    'word': updated_word.to_dict()
                })
            else:
                return web.json_response({'error': 'Word not found'}, status=404)

        except Exception as exc:
            logger.exception(f"Error updating word: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def get_stats(self, request: web.Request) -> web.Response:
        """GET /api/greek/stats - Get user statistics"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            manager = GreekLearningManager(user['id'])
            stats = await manager.load_stats()

            return web.json_response(stats.to_dict())

        except Exception as exc:
            logger.exception(f"Error getting stats: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def get_matching_exercise(self, request: web.Request) -> web.Response:
        """GET /api/greek/exercise/matching - Generate matching cards exercise"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            # Get direction from query params (optional - random if not provided)
            direction_str = request.rel_url.query.get('direction', 'greek_to_russian')

            # Get word_type filter (optional)
            word_type = request.rel_url.query.get('word_type', '').strip()
            word_types = [word_type] if word_type else None

            try:
                direction = ExerciseDirection(direction_str)
            except ValueError:
                direction = ExerciseDirection.GREEK_TO_RUSSIAN

            manager = GreekLearningManager(user['id'])
            exercise = await manager.generate_matching_cards_exercise(direction, word_types=word_types)

            if not exercise:
                error_msg = 'No words available'
                if word_types:
                    error_msg += f' for type: {word_type}'
                return web.json_response({'error': error_msg}, status=400)

            return web.json_response(exercise.to_dict())

        except Exception as exc:
            logger.exception(f"Error generating matching exercise: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def validate_matching_answers(self, request: web.Request) -> web.Response:
        """POST /api/greek/validate-matching - Update statistics for matching exercise"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            data = await request.json()
            results = data.get('results', [])  # List of {word_id: str, is_correct: bool}
            direction_str = data.get('direction', 'greek_to_russian')

            if not results:
                return web.json_response({'error': 'Missing results'}, status=400)

            try:
                direction = ExerciseDirection(direction_str)
            except ValueError:
                direction = ExerciseDirection.GREEK_TO_RUSSIAN

            manager = GreekLearningManager(user['id'])

            # Update statistics for each word
            for result in results:
                word_id = result.get('word_id')
                is_correct = result.get('is_correct', False)

                if word_id:
                    await manager.update_word_stats(word_id, is_correct)
                    await manager.update_user_stats(direction, is_correct)

            return web.json_response({
                'success': True,
                'message': f'Updated statistics for {len(results)} words'
            })

        except Exception as exc:
            logger.exception(f"Error validating matching answers: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def get_word_details(self, request: web.Request) -> web.Response:
        """GET /api/greek/word-details/{word_id} - Get detailed word information including forms"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            word_id = request.match_info['word_id']

            manager = GreekLearningManager(user['id'])

            # Try to find word in learning list
            word = await manager.get_word_by_id(word_id)

            # If not found, try learned list
            if not word:
                learned_words = await manager.load_learned_words()
                learned_word = next((w for w in learned_words if w.id == word_id), None)
                if not learned_word:
                    return web.json_response({'error': 'Word not found'}, status=404)

                # Convert learned word to word format for processing
                word_data = {
                    'id': learned_word.id,
                    'greek': learned_word.greek,
                    'russian': learned_word.russian,
                    'word_type': learned_word.word_type,
                    'level': learned_word.level
                }
            else:
                word_data = {
                    'id': word.id,
                    'greek': word.greek,
                    'russian': word.russian,
                    'word_type': word.word_type,
                    'level': word.level
                }

            # Generate word forms using OpenAI (with caching by word hash)
            forms = await manager.generate_word_forms(
                greek_word=word_data['greek'],
                russian_word=word_data['russian'],
                word_type=word_data['word_type']
            )

            return web.json_response({
                'id': word_data['id'],
                'greek': word_data['greek'],
                'russian': word_data['russian'],
                'word_type': word_data['word_type'],
                'level': word_data['level'],
                'forms': forms
            })

        except Exception as exc:
            logger.exception(f"Error getting word details: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def get_word_forms_cached(self, request: web.Request) -> web.Response:
        """GET /greek/api/word-forms-cached/{word_id} - Cache-first, AI fallback"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)
        try:
            word_id = request.match_info['word_id']
            manager = GreekLearningManager(user['id'])
            word = await manager.get_word_by_id(word_id)
            if not word:
                learned = await manager.load_learned_words()
                word = next((w for w in learned if w.id == word_id), None)
            if not word:
                return web.json_response({'error': 'Word not found'}, status=404)
            forms = await manager.generate_word_forms(word.greek, word.russian, word.word_type)
            return web.json_response({'forms': forms or []})
        except Exception as exc:
            logger.exception(f"Error getting word forms: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def get_word_forms_by_text(self, request: web.Request) -> web.Response:
        """POST /api/greek/word-forms - Get word forms for any Greek word (by text, not ID)"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            data = await request.json()
            greek_word = data.get('greek')
            russian_word = data.get('russian', '')
            word_type = data.get('word_type', 'unknown')

            if not greek_word:
                return web.json_response({'error': 'Missing greek word'}, status=400)

            manager = GreekLearningManager(user['id'])

            # Generate word forms using hash-based caching
            # This will work for any word, even if it's not in user's list
            forms = await manager.generate_word_forms(
                greek_word=greek_word,
                russian_word=russian_word,
                word_type=word_type
            )

            # Extract lemma from first form (if available)
            lemma = greek_word  # fallback to input word
            lemma_russian = russian_word  # fallback to input translation

            if forms and len(forms) > 0:
                first_form = forms[0]
                # Check if first form is labeled as lemma/base form
                if 'Lemma' in first_form.get('label', '') or 'Base form' in first_form.get('label', ''):
                    lemma = first_form.get('greek', greek_word)
                    lemma_russian = first_form.get('russian', russian_word)

            return web.json_response({
                'greek': greek_word,
                'russian': russian_word,
                'word_type': word_type,
                'lemma': lemma,
                'lemma_russian': lemma_russian,
                'forms': forms
            })

        except Exception as exc:
            logger.exception(f"Error getting word forms by text: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def translate_to_greek(self, request: web.Request) -> web.Response:
        """POST /greek/api/translate - Translate a word of the user's language to Greek"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            data = await request.json()
            text = data.get('text')

            if not text:
                return web.json_response({'error': 'Missing text'}, status=400)

            manager = GreekLearningManager(user['id'])
            translation = await manager.translate_to_greek(text)

            if not translation:
                return web.json_response({'error': 'Translation failed'}, status=500)

            return web.json_response(translation)

        except Exception as exc:
            logger.exception(f"Error translating to Greek: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def add_custom_word(self, request: web.Request) -> web.Response:
        """POST /api/greek/add-word - Add custom word from user input"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            data = await request.json()
            word_text = data.get('word', '').strip()
            language = data.get('language', 'auto')

            if not word_text:
                return web.json_response({'error': 'Word text is required'}, status=400)

            manager = GreekLearningManager(user['id'])

            # Add custom word (will auto-detect language or translate as needed)
            result = await manager.add_custom_word(word_text, language)

            if result.get('success'):
                return web.json_response({
                    'success': True,
                    'word': result['word'],
                    'message': 'Word added successfully'
                })
            else:
                return web.json_response({
                    'success': False,
                    'error': result.get('error', 'Failed to add word')
                }, status=400)

        except Exception as exc:
            logger.exception(f"Error adding custom word: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    @staticmethod
    def _get_speech_response(result: dict | None) -> web.StreamResponse:
        if not result:
            return web.json_response({'error': 'Failed to generate speech'}, status=500)

        result_type = result.get('type')
        result_path = result.get('path')

        if result_type == 'file':
            # Return audio file directly for words
            if not os.path.exists(result_path):
                return web.json_response({'error': 'Audio file not found'}, status=404)

            return web.FileResponse(
                result_path,
                headers={
                    'Content-Type': 'audio/mpeg',
                    'Cache-Control': 'public, max-age=86400'  # Cache for 1 day
                }
            )
        elif result_type == 'url':
            # Return JSON with URL for sentences
            return web.json_response({
                'success': True,
                'audio_url': result_path
            })
        else:
            return web.json_response({'error': 'Invalid result type'}, status=500)

    async def generate_speech(self, request: web.Request) -> web.Response:
        """
        POST /api/greek/speak - Generate speech audio from text
        Returns:
        - For words (≤3 words): audio file (binary)
        - For sentences (>3 words): JSON with audio_url
        """
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            data = await request.json()
            text = data.get('text', '').strip()
            language = data.get('language', 'auto')

            if not text:
                return web.json_response({'error': 'Text is required'}, status=400)

            manager = GreekLearningManager(user['id'])

            # Generate speech audio (returns dict with type and path)
            result = await manager.generate_speech(text, language)
            return self._get_speech_response(result)

        except Exception as exc:
            logger.exception(f"Error generating speech: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def rate_anki_card(self, request: web.Request) -> web.Response:
        """POST /greek/api/anki-rate - Submit SRS rating for an Anki card"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            body = await request.json()
            word_id = body.get('word_id')
            rating = body.get('rating')

            if not word_id or rating not in (0, 3, 5):
                return web.json_response({'error': 'Invalid params'}, status=400)

            manager = GreekLearningManager(user['id'])
            ok = await manager.update_word_srs(word_id, rating)
            if not ok:
                return web.json_response({'error': 'Word not found'}, status=404)

            return web.json_response({'ok': True})

        except Exception as exc:
            logger.exception(f"Error rating anki card: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    # ========== Labyrinth ==========

    async def get_dungeon(self, request: web.Request) -> web.Response:
        """GET /greek/api/dungeon - The hero and the current run"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)
        return web.json_response(await Dungeon(user['id']).get_state())

    async def get_dungeon_audio(self, request: web.Request) -> web.StreamResponse:
        """GET /greek/api/dungeon/audio - Sound of the current dictation, its text is not known to the app"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)
        dungeon = Dungeon(user['id'])
        try:
            text = await dungeon.get_audio_text()
        except DungeonError as exc:
            return web.json_response({'error': str(exc)}, status=409)
        response = self._get_speech_response(await dungeon.manager.generate_speech(text, 'greek'))
        # The address is the same for all words
        response.headers['Cache-Control'] = 'no-store'
        return response

    async def play_dungeon(self, request: web.Request) -> web.Response:
        """POST /greek/api/dungeon/{action} - A move of the player, returns the new state"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        dungeon = Dungeon(user['id'])
        # Parameters of a move with their types
        actions = {
            'start': (dungeon.start, {}),
            'give-up': (dungeon.give_up, {}),
            'enter': (dungeon.enter, {'floor': int, 'room': int}),
            'attack': (dungeon.attack, {'attack': str}),
            'answer': (dungeon.answer, {'task_id': str, 'answer': str}),
            'mute': (dungeon.mute, {}),
            'use': (dungeon.use_item, {'item': str}),
            'buy': (dungeon.buy, {'item': str}),
            'leave': (dungeon.leave_merchant, {}),
        }
        if request.match_info['action'] not in actions:
            return web.json_response({'error': 'Unknown action'}, status=404)
        action, params = actions[request.match_info['action']]

        try:
            data = await request.json() if params else {}
        except ValueError:
            data = None
        if not isinstance(data, dict) or any(type(data.get(x)) is not params[x] for x in params):
            return web.json_response({'error': 'Invalid params'}, status=400)

        try:
            return web.json_response(await action(*(data[x] for x in params)))
        except DungeonError as exc:
            return web.json_response({'error': str(exc)}, status=409)

    # ========== Conversation practice ==========

    async def get_talk(self, request: web.Request) -> web.Response:
        """GET /greek/api/talk - Topics and the current talk"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)
        return web.json_response(await Talk(user['id']).get_state())

    async def recognize_talk(self, request: web.Request) -> web.Response:
        """POST /greek/api/talk/recognize - The body is a recording, returns its text"""
        return await self._use_recording(request, is_answer=False)

    async def say_audio_in_talk(self, request: web.Request) -> web.Response:
        """POST /greek/api/talk/say-audio - The body is a recording, returns the new state of the talk"""
        return await self._use_recording(request, is_answer=True)

    async def _use_recording(self, request: web.Request, is_answer: bool) -> web.Response:
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)
        talk = Talk(user['id'])
        try:
            recording = await request.read()
            return web.json_response(
                await talk.say_audio(recording) if is_answer else {'text': await talk.recognize(recording)}
            )
        except web.HTTPRequestEntityTooLarge:
            return web.json_response({'error': 'The recording is too long'}, status=413)
        except TalkError as exc:
            return web.json_response({'error': str(exc)}, status=409)

    async def play_talk(self, request: web.Request) -> web.Response:
        """POST /greek/api/talk/{action} - Returns the new state of the talk"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        talk = Talk(user['id'])
        # An action, its parameters and their types
        actions: dict[str, tuple[Any, dict[str, type]]] = {
            'start': (talk.start, {'topic': str}),
            'say': (talk.say, {'text': str}),
            'ask': (talk.ask_about, {'message_id': str, 'text': str}),
            'undo': (talk.undo, {}),
            'finish': (talk.finish, {}),
            'add-word': (talk.add_word, {'number': int}),
            'close': (talk.close, {}),
        }
        if request.match_info['action'] not in actions:
            return web.json_response({'error': 'Unknown action'}, status=404)
        action, params = actions[request.match_info['action']]

        args = []
        if params:
            try:
                data = await request.json()
            except ValueError:
                data = None
            if not isinstance(data, dict) or any(type(data.get(x)) is not param_type for x, param_type in params.items()):
                return web.json_response({'error': 'Invalid params'}, status=400)
            args = [data[x] for x in params]

        try:
            return web.json_response(await action(*args))
        except TalkError as exc:
            return web.json_response({'error': str(exc)}, status=409)

    # ========== Settings Endpoints ==========

    @staticmethod
    def _get_settings_data(user_id: int) -> dict:
        settings = get_settings(user_id)
        return {
            'level': settings['greek_level'],
            'levels': GREEK_LEVELS,
            'language': settings['greek_language'],
            'languages': STUDY_LANGUAGES
        }

    async def get_user_settings(self, request: web.Request) -> web.Response:
        """GET /greek/api/settings - Language level of the user and the language Greek is learned from"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        return web.json_response(self._get_settings_data(user['id']))

    async def update_user_settings(self, request: web.Request) -> web.Response:
        """POST /greek/api/settings - Set 'level' and/or 'language', words and sentences are generated for them"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            data = await request.json()
        except ValueError:
            data = None
        if not isinstance(data, dict) or not data.keys() & {'level', 'language'}:
            return web.json_response({'error': 'Invalid params'}, status=400)

        if 'level' in data and data['level'] not in GREEK_LEVELS:
            return web.json_response({'error': 'Unknown level'}, status=400)
        if 'language' in data and data['language'] not in list(STUDY_LANGUAGES):
            return web.json_response({'error': 'Unknown language'}, status=400)

        for key in ('level', 'language'):
            if key in data:
                set_setting(user['id'], f'greek_{key}', data[key])
        return web.json_response(self._get_settings_data(user['id']))

    # ========== Quiz Endpoints ==========

    async def list_quizzes(self, request: web.Request) -> web.Response:
        """GET /greek/api/quizzes - List the user's quizzes (metadata only)"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            manager = QuizManager(user['id'])
            quizzes = await manager.list_quizzes()

            return web.json_response({
                'quizzes': quizzes,
                'total_count': len(quizzes),
                'max_source_chars': MAX_SOURCE_CHARS
            })

        except Exception as exc:
            logger.exception(f"Error listing quizzes: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def create_quiz(self, request: web.Request) -> web.Response:
        """POST /greek/api/quizzes - Create a quiz from Markdown material"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            body = await request.json()
            title = body.get('title', '')
            content = body.get('content', '')

            # 'auto' (or absent) follows the user's Telegram language; 'none' disables translation
            target_code = body.get('target_language', 'auto')
            if target_code == 'auto':
                target_code = user.get('language_code') or DEFAULT_LANGUAGE
            elif target_code == 'none':
                target_code = None

            manager = QuizManager(user['id'])

            try:
                quiz = await manager.create_quiz(title, content, target_code)
            except ValueError as exc:
                return web.json_response({'error': str(exc)}, status=400)

            # Generation runs in the background; the client polls for progress
            task = asyncio.create_task(manager.generate(quiz.id, content))
            _BACKGROUND_TASKS.add(task)
            task.add_done_callback(_BACKGROUND_TASKS.discard)

            return web.json_response({'quiz': quiz.meta_dict()})

        except Exception as exc:
            logger.exception(f"Error creating quiz: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def get_quiz(self, request: web.Request) -> web.Response:
        """GET /greek/api/quizzes/{quiz_id} - Quiz metadata / generation progress"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            manager = QuizManager(user['id'])
            quiz = await manager.load_quiz(request.match_info['quiz_id'])

            if quiz is None:
                return web.json_response({'error': 'Quiz not found'}, status=404)

            return web.json_response({'quiz': quiz.meta_dict()})

        except Exception as exc:
            logger.exception(f"Error getting quiz: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def delete_quiz(self, request: web.Request) -> web.Response:
        """DELETE /greek/api/quizzes/{quiz_id} - Delete a quiz"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            manager = QuizManager(user['id'])
            deleted = await manager.delete_quiz(request.match_info['quiz_id'])

            if not deleted:
                return web.json_response({'error': 'Quiz not found'}, status=404)

            return web.json_response({'ok': True})

        except Exception as exc:
            logger.exception(f"Error deleting quiz: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def get_quiz_session(self, request: web.Request) -> web.Response:
        """GET /greek/api/quizzes/{quiz_id}/session - Random questions with shuffled options"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            quiz_id = request.match_info['quiz_id']

            try:
                count = int(request.query.get('count', SESSION_SIZE))
            except ValueError:
                count = SESSION_SIZE
            count = max(1, min(100, count))

            manager = QuizManager(user['id'])
            quiz = await manager.load_quiz(quiz_id)

            if quiz is None:
                return web.json_response({'error': 'Quiz not found'}, status=404)

            if quiz.status != 'ready':
                return web.json_response({'error': f'Quiz is not ready yet ({quiz.status})'}, status=409)

            questions = await manager.build_session(quiz_id, count)

            return web.json_response({
                'quiz_id': quiz.id,
                'title': quiz.title,
                'source_language': quiz.source_language,
                'target_language': quiz.target_language,
                'questions': questions
            })

        except Exception as exc:
            logger.exception(f"Error building quiz session: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)

    async def record_quiz_result(self, request: web.Request) -> web.Response:
        """POST /greek/api/quizzes/{quiz_id}/result - Record a finished session"""
        user = await self._authenticate(request)
        if not user:
            return web.json_response({'error': 'Unauthorized'}, status=401)

        try:
            body = await request.json()

            try:
                correct = int(body.get('correct'))
                total = int(body.get('total'))
            except (TypeError, ValueError):
                return web.json_response({'error': 'Invalid params'}, status=400)

            if total < 1 or not (0 <= correct <= total):
                return web.json_response({'error': 'Invalid params'}, status=400)

            manager = QuizManager(user['id'])
            meta = await manager.record_result(request.match_info['quiz_id'], correct, total)

            if meta is None:
                return web.json_response({'error': 'Quiz not found'}, status=404)

            return web.json_response({'quiz': meta})

        except Exception as exc:
            logger.exception(f"Error recording quiz result: {exc}")
            return web.json_response({'error': 'Internal server error'}, status=500)


