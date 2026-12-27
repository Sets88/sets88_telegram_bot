import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Real config.json must not be needed to run the tests
sys.modules.setdefault('config', SimpleNamespace(
    TELEGRAM_TOKEN='1:dummy',
    ALLOWED_USER_IDS={'1': 'Owner', '2': 'Friend'},
    USER_PERMISSIONS={'default': {'can_use_tools': True}},
    OPENAI_API_KEY='dummy',
    ANTHROPIC_API_KEY='dummy',
    OPENROUTER_API_KEY='dummy',
    REPLICATE_API_KEY=None,
    OLLAMA_HOST='http://127.0.0.1:1',
    DEFAULT_LLM_MODEL='claude-haiku-5-5',
    INTERESTS_BASE_URL='https://interests.test',
    LIVE_CALL_MAX_MINUTES=15,
    WEBAPP_BASE_URL='https://bot.test',
))

from lib import media_usage  # noqa: E402
from logger import logger  # noqa: E402

# Tests must not write to the log of the bot
for handler in [x for x in logger.handlers if hasattr(x, 'baseFilename')]:
    logger.removeHandler(handler)


@pytest.fixture(autouse=True)
def media_usage_file(tmp_path, monkeypatch):
    """Runs of paid models are counted in a file, tests must not touch the real one"""
    path = str(tmp_path / 'media_usage.json')
    monkeypatch.setattr(media_usage, 'get_path', lambda: path)
    monkeypatch.setattr(media_usage, '_usage', None)
    return path
