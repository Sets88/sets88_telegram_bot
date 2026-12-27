import os
import sys
import json

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")


if not os.path.exists(CONFIG_PATH):
    print(f'{CONFIG_PATH} not found')
    sys.exit(1)


configdata = json.load(open(CONFIG_PATH, 'r'))

ALLOWED_USER_IDS = configdata['ALLOWED_USER_IDS']
OPENAI_API_KEY = configdata.get('OPENAI_API_KEY', None)
OLLAMA_HOST = configdata.get('OLLAMA_HOST', None)

TELEGRAM_TOKEN = configdata['TELEGRAM_TOKEN']

REPLICATE_API_KEY = configdata.get('REPLICATE_API_KEY', None)

ANTHROPIC_API_KEY = configdata.get('ANTHROPIC_API_KEY', None)

DEFAULT_LLM_MODEL = configdata.get('DEFAULT_LLM_MODEL', 'claude-haiku-5-5')

OPENROUTER_API_KEY = configdata.get('OPENROUTER_API_KEY', None)

YT_DL_DIR = configdata.get('YT_DL_DIR', None)
YT_DL_URL = configdata.get('YT_DL_URL', None)

USER_PERMISSIONS = configdata.get('USER_PERMISSIONS', {})

# Paid media runs a day for every user except admins, like {"image": 100, "video": 10, "music": 20, "speech": 200}
MEDIA_DAILY_LIMITS = configdata.get('MEDIA_DAILY_LIMITS', {})

# The app with games, movies, books, links and notes, every user sets their own API token
INTERESTS_BASE_URL = configdata.get('INTERESTS_BASE_URL', None)

# A live call costs about $0.05-0.08 per minute, OpenRouter ends it after 30 minutes anyway
LIVE_CALL_MAX_MINUTES = configdata.get('LIVE_CALL_MAX_MINUTES', 15)

# Web App server configuration
WEBAPP_PORT = configdata.get('WEBAPP_PORT', 8180)
GREEK_LEARNING_WEBAPP_URL = configdata.get('GREEK_LEARNING_WEBAPP_URL', f'http://localhost:{WEBAPP_PORT}/greek/')
# Base URL for user-generated apps (defaults to the same host as the greek app)
WEBAPP_BASE_URL = configdata.get('WEBAPP_BASE_URL', f'http://localhost:{WEBAPP_PORT}')