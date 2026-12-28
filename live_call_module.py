"""Live voice call with a model in a Mini App: the button in the chat, the page and its WebSocket"""
import base64
import json
import os

import aiohttp
from aiohttp import web
from telebot.types import Message, ReactionTypeEmoji, WebAppInfo

import config
from lib.call_session import MAX_PAGE_MESSAGE, PHOTO_PREFIX, CallSession, active_calls
from lib.chat_call import ChatCall
from lib.live_call import CALL_TYPES as LIVE_CALL_TYPES, is_call_available
from lib.languages import LANGUAGES
from lib.reply_context import get_reply_context
from lib.webapp_auth import is_user_allowed, validate_init_data
from logger import logger
from telebot_nav import TeleBotNav, get_app_page


PAGE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), 'webapp', 'call'))
AUTH_TIMEOUT = 10

# The first one is the default
CALL_TYPES = {**LIVE_CALL_TYPES, ChatCall.model: ChatCall}


def get_call_types() -> dict[str, type[CallSession]]:
    return CALL_TYPES if config.OPENROUTER_API_KEY else {ChatCall.model: ChatCall}


PAGE_CSP = (
    "default-src 'self'; "
    "script-src 'self' https://telegram.org; "
    "style-src 'self' 'unsafe-inline'; "
    "connect-src 'self' wss:; "  # old Safari doesn't include WebSocket in 'self'
    "frame-ancestors 'none'"
)


def get_call_page() -> WebAppInfo | None:
    return get_app_page(f"{config.WEBAPP_BASE_URL.rstrip('/')}/call/index.html")


async def handle_chat_message(botnav: TeleBotNav, message: Message) -> bool:
    """Text and photos sent during a call belong to it"""
    call = active_calls.get(botnav.get_user(message).id)
    if not call or message.chat.type != 'private' or message.content_type not in ('text', 'photo'):
        return False

    text = (message.text if message.content_type == 'text' else message.caption) or ''
    if text.startswith('/'):
        return False

    if message.content_type == 'photo':
        file_info = await botnav.bot.get_file(message.photo[-1].file_id)
        image = await botnav.bot.download_file(file_info.file_path)
        if not await call.add_photo(PHOTO_PREFIX + base64.b64encode(image).decode()):
            await botnav.bot.send_message(message.chat.id, f'{call.title} can not see photos, or the call is not ready yet')
            return True
        if not text:
            # The answer comes when the user asks about the photo
            try:
                await botnav.bot.set_message_reaction(message.chat.id, message.message_id, [ReactionTypeEmoji('👀')])
            except Exception as exc:
                logger.warning(f'Failed to set a reaction: {type(exc).__name__}')
            return True

    context = get_reply_context(message)
    # When the call has not started yet, the usual model answers
    return await call.add_text(f'{context}\n\n{text}' if context else text)


class LiveCallWebApp:
    def __init__(self, botnav: TeleBotNav, app: web.Application) -> None:
        self.botnav = botnav
        app.router.add_get('/call/api/ws', self.handle_call)
        app.router.add_get('/call/api/models', self.get_models)
        app.router.add_get('/call/index.html', self.get_page)
        app.router.add_static('/call/', path=PAGE_PATH)

    async def get_page(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(
            os.path.join(PAGE_PATH, 'index.html'),
            headers={'Cache-Control': 'no-cache', 'Content-Security-Policy': PAGE_CSP}
        )

    async def get_models(self, request: web.Request) -> web.Response:
        # Voices of the calls with the model of the chat depend on the settings of the user
        user = validate_init_data(request.headers.get('X-Telegram-Init-Data') or '')
        user_id = user['id'] if user and is_user_allowed(user['id']) else None
        return web.json_response({
            'max_minutes': config.LIVE_CALL_MAX_MINUTES,
            'languages': {code: name for code, (name, _) in LANGUAGES.items()},
            'models': [
                {'id': x.model, 'title': x.title, 'photos': x.accepts_photos, 'voices': x.get_voices(user_id)} for x in get_call_types().values()
            ]
        })

    async def handle_call(self, request: web.Request) -> web.WebSocketResponse:
        page = web.WebSocketResponse(heartbeat=20, max_msg_size=MAX_PAGE_MESSAGE)
        await page.prepare(request)
        try:
            user, options = await self._authenticate(page)
            if user:
                call_types = get_call_types()
                call_type = call_types.get(str(options.get('model'))) or next(iter(call_types.values()))
                language = options.get('language')
                is_chosen = isinstance(language, str) and language in LANGUAGES
                if not is_chosen:
                    language = user.get('language_code')  # of the interface
                call = call_type(self.botnav, user['id'], page, language, str(options.get('voice')))
                call.is_language_chosen = is_chosen
                await call.run()
        except Exception as exc:
            logger.exception(exc)
        await page.close()
        return page

    @staticmethod
    async def _authenticate(page: web.WebSocketResponse) -> tuple[dict | None, dict]:
        """Browsers can not send headers with WebSocket, and a url gets into logs, so initData is the first message"""
        try:
            message = await page.receive(timeout=AUTH_TIMEOUT)
            data = json.loads(message.data) if message.type == aiohttp.WSMsgType.TEXT else {}
            init_data = str(data['init_data'])
        except (TimeoutError, KeyError, TypeError, ValueError):
            init_data, data = '', {}
        user = validate_init_data(init_data)
        if user and is_user_allowed(user['id']) and is_call_available(user['id']):
            return user, data
        if not page.closed:
            reason = 'Live calls are not available to you' if user else 'Open the page from the bot once again'
            await page.send_json({'type': 'ended', 'reason': reason})
        return None, {}
