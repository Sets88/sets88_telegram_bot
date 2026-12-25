"""Live voice call with a model in a Mini App: the button in the chat, the page and its WebSocket"""
import json
import os

import aiohttp
from aiohttp import web
from telebot import types
from telebot.types import Message, WebAppInfo

import config
from lib.live_call import CALL_TYPES, MAX_PAGE_MESSAGE, is_call_available
from lib.webapp_auth import is_user_allowed, validate_init_data
from logger import logger
from telebot_nav import TeleBotNav


PAGE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), 'webapp', 'call'))
AUTH_TIMEOUT = 10

PAGE_CSP = (
    "default-src 'self'; "
    "script-src 'self' https://telegram.org; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' blob:; "
    "connect-src 'self' wss:; "  # old Safari doesn't include WebSocket in 'self'
    "frame-ancestors 'none'"
)


async def start_call(botnav: TeleBotNav, message: Message) -> None:
    markup = types.InlineKeyboardMarkup()
    markup.add(types.InlineKeyboardButton(
        text='📞 Call', web_app=WebAppInfo(url=f"{config.WEBAPP_BASE_URL.rstrip('/')}/call/index.html")
    ))
    await botnav.bot.send_message(
        message.chat.id,
        f'Talk to the model by voice, up to {config.LIVE_CALL_MAX_MINUTES} minutes per call:',
        reply_markup=markup
    )


class LiveCallWebApp:
    def __init__(self, app: web.Application) -> None:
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
        return web.json_response([
            {'id': x.model, 'title': x.title, 'photos': x.accepts_photos, 'voices': x.voices} for x in CALL_TYPES.values()
        ])

    async def handle_call(self, request: web.Request) -> web.WebSocketResponse:
        page = web.WebSocketResponse(heartbeat=20, max_msg_size=MAX_PAGE_MESSAGE)
        await page.prepare(request)
        try:
            user, options = await self._authenticate(page)
            if user:
                call_type = CALL_TYPES.get(str(options.get('model'))) or next(iter(CALL_TYPES.values()))
                await call_type(user['id'], page, user.get('language_code'), str(options.get('voice'))).run()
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
