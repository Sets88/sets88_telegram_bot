"""
Shared aiohttp web server for all web applications.
Serves Greek learning app (/greek/), live calls (/call/) and user-generated apps (/apps/).
"""
import os
import re
import json as _json
from pathlib import Path
from aiohttp import web

import config
from logger import logger
from lib import public_files
from lib.audio import get_audio_format
from lib.storage import write_json
from lib.webapp_auth import create_app_token, is_user_allowed, is_valid_app_id, validate_app_token


DEFAULT_SYSTEM_PROMPT = 'You are a helpful assistant.'

CSP_COMMON = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://telegram.org; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: https:; "
    "media-src 'self' blob: https:; "
    "connect-src 'self' https:; "
)
CSP_DEFAULT = CSP_COMMON + "frame-ancestors 'none'"
# "sandbox" gives the app an opaque origin even if its page is opened directly
CSP_APP_FRAME = CSP_COMMON + (
    "frame-ancestors 'self'; "
    "sandbox allow-scripts allow-forms allow-modals allow-popups allow-downloads allow-pointer-lock"
)

# localStorage is unavailable in a sandboxed frame, so it is emulated:
# app_host.html passes saved data in window.name and stores the updates.
# window.name is kept up to date, because it is the only copy which survives a reload of the frame
APP_STORAGE_SHIM = """<script>(() => {
    let data = {};
    try { data = JSON.parse(window.name) || {}; } catch (e) {}
    data = Object.assign(Object.create(null), data);
    const save = () => {
        window.name = JSON.stringify(data);
        window.parent.postMessage({appStorage: window.name}, '*');
    };
    const methods = {
        getItem: key => String(key) in data ? data[String(key)] : null,
        setItem: (key, value) => { data[String(key)] = String(value); save(); },
        removeItem: key => { delete data[String(key)]; save(); },
        clear: () => { data = Object.create(null); save(); },
        key: index => Object.keys(data)[index] ?? null
    };
    const storage = new Proxy({}, {
        get: (_, key) => key === 'length' ? Object.keys(data).length : methods[key] ?? data[key],
        set: (_, key, value) => { methods.setItem(key, value); return true; },
        deleteProperty: (_, key) => { methods.removeItem(key); return true; },
        has: (_, key) => key in data || key in methods,
        ownKeys: () => Object.keys(data),
        getOwnPropertyDescriptor: (_, key) => key in data
            ? {value: data[key], writable: true, enumerable: true, configurable: true} : undefined
    });
    Object.defineProperty(window, 'localStorage', {value: storage, configurable: true});
})();</script>"""


def _inject_storage_shim(html: str) -> str:
    """Put the shim before any script of the app, but after doctype to not trigger quirks mode"""
    match = (
        re.search(r'<head(?:\s[^>]*)?>', html, re.IGNORECASE) or
        re.match(r'\s*<!doctype[^>]*>', html, re.IGNORECASE)
    )
    position = match.end() if match else 0
    return html[:position] + APP_STORAGE_SHIM + html[position:]


def _authenticate_request(request: web.Request):
    """
    Authenticate user-generated app by its token.
    Returns (user_id, app_id, None) or (None, None, error_response).
    """
    token = request.headers.get('X-Telegram-Init-Data', '')
    if not token:
        logger.error('Web app request: missing X-Telegram-Init-Data')
        return None, None, web.json_response({'error': 'Missing X-Telegram-Init-Data'}, status=401)

    result = validate_app_token(token)
    if not result:
        logger.error('Web app request: invalid app token')
        return None, None, web.json_response({'error': 'Invalid init data'}, status=401)

    user, app_id = result
    if not is_user_allowed(user['id']):
        logger.error(f"Web app request: forbidden user {user['id']}")
        return None, None, web.json_response({'error': 'Forbidden'}, status=403)
    return user['id'], app_id, None


async def _llm_complete(botnav, user_id: int, messages: list[dict], system: str | None, model: str | None = None) -> str:
    from lib.conversation_store import get_user_conversations
    from lib.llm import MessageRole
    from lib.llm_models import AVAILABLE_LLM_MODELS
    from lib.permissions import is_llm_model_allowed
    from lib.tool_context import ToolContext

    conversations = get_user_conversations(user_id)
    if not conversations:
        raise ValueError('No active conversation for this user')

    sub = conversations[0].invoke_subagent()

    # The caller is untrusted code, it must not reach user's memory and tools
    sub.memory = {}
    sub.set_config_param('memory', False)
    sub.set_config_param('tools', None)

    # Always replaced, otherwise the caller could read user's own system prompt
    sub.set_config_param('system_prompt', system or DEFAULT_SYSTEM_PROMPT)

    if model and model in AVAILABLE_LLM_MODELS:
        if not is_llm_model_allowed(user_id, AVAILABLE_LLM_MODELS[model]):
            raise PermissionError(f'Model {model!r} not allowed')
        sub.set_model(AVAILABLE_LLM_MODELS[model])

    for msg in messages:
        role = MessageRole.USER if msg.get('role') == 'user' else MessageRole.ASSISTANT
        sub.add_message(role, content=msg.get('content', ''))

    text_parts: list[str] = []
    async for chunk in sub.make_request(ToolContext(user_id=user_id, botnav=botnav)):
        if chunk:
            text_parts.append(chunk)

    return ''.join(text_parts)


class WebAppServer:
    """Central aiohttp application shared by all sub-apps."""

    def __init__(self, botnav) -> None:
        self.botnav = botnav
        # 4 MB body limit: quiz material can be a ~150k-char paste (~300 KB UTF-8 + JSON escaping)
        self.app = web.Application(middlewares=[self._middleware], client_max_size=4 * 1024 ** 2)
        self._setup_static()
        self._setup_routes()

    @web.middleware
    async def _middleware(self, request: web.Request, handler):
        logger.info(f"{request.method} {request.path} from {request.remote}")
        if request.method == 'OPTIONS':
            response = web.Response()
        else:
            try:
                response = await handler(request)
            except web.HTTPException as exc:
                response = web.json_response({'error': exc.reason}, status=exc.status)
            except Exception as exc:
                logger.exception(f"Handler error: {exc}")
                response = web.json_response({'error': 'Internal server error'}, status=500)
            logger.info(f"{request.method} {request.path} -> {response.status}")

        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, PUT, DELETE, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type, X-Telegram-Init-Data'
        response.headers.setdefault('Content-Security-Policy', CSP_DEFAULT)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers.setdefault('X-Frame-Options', 'DENY')
        return response

    def _setup_static(self) -> None:
        webapp_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'webapp'))

        greek_path = os.path.join(webapp_path, 'greek')
        if os.path.exists(greek_path):
            self.app.router.add_static('/greek/', path=greek_path, name='greek_static')
            logger.info(f"Serving /greek/ from {greek_path}")

        # Not a static route: apps directories also contain private settings of the users
        self.apps_path = Path(webapp_path) / 'apps'
        self.apps_path.mkdir(parents=True, exist_ok=True)
        self.app_host_path = Path(webapp_path) / 'app_host.html'
        self.app.router.add_get('/apps/{app_id}/index.html', self._handle_app_host)
        self.app.router.add_get('/apps/{app_id}/frame', self._handle_app_frame)
        logger.info(f"Serving /apps/ from {self.apps_path}")

    def _get_app_index(self, request: web.Request) -> Path:
        app_id = request.match_info['app_id']
        index_path = self.apps_path / app_id / 'index.html'
        if not is_valid_app_id(app_id) or not index_path.is_file():
            raise web.HTTPNotFound()
        return index_path

    async def _handle_app_host(self, request: web.Request) -> web.StreamResponse:
        """Trusted page which runs the app in a sandbox"""
        self._get_app_index(request)
        return web.FileResponse(self.app_host_path, headers={'Cache-Control': 'no-cache'})

    async def _handle_app_frame(self, request: web.Request) -> web.Response:
        """The app itself, untrusted code"""
        html = self._get_app_index(request).read_text(encoding='utf-8')
        return web.Response(
            text=_inject_storage_shim(html),
            content_type='text/html',
            headers={
                'Cache-Control': 'no-cache',
                'Content-Security-Policy': CSP_APP_FRAME,
                'X-Frame-Options': 'SAMEORIGIN'
            }
        )

    async def _handle_app_token(self, request: web.Request) -> web.Response:
        app_id = request.rel_url.query.get('app_id', '')
        if not is_valid_app_id(app_id):
            return web.json_response({'error': 'Invalid app_id'}, status=400)
        token = create_app_token(request.headers.get('X-Telegram-Init-Data', ''), app_id)
        if not token:
            return web.json_response({'error': 'Invalid init data'}, status=401)
        return web.json_response({'token': token})

    def _setup_routes(self) -> None:
        self.app.router.add_post('/api/app-token', self._handle_app_token)
        self.app.router.add_post('/api/llm', self._handle_llm)
        self.app.router.add_post('/api/replicate', self._handle_replicate)
        self.app.router.add_get('/api/models', self._handle_models)
        self.app.router.add_get(public_files.PUBLIC_PATH + '{name}', self._handle_media)
        self.app.router.add_get('/api/settings/get', self._handle_settings_get)
        self.app.router.add_post('/api/settings/set', self._handle_settings_set)

    async def _handle_media(self, request: web.Request) -> web.Response:
        """Input of a media model which accepts only urls, the random name is the only protection"""
        data = public_files.get_file(request.match_info['name'])
        if data is None:
            raise web.HTTPNotFound()
        content_type = 'audio/wav' if get_audio_format(data) == 'wav' else 'audio/mpeg'
        return web.Response(body=data, content_type=content_type, headers={'Cache-Control': 'no-store'})

    async def _handle_llm(self, request: web.Request) -> web.Response:
        user_id, _, err = _authenticate_request(request)
        if err:
            return err
        try:
            body = await request.json()
        except Exception:
            return web.json_response({'error': 'Invalid JSON'}, status=400)
        messages = body.get('messages')
        if not messages or not isinstance(messages, list):
            return web.json_response({'error': 'messages field required'}, status=400)
        system = body.get('system')
        model = body.get('model')
        try:
            text = await _llm_complete(self.botnav, user_id, messages, system, model)
        except PermissionError as exc:
            return web.json_response({'error': str(exc)}, status=403)
        except ValueError as exc:
            return web.json_response({'error': str(exc)}, status=503)
        return web.json_response({'text': text})

    async def _handle_replicate(self, request: web.Request) -> web.Response:
        user_id, _, err = _authenticate_request(request)
        if err:
            return err
        from lib import media_runner
        from lib.media_models import InputError, get_allowed_replicate_models
        from lib.media_usage import MediaLimitError
        from lib.permissions import is_replicate_available
        if not is_replicate_available(user_id):
            return web.json_response({'error': 'Replicate not available for this user'}, status=403)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({'error': 'Invalid JSON'}, status=400)
        model_name = body.get('model')
        input_data = body.get('input') or {}
        if not model_name:
            return web.json_response({'error': 'model field required'}, status=400)
        if not isinstance(input_data, dict):
            return web.json_response({'error': 'input has to be an object'}, status=400)
        if model_name not in get_allowed_replicate_models(user_id):
            return web.json_response({'error': f'Model {model_name!r} not allowed'}, status=403)
        from replicate.helpers import FileOutput
        try:
            output = await media_runner.run(user_id, model_name, input_data)
        except MediaLimitError as exc:
            return web.json_response({'error': str(exc)}, status=429)
        except InputError as exc:
            return web.json_response({'error': str(exc)}, status=400)
        except TimeoutError:
            return web.json_response({'error': 'The model has not finished in time'}, status=504)

        def _serialise(v):
            if isinstance(v, FileOutput):
                return v.url
            if isinstance(v, list):
                return [_serialise(i) for i in v]
            return v

        return web.json_response({'output': _serialise(output)})

    async def _handle_models(self, request: web.Request) -> web.Response:
        user_id, _, err = _authenticate_request(request)
        if err:
            return err
        from lib.llm_models import AVAILABLE_LLM_MODELS
        from lib.media_models import get_allowed_replicate_models
        from lib.structs import AIProvider
        llm_names = [x for x, y in AVAILABLE_LLM_MODELS.items() if y.provider == AIProvider.OPENROUTER]
        replicate_names = get_allowed_replicate_models(user_id)
        return web.json_response({'llm': llm_names, 'replicate': replicate_names})

    def _settings_path(self, app_id: str, user_id: int) -> Path:
        return self.apps_path / app_id / f'{user_id}.json'

    async def _handle_settings_get(self, request: web.Request) -> web.Response:
        user_id, app_id, err = _authenticate_request(request)
        if err:
            return err
        if request.rel_url.query.get('app_id', app_id) != app_id:
            return web.json_response({'error': 'Access to settings of another app is denied'}, status=403)
        path = self._settings_path(app_id, user_id)
        if not path.exists():
            return web.json_response({})
        return web.json_response(_json.loads(path.read_text(encoding='utf-8')))

    async def _handle_settings_set(self, request: web.Request) -> web.Response:
        user_id, app_id, err = _authenticate_request(request)
        if err:
            return err
        if request.rel_url.query.get('app_id', app_id) != app_id:
            return web.json_response({'error': 'Access to settings of another app is denied'}, status=403)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({'error': 'Invalid JSON'}, status=400)
        if 'key' not in body:
            return web.json_response({'error': 'key required'}, status=400)
        path = self._settings_path(app_id, user_id)
        settings = _json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        settings[body['key']] = body.get('value')
        write_json(path, settings)
        return web.json_response({'ok': True})


_server: WebAppServer | None = None


def get_server(botnav) -> WebAppServer:
    global _server
    if _server is None:
        _server = WebAppServer(botnav)
    return _server


async def start_server(botnav) -> None:
    """Start the shared web server, registering all sub-apps."""
    try:
        from greek_learning_module import GreekWebApp
        from live_call_module import LiveCallWebApp

        server = get_server(botnav)
        GreekWebApp(botnav, server.app)
        LiveCallWebApp(botnav, server.app)

        runner = web.AppRunner(server.app)
        await runner.setup()

        port = getattr(config, 'WEBAPP_PORT', 8180)
        site = web.TCPSite(runner, '0.0.0.0', port)
        await site.start()

        logger.info(f"Shared web app server started on http://0.0.0.0:{port}")
    except Exception as exc:
        logger.exception(f"Failed to start shared web app server: {exc}")
