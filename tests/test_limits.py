"""Limits, cancellation and confirmation of what costs money or can't be undone"""
import asyncio
import json
import os
import threading
import time
from types import SimpleNamespace

import httpx
import openai
import pytest
from replicate.exceptions import ModelError
from replicate.helpers import FileOutput

import config
import webapp_server
import youtube_dl_module
from lib import agent_loop, confirmation, interests, media_runner, media_usage, replicate_client, threads, tool_context
from lib.agents import ReplicateAgentTool
from lib.interests import InterestsWriteTool
from lib.llm import ConversationManager
from lib.media_models import InputError
from lib.media_usage import MediaLimitError
from lib.replicate_client import PredictionLost
from lib.speech_models import SpeechServiceError
from lib.structs import ToolError
from lib.tool_context import ToolContext
from telebot_nav import TeleBotNav


VIDEO = {'model': 'veo-3.1-fast', 'input': {'prompt': 'a cat'}}


class Bot:
    def __init__(self):
        self.sent = []
        self.failing = ()

    def __getattr__(self, name):
        async def method(*args, **kwargs):
            if name in self.failing:
                raise RuntimeError(f'{name} has failed')
            self.sent.append((name, args, kwargs))
            return SimpleNamespace(message_id=5)
        return method

    def names(self):
        return [x[0] for x in self.sent if x[0] != 'send_chat_action']


@pytest.fixture
def nav():
    nav = TeleBotNav('1:dummy', access_checker=lambda user_id: True)
    nav.bot = Bot()
    return nav


@pytest.fixture
def replicate(monkeypatch):
    monkeypatch.setattr(config, 'REPLICATE_API_KEY', 'dummy')
    monkeypatch.setattr(config, 'USER_PERMISSIONS', {
        '1': {'is_admin': True}, 'default': {'can_use_replicate_models': True, 'media_daily_limits': {'video': 2}}
    })
    monkeypatch.setattr(FileOutput, 'read', lambda self: b'data')
    state = SimpleNamespace(calls=[], error=None)

    def execute(replicate_id, data, stop=None):
        state.calls.append(replicate_id)
        if state.error:
            raise state.error
        return FileOutput('https://replicate.delivery/x.mp4', None)
    monkeypatch.setattr(replicate_client, 'replicate_execute', execute)
    return state


async def until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(.005)


async def press(nav, text, user_id):
    """The last question of the bot"""
    await until(lambda: any(x[2].get('reply_markup') for x in nav.bot.sent))
    markup = [x[2]['reply_markup'] for x in nav.bot.sent if x[2].get('reply_markup')][-1]
    button = next(x for row in markup.keyboard for x in row if text in x.text)
    handler = nav.buttons[button.callback_data]
    await handler(nav, SimpleNamespace(from_user=SimpleNamespace(id=user_id)))


def test_failed_status_does_not_lose_the_result(nav):
    nav.bot.failing = ('send_chat_action',)

    async def work():
        await asyncio.sleep(.05)
        return 'paid'
    assert asyncio.run(nav.await_coro_sending_action(1, work())) == 'paid'


def test_cancellation_stops_the_work(nav):
    log = []

    async def work():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            log.append('stopped')
            raise

    async def main():
        task = asyncio.create_task(nav.await_coro_sending_action(1, work()))
        await asyncio.sleep(.02)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert log == ['stopped'] and len(asyncio.all_tasks()) <= 2  # the status is not shown anymore
    asyncio.run(main())


@pytest.mark.parametrize('is_cancelled', [True, False])
def test_thread_is_told_to_stop(is_cancelled):
    stopped = threading.Event()

    def work(stop):
        if stop.wait(5):
            stopped.set()

    async def main():
        task = asyncio.create_task(threads.run_stoppable(threads.MEDIA_THREADS, 5 if is_cancelled else .05, work))
        await asyncio.sleep(.02)
        if is_cancelled:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if is_cancelled else TimeoutError):
            await task
        assert await asyncio.to_thread(stopped.wait, 2)
    asyncio.run(main())


def test_stop_cancels_the_prediction(monkeypatch, replicate):
    monkeypatch.undo()
    calls = []
    prediction = SimpleNamespace(
        status='processing', reload=lambda: calls.append('reload'), cancel=lambda: calls.append('cancel')
    )
    client = SimpleNamespace(models=SimpleNamespace(predictions=SimpleNamespace(create=lambda *args, **kwargs: prediction)))
    monkeypatch.setattr(replicate_client, 'replicate_client', client)
    monkeypatch.setattr(replicate_client, 'STOPPABLE_POLL_INTERVAL', .01)
    monkeypatch.setattr(media_runner, 'get_allowed_models', lambda user_id: ['veo-3.1-fast'])
    monkeypatch.setattr(media_usage, 'get_limit', lambda user_id, kind: None)
    monkeypatch.setattr(media_usage, '_change', lambda *args: None)

    async def main():
        task = asyncio.create_task(media_runner.run(2, 'veo-3.1-fast', {'prompt': 'x'}))
        await until(lambda: calls)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await until(lambda: 'cancel' in calls)
    asyncio.run(main())


REQUEST = httpx.Request('POST', 'https://api.test')


def caused(exc, cause):
    exc.__cause__ = cause
    return exc


@pytest.mark.parametrize('error,is_free', [
    (openai.BadRequestError('refused', response=httpx.Response(400, request=REQUEST), body=None), True),
    (caused(openai.APIConnectionError(request=REQUEST), httpx.ConnectError('no route')), True),
    (caused(openai.APITimeoutError(request=REQUEST), httpx.ReadTimeout('slow')), False),
    (SpeechServiceError('OpenRouter 402'), True),
    (httpx.ConnectError('no route'), True),
    (httpx.ReadTimeout('slow'), False),
    (PredictionLost('the connection is lost'), False),
])
def test_refused_runs_are_not_counted(monkeypatch, error, is_free):
    log = []
    monkeypatch.setattr(media_usage, 'reserve', lambda *args: log.append('reserve'))
    monkeypatch.setattr(media_usage, 'refund', lambda *args: log.append('refund'))

    async def main():
        with pytest.raises(type(error)):
            async with media_runner.paid_run(2, 'image'):
                raise error
    asyncio.run(main())
    assert log == (['reserve', 'refund'] if is_free else ['reserve'])


def test_daily_limit(replicate, media_usage_file):
    def make(user_id=2):
        return asyncio.run(media_runner.run(user_id, 'veo-3.1-fast', {'prompt': 'x'}))
    make()
    replicate.error = ModelError(SimpleNamespace(error='NSFW'))
    with pytest.raises(ModelError):
        make()  # it is not paid
    replicate.error = None
    with pytest.raises(InputError):
        asyncio.run(media_runner.run(2, 'veo-3.1-fast', {'prompt': 'x', 'duration': 555}))
    make()
    calls = len(replicate.calls)
    media_usage._usage = None  # a restart
    with pytest.raises(MediaLimitError, match='2 for video'):
        make()
    assert len(replicate.calls) == calls
    make(user_id=3)
    for _ in range(3):
        make(user_id=1)  # an admin
    with open(media_usage_file) as fh:
        usage = json.load(fh)
    usage['date'] = '2020-01-01'
    with open(media_usage_file, 'w') as fh:
        json.dump(usage, fh)
    media_usage._usage = None
    make()


def test_runs_of_one_user_wait_for_each_other(monkeypatch, replicate):
    running, most = [], []
    ready = threading.Event()

    def execute(replicate_id, data, stop=None):
        running.append(1)
        most.append(len(running))
        ready.wait(5)
        running.pop()
        return FileOutput('https://replicate.delivery/x.png', None)
    monkeypatch.setattr(replicate_client, 'replicate_execute', execute)

    async def main():
        limit = media_runner.MAX_USER_RUNS + media_runner.MAX_USER_QUEUE
        tasks = [asyncio.create_task(media_runner.run(1, 'nano-banana-3', {'prompt': 'x'})) for _ in range(limit)]
        await until(lambda: len(running) == media_runner.MAX_USER_RUNS)
        with pytest.raises(MediaLimitError, match='at once'):
            await media_runner.run(1, 'nano-banana-3', {'prompt': 'x'})
        started = time.monotonic()
        await asyncio.to_thread(lambda: None)  # the common threads are free
        assert time.monotonic() - started < 1
        ready.set()
        await asyncio.gather(*tasks)
    asyncio.run(main())
    assert max(most) == media_runner.MAX_USER_RUNS


@pytest.mark.parametrize('button,is_made', [('Yes', True), ('No', False)])
def test_video_is_confirmed(nav, replicate, button, is_made):
    async def main():
        context = ToolContext(user_id=2, chat_id=-5, botnav=nav)
        task = asyncio.create_task(ReplicateAgentTool().execute(ConversationManager(), dict(VIDEO), context))
        await press(nav, button, user_id=3)  # somebody else in the group
        await asyncio.sleep(.02)
        assert not task.done() and not replicate.calls and context.budget.questions == 1
        await press(nav, button, user_id=2)
        if is_made:
            assert 'already sent' in await task
        else:
            with pytest.raises(ToolError, match='refused'):
                await task
        await until(lambda: 'edit_message_text' in nav.bot.names())  # the buttons are removed
        assert not context.budget.questions
    asyncio.run(main())
    assert bool(replicate.calls) == is_made
    # Everything goes to the chat where it was asked for
    assert {x[1][0] for x in nav.bot.sent if x[0] in ('send_message', 'send_video')} == {-5}


def test_question_without_an_answer(monkeypatch, nav, replicate):
    monkeypatch.setattr(confirmation, 'CONFIRMATION_TIMEOUT', .05)
    with pytest.raises(ToolError, match='in time'):
        asyncio.run(ReplicateAgentTool().execute(ConversationManager(), dict(VIDEO), ToolContext(user_id=2, botnav=nav)))
    with pytest.raises(ToolError, match='confirmation'):
        asyncio.run(ReplicateAgentTool().execute(ConversationManager(), dict(VIDEO), ToolContext(user_id=2)))
    assert not replicate.calls


def test_undelivered_result_is_not_made_again(nav, replicate):
    nav.bot.failing = ('send_audio', 'send_message')
    params = {'model': 'lyria-4', 'input': {'prompt': 'x'}}
    result = asyncio.run(ReplicateAgentTool().execute(ConversationManager(), params, ToolContext(user_id=2, botnav=nav)))
    assert 'Do not make it again' in json.loads(result)['status'] and len(replicate.calls) == 1


def test_limits_of_one_answer(monkeypatch):
    monkeypatch.setattr(tool_context, 'MAX_TOOL_CALLS', 2)
    calls = []

    class Tool:
        name, private, timeout, repeatable = 'x', False, 5, True

        def is_enabled(self, *args):
            return True

        async def execute(self, conversation, params, context):
            calls.append(params)
            return 'ok'
    conversation = SimpleNamespace(get_tool=lambda name: Tool())
    context = ToolContext(user_id=1)

    async def use(context, number):
        # Subagents have their own guards
        return await agent_loop.ToolGuard().run(conversation, agent_loop.ToolCall('1', 'x', {'n': number}), context)
    assert not asyncio.run(use(context, 1)).is_error and not asyncio.run(use(context.for_subagent(), 2)).is_error
    assert 'Too many calls' in asyncio.run(use(context, 3)).content and len(calls) == 2
    assert not asyncio.run(use(context.for_answer(), 4)).is_error

    for _ in range(tool_context.MAX_MEDIA_RUNS['video']):
        context.for_subagent().budget.take_media('video')
    with pytest.raises(ToolError, match='limit of one answer'):
        context.budget.take_media('video')


@pytest.mark.parametrize('params,question', [
    ({'method': 'DELETE', 'path': '/api/links/3'}, 'Delete'),
    ({'method': 'POST', 'path': '/api/notes/3/publish'}, 'available to others'),
    ({'method': 'PUT', 'path': '/api/notes/3', 'body': {'is_public': True}}, 'available to others'),
    ({'method': 'PUT', 'path': '/api/notes/3', 'body': {'items': [{'visibility': 'public'}]}}, 'available to others'),
    ({'method': 'PUT', 'path': '/api/notes/3', 'body': {'private': False}}, 'available to others'),
    ({'method': 'PUT', 'path': '/api/notes/3', 'body': {'is_public': False, 'private': True}}, None),
    ({'method': 'POST', 'path': '/api/notes', 'body': {'text': 'a public place'}}, None),
    ({'method': 'POST', 'path': '/api/books', 'body': {
        'publisher': 'Penguin', 'published_at': '2020-01-01', 'publishDate': '2020', 'first_publish_year': 2020
    }}, None),
    ({'method': 'POST', 'path': '/api/notes', 'body': {'shareLink': True}}, 'available to others'),
    ({'method': 'PUT', 'path': '/api/notes/4', 'body': {'text': 'new', 'is_public': True}}, None),  # it is public already
    ({'method': 'PUT', 'path': '/api/notes/4', 'body': {'is_public': True, 'shared_with': [5]}}, 'available to others'),
    ({'method': 'PUT', 'path': '/api/notes/5', 'body': {'is_public': True}}, 'available to others'),  # it can't be read
])
def test_interests_are_confirmed(monkeypatch, nav, params, question):
    requests = []

    async def request(token, method, path, query=None, body=None):
        if method == 'GET':
            if path.endswith('/5'):
                raise interests.InterestsError('no such call', 405)
            return json.dumps({'text': 'old', 'is_public': path.endswith('/4')})
        requests.append((method, path))
        return 'done'
    monkeypatch.setattr(interests, 'request', request)
    monkeypatch.setattr(interests, 'get_token', lambda user_id: 'token')

    async def main():
        context = ToolContext(user_id=2, botnav=nav)
        task = asyncio.create_task(InterestsWriteTool().execute(None, {'about': 'My note', **params}, context))
        if question:
            await until(lambda: nav.bot.sent)
            text = nav.bot.sent[0][1][1]
            assert question in text and 'My note' in text and params['path'] in text and not requests
            await press(nav, 'Yes', 2)
        assert await task == 'done' and len(requests) == 1
    asyncio.run(main())
    assert question or not nav.bot.sent


def test_downloads(monkeypatch, nav, tmp_path):
    monkeypatch.setattr(youtube_dl_module, 'VIDEO_TMP_DIR', str(tmp_path))
    monkeypatch.setattr(youtube_dl_module, 'DOWNLOAD_TIMEOUT', .3)
    is_hanging, stopped = False, threading.Event()

    class YoutubeDL:
        def __init__(self, params):
            self.params = params

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def download(self, urls):
            with open(self.params['outtmpl']['default'].replace('%(ext)s', 'mp4'), 'wb') as fh:
                fh.write(b'video')
            try:
                while is_hanging:
                    time.sleep(.01)
                    self.params['progress_hooks'][0]({})
            except youtube_dl_module.yt_dlp.utils.DownloadCancelled:
                stopped.set()
                raise
    monkeypatch.setattr(youtube_dl_module.yt_dlp, 'YoutubeDL', YoutubeDL)

    def make():
        return youtube_dl_module.youtube_dl_message_handler(nav, SimpleNamespace(
            content_type='text', text='https://video.test', chat=SimpleNamespace(id=1), from_user=SimpleNamespace(id=1),
            state_data={'options': {'format': 'mp4'}}
        ))
    asyncio.run(make())
    assert nav.bot.names() == ['send_video'] and not os.listdir(tmp_path)

    is_hanging = True
    asyncio.run(make())
    assert 'too long' in nav.bot.sent[-1][1][1] and stopped.wait(2)
    deadline = time.monotonic() + 2
    while os.listdir(tmp_path) and time.monotonic() < deadline:
        time.sleep(.01)
    assert not os.listdir(tmp_path)

    async def many():
        monkeypatch.setattr(youtube_dl_module, '_slots', threads.UserSlots(1, 0))
        await asyncio.gather(make(), make())
    asyncio.run(many())
    assert sum('Too many links' in str(x[1]) for x in nav.bot.sent) == 1


def test_web_api(monkeypatch, replicate):
    monkeypatch.setattr(webapp_server, '_authenticate_request', lambda request: (2, '2_app', None))
    server = webapp_server.WebAppServer(None)

    async def main():
        async def ask(data):
            async def get():
                return data
            response = await server._handle_replicate(SimpleNamespace(json=get))
            return response.status, json.loads(response.body)
        video = {'model': 'veo-3.1-fast', 'input': {'prompt': 'x'}}
        assert (await ask({'model': 'veo-3.1-fast', 'input': 'x'}))[0] == 400
        assert (await ask({'model': 'veo-3.1-fast', 'input': {'prompt': 'x', 'duration': 555}}))[0] == 400
        assert (await ask({'model': 'absent', 'input': {}}))[0] == 403
        assert not replicate.calls
        assert [(await ask(video))[0] for _ in range(3)] == [200, 200, 429]
        monkeypatch.setattr(media_usage, 'get_limit', lambda user_id, kind: None)
        replicate.error = TimeoutError()
        assert (await ask(video))[0] == 504
    asyncio.run(main())
