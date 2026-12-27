"""Replicate models in the menu and as tools of LLM, only the network is replaced"""
import asyncio
from io import BytesIO
import json
import threading
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer
from replicate.helpers import FileOutput
from telebot.asyncio_helper import ApiTelegramException

import config
import llm_module
import replicate_module
import webapp_server
from lib import audio, public_files, speech, speech_models, user_settings
from lib.agents import CreateWebAppAgentTool, ImageGenerationAgentTool, ReplicateAgentTool, get_media_models
from lib.llm import ConversationManager
from lib.llm.anthropic_provider import AnthropicConverter
from lib.llm.openai_provider import OpenAIConverter
from lib.structs import ToolError
from llm_module import LLMRouter
from lib.speech_models import SPEECH_MODELS
from lib.media_models import REPLICATE_MODELS, build_full_params
from test_llm_router import router  # noqa: F401
from test_reply_context import make
from lib import conversation_store, media_models, media_runner, replicate_client
from lib.tool_context import ToolContext
from tool_helpers import split


URL = 'https://replicate.delivery/x/out.mp4?sig=1'


class Bot:
    def __init__(self, refuse=()):
        self.sent = []
        self.refuse = refuse

    def __getattr__(self, name):
        async def method(user_id, item, **kwargs):
            kind = 'link' if isinstance(item, str) else 'file'
            self.sent.append((name, kind))
            if (name, kind) in self.refuse:
                raise ApiTelegramException(name, None, {'error_code': 400, 'description': 'too big'})
        return method


class Nav:
    def __init__(self, bot):
        self.bot = bot

        self.questions = []

    async def await_coro_sending_action(self, chat_id, coro, action='typing'):
        return await coro

    async def print_buttons(self, chat_id, buttons, text='', **kwargs):
        self.questions.append(text)
        await buttons['✅ Yes'](SimpleNamespace(get_user=lambda message: SimpleNamespace(id=chat_id)), None)
        return SimpleNamespace(message_id=1)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(config, 'REPLICATE_API_KEY', 'dummy')
    monkeypatch.setattr(config, 'WEBAPP_BASE_URL', 'https://bot.example.com')
    monkeypatch.setattr(config, 'GREEK_LEARNING_WEBAPP_URL', 'https://bot.example.com/greek/', raising=False)
    monkeypatch.setattr(config, 'USER_PERMISSIONS', {
        '1': {'is_admin': True},
        '2': {'can_use_replicate_models': True, 'exclude_replicate_models': ['veo-3.1', 'flux-3.1-image']},
        'default': {},
    })
    monkeypatch.setattr(FileOutput, 'read', lambda self: b'data')
    calls = []

    def execute(replicate_id, input_data, stop=None):
        calls.append((replicate_id, input_data))
        return FileOutput(URL, None)

    async def download_file(url):
        return BytesIO(b'data')

    monkeypatch.setattr(replicate_client, 'replicate_execute', execute)
    monkeypatch.setattr(media_runner, 'download_file', download_file)

    def start(model, data, user_id=1, bot=None, conversation=None, tool=None):
        bot = bot or Bot()
        params = {'model': model, 'input': data, 'botnav': Nav(bot), 'user_id': user_id}
        answer = asyncio.run((tool or ReplicateAgentTool()).execute(conversation or ConversationManager(), *split(params)))
        return json.loads(answer), calls[-1], bot.sent
    start.calls = calls
    return start


def test_defaults_fit_their_own_limits():
    for name, model in REPLICATE_MODELS.items():
        for param_name, param in model.get('available_params', {}).items():
            if 'default' in param:
                ReplicateAgentTool().prepare_param(None, f'{name}.{param_name}', param, param['default'])


def test_tool_lists_only_allowed_models(run, monkeypatch):
    tool = ReplicateAgentTool()
    for user_id, hidden in ((1, set()), (2, {'veo-3.1', 'flux-3.1-image'})):
        params = ToolContext(user_id=user_id)
        assert tool.is_enabled(None, params)
        schema = AnthropicConverter(None).format_tool(tool.for_request(ConversationManager(), params))
        names = schema['input_schema']['properties']['model']['enum']
        assert set(names) == (set(REPLICATE_MODELS) | set(SPEECH_MODELS)) - hidden
        assert all(f'- {x} -> ' in schema['description'] for x in names)
        assert not any(f'- {x} -> ' in schema['description'] for x in hidden)
        assert '- veo-3.1-fast -> ' in CreateWebAppAgentTool().for_request(None, params).description
    assert set(get_media_models(3)) == set(speech_models.OPENROUTER_MODELS)
    monkeypatch.setattr(speech_models.config, 'OPENROUTER_API_KEY', None)
    assert not tool.is_enabled(None, ToolContext(user_id=3))
    assert tool.schema is None  # shared by requests of different users
    assert OpenAIConverter(None).format_tool(tool.for_request(ConversationManager(), ToolContext(user_id=1)))['strict'] is False

    with pytest.raises(ToolError, match='not available'):
        run('veo-3.1', {'prompt': 'x'}, user_id=2)
    with pytest.raises(ToolError, match='not available'):
        run('lyria-4', {'prompt': 'x'}, user_id=3)
    assert not run.calls


def test_video_from_image(run):
    conversation = ConversationManager()
    image_id = conversation.cache_data(b'jpeg')
    answer, (replicate_id, data), sent = run(
        'veo-3.1', {'prompt': 'cat', 'image': image_id, 'duration': '6'}, conversation=conversation
    )
    assert replicate_id == 'google/veo-3.1'
    assert data['duration'] == 6 and data['image'].read() == b'jpeg'
    assert sent == [('send_video', 'link')] and 'image_ids' not in answer


@pytest.mark.parametrize('model,data,error', [
    ('veo-3.1', {'prompt': 'x', 'duration': 5}, '4, 6, 8'),
    ('gemini-omni-1.2-flash', {'prompt': 'x', 'duration': 60}, 'from 3 to 15'),
    ('lyria-4', {'prompt': 'x', 'length': 5}, 'no input length'),
    ('lyria-4', {}, 'prompt is required'),
    ('lyria-4', 'song', 'object'),
    ('image-upscale', {'image': 'lost'}, 'not available anymore'),
])
def test_wrong_input_is_explained_and_not_paid(run, model, data, error):
    with pytest.raises(ToolError, match=error):
        run(model, data)
    assert not run.calls


def test_upscaled_image_is_sent_once_as_a_file(run):
    conversation = ConversationManager()
    image_id = conversation.cache_data(b'jpeg')
    answer, (_, data), sent = run('image-upscale', {'image': image_id}, conversation=conversation)
    assert data['factor'] == 4 and data['upscale_mode'] == 'factor'
    assert sent == [('send_document', 'file')]
    assert conversation.get_cached_data(answer['image_ids'][0]) == b'data'


def test_delivery(run):
    assert run('lyria-4', {'prompt': 'x'})[2] == [('send_audio', 'file')]
    assert run('nano-banana-3', {'prompt': 'x'})[2] == [('send_photo', 'link')]
    # Photos in Telegram have no transparency
    assert run('nano-banana-3', {'prompt': 'x', 'transparent_background': True})[2] == [('send_document', 'file')]

    # The video is too big for a link, then even for a file
    bot = Bot(refuse=[('send_video', 'link')])
    assert run('veo-3.1', {'prompt': 'x'}, bot=bot)[2] == [('send_video', 'link'), ('send_video', 'file')]
    bot = Bot(refuse=[('send_video', 'link'), ('send_video', 'file')])
    assert run('veo-3.1', {'prompt': 'x'}, bot=bot)[2][-1] == ('send_message', 'link')


def test_drawing_model_is_replaced_when_not_allowed(run):
    conversation = ConversationManager()
    image_id = conversation.cache_data(b'jpeg')
    conversation.set_config_param('drawing_model', 'flux-3.1-image')
    for user_id, replicate_id, field in (
        (1, 'black-forest-labs/flux-3.1-image', 'images'), (2, 'google/nano-banana-3', 'image_input')
    ):
        params = {'prompt': 'x', 'images': [image_id], 'botnav': Nav(Bot()), 'user_id': user_id}
        asyncio.run(ImageGenerationAgentTool().execute(conversation, *split(params)))
        assert run.calls[-1][0] == replicate_id and len(run.calls[-1][1][field]) == 1


def test_drawing_for_the_text_is_not_sent_at_once(run, monkeypatch):
    conversation, bot, sent, images = ConversationManager(), Bot(), [], {}

    async def send_result(*args):
        sent.append(args)

    async def cache_files(conversation, result):
        return [conversation.cache_data(b'jpeg')] if is_downloaded else []

    monkeypatch.setattr('lib.media_runner.send_result', send_result)
    monkeypatch.setattr('lib.agents.cache_files', cache_files)
    params = {'prompt': 'x', 'botnav': Nav(bot), 'user_id': 1, 'in_text': True}
    is_downloaded = True
    result = asyncio.run(ImageGenerationAgentTool().execute(conversation, *split({**params, 'inline_images': images})))
    assert not sent and list(images.values()) == [b'jpeg'] and list(images)[0] in result
    asyncio.run(ImageGenerationAgentTool().execute(conversation, *split({**params, 'inline_images': None})))
    assert len(sent) == 1
    # It is paid for, so it is not lost
    is_downloaded = False
    asyncio.run(ImageGenerationAgentTool().execute(conversation, *split({**params, 'inline_images': images})))
    assert len(sent) == 2 and len(images) == 1


def test_menu_sends_a_number_for_veo(run):
    message = SimpleNamespace(
        chat=SimpleNamespace(id=1), message_id=1, from_user=SimpleNamespace(id=1),
        state_data={'replicate_model': 'veo-3.1', 'replicate_params': {}}
    )
    shown = []

    class MenuNav(Nav):
        def get_user(self, message):
            return message.from_user

        async def print_buttons(self, chat_id, buttons, **kwargs):
            shown.append(buttons)

    nav = MenuNav(Bot())
    asyncio.run(replicate_module.replicate_choose_param('veo-3.1:duration', nav, message))
    assert list(shown[0]) == ['4', '6', '8']
    asyncio.run(shown[0]['6'](nav, message))
    assert build_full_params(REPLICATE_MODELS['veo-3.1'], message.state_data['replicate_params'])['duration'] == 6


MP3 = b'ID3' + b'x' * 50


@pytest.mark.parametrize('model,data,error', [
    ('veo-3.1', {'last_frame': 1}, 'first frame'),
    ('veo-3.1', {'image': 1, 'last_frame': 1, 'reference_images': 1}, 'combined'),
    ('veo-3.1', {'reference_images': 1, 'duration': 4}, 'duration 8'),
    ('veo-3.1-fast', {'last_frame': 1}, 'first frame'),
    ('seedance-2.6-flash', {'last_frame_image': 1}, 'first frame'),
    ('seedance-2.6-flash', {'image': 1, 'reference_images': 1}, 'combined'),
    ('seedance-2.6-flash', {'image': 1, 'aspect_ratio': '16:9'}, 'adaptive'),
    ('gemini-omni-1.2-flash', {'image': 1, 'last_frame': 1, 'duration': 12}, 'up to 10'),
    ('gemini-omni-1.2-flash', {'image': 1, 'reference_images': 1}, 'combined'),
    ('qwen-image-edit', {}, 'image is required'),
    ('music-cover', {}, 'audio_url is required'),
])
def test_incompatible_params_are_not_paid(run, model, data, error):
    conversation = ConversationManager()
    image_id = conversation.cache_data(b'jpeg')
    data = {
        key: value if value != 1 else [image_id] if key == 'reference_images' else image_id for key, value in data.items()
    }
    with pytest.raises(ToolError, match=error):
        run(model, {'prompt': 'x', **data}, conversation=conversation)
    assert not run.calls


def test_last_frame(run):
    conversation = ConversationManager()
    ids = [conversation.cache_data(x) for x in (b'first', b'last')]
    for model, name in (
        ('veo-3.1', 'last_frame'), ('veo-3.1-fast', 'last_frame'),
        ('seedance-2.6-flash', 'last_frame_image'), ('gemini-omni-1.2-flash', 'last_frame')
    ):
        _, (_, data), _ = run(model, {'prompt': 'x', 'image': ids[0], name: ids[1]}, conversation=conversation)
        assert data['image'].read() == b'first' and data[name].read() == b'last'


def test_lyrics_are_written_only_when_needed():
    model = REPLICATE_MODELS['music-2.6']
    for data, expected in (({}, True), ({'lyrics': 'la'}, False), ({'is_instrumental': True}, False)):
        assert build_full_params(model, data)['lyrics_optimizer'] is expected


def test_cover_gets_a_temporary_public_link(run, monkeypatch):
    seen = {}

    async def scenario():
        async with TestClient(TestServer(webapp_server.WebAppServer(None).app)) as client:
            loop = asyncio.get_running_loop()

            async def get(path):
                response = await client.get(path)
                return response.status, response.content_type, await response.read()

            def execute(replicate_id, data, stop=None):
                assert data['audio_url'].startswith('https://bot.example.com/api/media/')
                seen['path'] = data['audio_url'].removeprefix('https://bot.example.com')
                seen['answer'] = asyncio.run_coroutine_threadsafe(get(seen['path']), loop).result(5)
                return FileOutput(URL, None)

            monkeypatch.setattr(replicate_client, 'replicate_execute', execute)
            monkeypatch.setattr(FileOutput, 'read', lambda self: MP3)
            conversation = ConversationManager()
            params = {'model': 'music-cover', 'botnav': Nav(Bot()), 'user_id': 1, 'input': {
                'prompt': 'jazz', 'audio_url': conversation.cache_data(MP3)
            }}
            answer = json.loads(await ReplicateAgentTool().execute(conversation, *split(params)))
            assert (await get(seen['path']))[0] == 404  # nobody needs it after the run
            # The result can be used for the next song
            assert conversation.get_cached_data(answer['audio_ids'][0]) == MP3

    asyncio.run(scenario())
    assert seen['answer'] == (200, 'audio/mpeg', MP3)


def test_cover_without_public_address_takes_only_links(run, monkeypatch):
    monkeypatch.setattr(config, 'WEBAPP_BASE_URL', 'http://localhost:8180')
    conversation = ConversationManager()
    with pytest.raises(ToolError, match='direct link'):
        run('music-cover', {'prompt': 'x', 'audio_url': conversation.cache_data(MP3)}, conversation=conversation)
    assert not run.calls
    url = 'https://example.com/song.mp3?a=1'
    assert run('music-cover', {'prompt': 'x', 'audio_url': url})[1][1]['audio_url'] == url
    assert run('lyria-4', {'prompt': 'x', 'audio': url})[1][1]['audio'] == url


@pytest.mark.parametrize('url', ['file:///etc/passwd', 'ftp://a/b.mp3', 'https://', 'song.mp3', 'http://[', 'https://a b', 5])
def test_wrong_audio_links(run, url):
    with pytest.raises(ToolError, match='direct link'):
        run('music-cover', {'prompt': 'x', 'audio_url': url})
    assert not run.calls


def test_preferred_video_model(run, monkeypatch):
    conversation = ConversationManager()
    tool = ReplicateAgentTool()

    def get_hint(user_id=1):
        return tool.get_summary(conversation, ToolContext(user_id=user_id)).split('video - ')[1].split(',')[0]

    conversation.set_config_param('video_model', 'seedance-2.6-flash')
    assert get_hint() == 'seedance-2.6-flash'
    conversation.set_config_param('video_model', 'veo-3.1')
    assert get_hint(user_id=2) == 'veo-3.1-fast'  # not allowed to this user
    conversation.set_config_param('video_model', None)
    assert get_hint() != 'veo-3.1'  # the expensive one is never chosen by itself

    videos = media_models.get_video_models(1)
    config.USER_PERMISSIONS['2']['exclude_replicate_models'] = videos
    assert 'video - ' not in tool.get_summary(conversation, ToolContext(user_id=2))
    # The model named by the user is run in spite of the settings
    assert run('veo-3.1', {'prompt': 'x'}, conversation=conversation)[1][0] == 'google/veo-3.1'


def test_named_drawing_model(run):
    conversation = ConversationManager()
    conversation.set_config_param('drawing_model', 'flux-3.1-image')
    tool = ImageGenerationAgentTool()
    names = AnthropicConverter(None).format_tool(tool.for_request(conversation, ToolContext(user_id=2)))
    model = names['input_schema']['properties']['model']
    assert 'nano-banana-3' in model['enum'] and 'flux-3.1-image' not in model['enum']
    assert names['input_schema']['required'] == ['prompt'] and 'model' not in tool.schema

    def draw(user_id=1, **kwargs):
        params = {'prompt': 'x', 'botnav': Nav(Bot()), 'user_id': user_id, **kwargs}
        asyncio.run(tool.execute(conversation, *split(params)))
        return run.calls[-1][0]

    assert draw() == 'black-forest-labs/flux-3.1-image'
    assert draw(model='nano-banana-3') == 'google/nano-banana-3'
    assert draw() == 'black-forest-labs/flux-3.1-image'  # only for one image
    with pytest.raises(ToolError, match='not available'):
        draw(user_id=2, model='flux-3.1-image')


def test_preferences_survive_a_new_conversation(run, router):  # noqa: F811
    conversation, _ = router.prepare([['ok']])
    assert conversation.config.music_model == 'lyria-4'
    chosen = {
        '🎨 Images': 'gpt-image-1.5', '🎬 Video': 'veo-3.1', '🎵 Music': 'music-2.6',
        '🔊 Text to speech': 'gemini-3.8-flash-tts', '🎙 Speech to text': 'scribe-v2'
    }

    async def scenario():
        await LLMRouter.show_chat_options(router.nav, make())
        await router.nav.buttons[-1][1]['🛠 Capabilities'](router.nav, make())
        for title, name in chosen.items():
            menu = router.nav.buttons[-1][1]
            await next(y for x, y in menu.items() if x.startswith(title))(router.nav, make())
            models = router.nav.buttons[-1][1]
            assert any('speech-2.8-turbo' in x for x in models) == (title == '🔊 Text to speech') and 'music-cover' not in models
            await models[name](router.nav, make())
            assert f'☑️ {name}' in router.nav.buttons[-1][1]
            await router.nav.buttons[-1][1]['⬅️ Back'](router.nav, make())

    asyncio.run(scenario())
    assert all(any(b.startswith(f'{x}({y})') for b in router.nav.buttons[-1][1]) for x, y in chosen.items())

    conversation_store.conversations.clear()
    user_settings._cache.clear()  # restart
    settings = llm_module.get_or_create_conversation(router.nav, make()).config
    assert [
        settings.drawing_model, settings.video_model, settings.music_model, settings.tts_model, settings.stt_model
    ] == list(chosen.values())


def test_music_hint(run):
    conversation = ConversationManager()
    conversation.set_config_param('music_model', 'music-2.6')
    assert 'music - music-2.6,' in ReplicateAgentTool().get_summary(conversation, ToolContext(user_id=1))


def test_speech_hints(run):
    conversation = ConversationManager()
    conversation.set_config_param('tts_model', 'elevenlabs-v3')
    conversation.set_config_param('stt_model', 'whisper-1')  # not a tool of LLM
    summary = ReplicateAgentTool().get_summary(conversation, ToolContext(user_id=1))
    assert 'speech - elevenlabs-v3, transcription - scribe-v2.' in summary
    # Only the chosen models are described completely
    description = ReplicateAgentTool().for_request(conversation, ToolContext(user_id=1)).description
    lines = {x.split(' ')[1]: x for x in description.split('\n') if x.startswith('- ')}
    assert 'Input: ' in lines['elevenlabs-v3'] and 'Input: ' not in lines['speech-2.8-turbo']
    assert 'Input: ' in ReplicateAgentTool().describe_part('speech-2.8-turbo', ToolContext(user_id=1))
    assert ReplicateAgentTool().describe_part('veo-3.1', ToolContext(user_id=2)) is None
    assert 'audio (audio_id' in description


@pytest.mark.parametrize('name', [x for x, y in SPEECH_MODELS.items() if y.get('is_speech')])
def test_study_speech(name):
    model = SPEECH_MODELS[name]
    data, hint = speech_models.make_study_speech_input(name, 'σπίτι', 'Greek', 'el')
    assert data[media_models.get_input_field(model)] == 'σπίτι'
    assert data.get('speed') == 0.8 or 'slowly' in data.get('style', data.get('instructions', '')) or name == 'or/eleven-v4-turbo'
    assert hint == {'minimax': {'language_boost': 'Greek'}, 'elevenlabs': {'language_code': 'el'}}.get(
        model['provider'] == 'replicate' and model['model_id'].split('/')[0], {}
    )


@pytest.mark.parametrize('output,sent,answer', [
    (['Hello', ' world'], ['Hello world'], 'Hello world'),
    ([], ['The model returned no text'], ''),
    (['word ' * 1500], 2, ('word ' * 1500).strip()),
])
def test_transcription(run, monkeypatch, output, sent, answer):
    texts, calls = [], []

    class TextBot(FileBot):
        async def send_message(self, user_id, text, **kwargs):
            texts.append(text)

    class TextNav(Nav):
        def get_user(self, message):
            return message.from_user

    def execute(replicate_id, data, stop=None):
        calls.append((replicate_id, data['audio'].getvalue()))
        return output

    monkeypatch.setattr(replicate_client, 'replicate_execute', execute)
    nav = TextNav(TextBot())
    conversation = ConversationManager()
    params = {'botnav': nav, 'user_id': 1, 'model': 'scribe-v2'}
    tool = ReplicateAgentTool()
    result = asyncio.run(tool.execute(conversation, *split(
        {**params, 'input': {'audio': conversation.cache_data(MP3), 'language_code': 'el'}}
    )))
    assert json.loads(result)['text'] == answer and calls == [('elevenlabs/scribe-v2', MP3)]
    assert (len(texts) if isinstance(sent, int) else texts) == sent
    with pytest.raises(ToolError, match='audio is required'):
        asyncio.run(tool.execute(conversation, *split({**params, 'input': {'language_code': 'el'}})))

    # The menu
    texts.clear()
    state = {'replicate_model': 'scribe-v2', 'replicate_params': {}}
    asyncio.run(replicate_module.replicate_message_handler(nav, with_state(make('text instead of audio'), state)))
    assert len(calls) == 1
    asyncio.run(replicate_module.replicate_message_handler(nav, with_state(make(voice=VOICE, text=None), state)))
    assert calls[1:] == [('elevenlabs/scribe-v2', MP3)] and len(texts) == (sent if isinstance(sent, int) else 1)


@pytest.mark.parametrize('user_id,model,expected', [
    (1, 'scribe-v2', 'replicate'),
    (1, 'whisper-1', 'whisper'),
    (3, 'scribe-v2', 'whisper'),  # Replicate is not allowed
])
def test_voice_message(run, monkeypatch, tmp_path, user_id, model, expected):
    monkeypatch.setattr(user_settings, 'SETTINGS_PATH', str(tmp_path))
    monkeypatch.setattr(user_settings, '_cache', {})
    user_settings.set_setting(user_id, 'stt_model', model)

    async def whisper(file, language=None):
        return 'whisper'

    class VoiceNav(Nav):
        def get_user(self, message):
            return SimpleNamespace(id=user_id)

    class VoiceBot(FileBot):
        async def get_file(self, file_id):
            return SimpleNamespace(file_path='voice.mp3')

    monkeypatch.setattr(speech, 'openai_instance', SimpleNamespace(whisper_transcribe=whisper))
    monkeypatch.setattr(replicate_client, 'replicate_execute', lambda name, data, stop=None: iter(['repl', 'icate ']))
    message = make(voice=VOICE, text=None)
    assert asyncio.run(llm_module.SpeechHelper.extract_text_from_voice(VoiceNav(VoiceBot()), message)) == expected


def test_openrouter_speech(run, monkeypatch):
    requests, texts, sounds = [], [], []

    def post(url, json, **kwargs):
        requests.append((url.rsplit('/', 1)[-1], json))
        return SimpleNamespace(status_code=status, content=b'sound', text='error', json=lambda: {'text': 'hello'})
    monkeypatch.setattr(speech_models.httpx, 'post', post)
    monkeypatch.setattr(speech_models, 'convert_to_mp3', lambda data: b'ID3' + data)
    status = 200

    class SpeechBot(Bot):
        async def send_audio(self, user_id, file, **kwargs):
            sounds.append((file.name, file.getvalue()))

        async def send_message(self, user_id, text, **kwargs):
            texts.append(text)

    conversation = ConversationManager()

    def use(model, user_id=3, **data):  # this user has no Replicate
        params = {'botnav': Nav(SpeechBot()), 'user_id': user_id, 'model': model, 'input': data}
        return json.loads(asyncio.run(ReplicateAgentTool().execute(conversation, *split(params))))

    [audio_id] = use('or/grok-voice-tts', text='hi')['audio_ids']
    assert requests.pop() == ('speech', {
        'model': 'x-ai/grok-voice-tts-1.0', 'input': 'hi', 'response_format': 'mp3', 'voice': 'eve'
    })
    assert conversation.get_cached_data(audio_id) == b'sound'
    [audio_id] = use('or/gemini-3.8-flash-tts', text='hi', instructions='sadly')['audio_ids']
    assert requests.pop()[1]['response_format'] == 'wav'
    assert sounds == [('speech.mp3', b'sound'), ('speech.mp3', b'ID3sound')] and not run.calls

    assert use('or/scribe-v3', audio_file=audio_id, language='el')['text'] == 'hello' and texts == ['hello']
    kind, data = requests.pop()
    assert kind == 'transcriptions' and data['input_audio']['format'] == 'mp3' and data['language'] == 'el'
    with pytest.raises(ToolError, match='links'):
        use('or/scribe-v3', audio_file='https://site.test/a.mp3')
    with pytest.raises(ToolError, match='not available'):
        use('scribe-v2', audio=audio_id)
    status = 500
    with pytest.raises(ToolError, match='500'):
        use('or/eleven-v4-turbo', text='hi')

    file = BytesIO(b'sound')
    file.name = 'voice.mp4'
    status = 200
    assert asyncio.run(speech_models.transcribe('or/scribe-v3', file)) == 'hello'
    assert requests[-1][1]['input_audio'] == {'data': 'c291bmQ=', 'format': 'm4a'}


def test_providers_of_speech(run, monkeypatch):
    """Models of OpenRouter are not in the list of Replicate, and every provider has its own access"""
    assert not any(x.startswith('or/') for x in REPLICATE_MODELS)
    assert all(x.startswith('or/') == (y['provider'] == 'openrouter') for x, y in SPEECH_MODELS.items())
    everything = speech_models.get_transcription_models(1)
    assert {'scribe-v2', 'or/scribe-v3'} < set(everything)
    only_openrouter = [x for x in everything if x.startswith('or/')]
    assert speech_models.get_transcription_models(3) == only_openrouter
    monkeypatch.setattr(speech_models.config, 'OPENROUTER_API_KEY', None)
    assert speech_models.get_transcription_models(1) == ['scribe-v2']
    assert not speech_models.get_speech_models(3)


def test_link_expires(monkeypatch):
    now = public_files.time.monotonic()
    name = public_files.publish(MP3, 'mp3').rsplit('/', 1)[-1]
    assert public_files.get_file(name) == MP3
    monkeypatch.setattr(public_files.time, 'monotonic', lambda: now + public_files.LINK_LIFETIME + 5)
    assert public_files.get_file(name) is None


def test_audio_formats(monkeypatch):
    assert audio.get_audio_format(MP3) == 'mp3' and audio.get_audio_format(b'\xff\xfb\x90\x00') == 'mp3'
    assert audio.get_audio_format(b'RIFF\x00\x00\x00\x00WAVEfmt ') == 'wav'
    for data in (b'\xff\xf1\x50\x80', b'OggS', b'\xff\xd8\xff\xe0', b''):  # aac, ogg, jpeg
        assert audio.get_audio_format(data) is None

    monkeypatch.setattr(audio, 'convert_to_mp3', lambda data: MP3)
    assert asyncio.run(audio.load_audio(FileBot(b'OggS'), SimpleNamespace(file_id='1', file_size=5))) == MP3
    with pytest.raises(audio.AudioError, match='too big'):
        asyncio.run(audio.load_audio(FileBot(b''), SimpleNamespace(file_id='1', file_size=30 * 1024 ** 2)))


class FileBot(Bot):
    def __init__(self, data=MP3):
        super().__init__()
        self.data = data

    async def get_file(self, file_id):
        return SimpleNamespace(file_path='p')

    async def download_file(self, path):
        return self.data


AUDIO = {'file_id': 'a', 'file_unique_id': 'a', 'duration': 10, 'file_size': 100, 'performer': 'P', 'title': 'Song'}
VOICE = {'file_id': 'v', 'file_unique_id': 'v', 'duration': 10, 'file_size': 100}


@pytest.mark.parametrize('kwargs,question,title', [
    ({'text': None, 'audio': AUDIO, 'caption': 'jazz cover'}, 'jazz cover', 'P - Song'),
    ({'text': None, 'audio': AUDIO}, '', 'P - Song'),
    ({'text': None, 'document': {**VOICE, 'mime_type': 'audio/flac', 'file_name': 'a.flac'}}, '', 'a.flac'),
    ({'text': 'jazz cover', 'reply': {'audio': AUDIO}}, 'jazz cover', 'P - Song'),
    ({'text': 'a song from it', 'reply': {'voice': VOICE}}, 'a song from it', 'voice message'),
])
def test_llm_gets_id_of_audio(run, router, kwargs, question, title):  # noqa: F811
    kwargs = {key: value for key, value in kwargs.items() if value is not None}
    conversation, _ = router.prepare([['ok']])
    bot = router.nav.bot
    bot.get_file, bot.download_file = FileBot().get_file, FileBot().download_file
    router.nav.await_coro_sending_action = Nav(None).await_coro_sending_action
    message = make(**kwargs)
    if 'text' not in kwargs:
        message.text = None
    asyncio.run(LLMRouter.chat_message_handler(router.nav, message))

    text = conversation.messages[0].content
    assert title in text and text.endswith(question)
    audio_id = text.split('audio_id: ')[1].split(']')[0]
    assert conversation.get_cached_data(audio_id) == MP3
    with pytest.raises(ToolError, match='is audio'):
        run('veo-3.1', {'prompt': 'x', 'image': audio_id}, conversation=conversation)


def test_audio_is_refused_without_music_models(run, router, monkeypatch):  # noqa: F811
    monkeypatch.setattr(llm_module, 'accepts_audio', lambda user_id: False)
    conversation, requests = router.prepare([['ok']])
    message = make(audio=AUDIO)
    asyncio.run(LLMRouter.chat_message_handler(router.nav, message))
    assert not requests and not conversation.messages
    assert 'can not listen' in router.nav.bot.sent[0][1][1]


def test_menu_cover(run):
    state = {'replicate_model': 'music-cover', 'replicate_params': {}}
    texts = []

    class MenuBot(FileBot):
        async def send_message(self, user_id, text, **kwargs):
            texts.append(text)

    class MenuNav(Nav):
        def get_user(self, message):
            return message.from_user

    nav = MenuNav(MenuBot())

    def send(message):
        message.state_data = state
        asyncio.run(replicate_module.replicate_message_handler(nav, message))

    send(make('jazz'))
    assert 'audio_url is required' in texts[-1] and not run.calls
    sticker = make()
    sticker.content_type = 'sticker'
    send(sticker)  # must not repeat the previous prompt
    assert not run.calls
    song = make(audio=AUDIO)
    send(song)
    assert 'was set' in texts[-1]
    send(make('jazz'))
    assert run.calls[-1][0] == 'minimax/music-cover' and nav.bot.sent == [('send_audio', 'file')]
    asyncio.run(replicate_module.replicate_set_input_param('audio_url', nav, with_state(make('not a link'), state)))
    assert 'not an audio file' in texts[-1]
    send(make('rock'))  # the same song once more
    assert run.calls[-1][1]['prompt'] == 'rock' and 'audio_url' in run.calls[-1][1]
    link = 'https://example.com/a.mp3'
    asyncio.run(replicate_module.replicate_set_input_param('audio_url', nav, with_state(make(link), state)))
    send(make('rock'))
    assert run.calls[-1][1]['audio_url'] == link


@pytest.mark.parametrize('kind', ['str', 'int', 'bool'])
def test_param_needs_a_text(monkeypatch, kind):
    monkeypatch.setitem(REPLICATE_MODELS, 'test', {'available_params': {'lyrics': {'type': kind}}})
    texts = []

    class MenuBot(Bot):
        async def send_message(self, user_id, text, **kwargs):
            texts.append(text)
    state = {'replicate_model': 'test', 'replicate_params': {}}
    message = with_state(make(audio=AUDIO), state)
    message.text = None
    asyncio.run(replicate_module.replicate_set_input_param('lyrics', Nav(MenuBot()), message))
    assert 'has to be a text message' in texts[-1] and not state['replicate_params']


def with_state(message, state):
    message.state_data = state
    return message


def test_output_of_a_working_model(monkeypatch):
    """The first answer comes before the text is ready"""
    import httpx
    import replicate

    answers = [('processing', None), ('processing', ['Hel']), ('succeeded', {'text': 'Hello', 'words': []})]

    paths = []

    def handle(request):
        paths.append(request.url.path)
        status, output = answers.pop(0) if len(answers) > 1 else answers[0]
        return httpx.Response(200, json={
            'id': 'x', 'model': 'elevenlabs/scribe-v2', 'version': 'hidden', 'status': status, 'input': {}, 'output': output,
            'logs': '', 'error': 'bad sound' if status == 'failed' else None, 'metrics': None, 'created_at': None,
            'started_at': None, 'completed_at': None, 'urls': {}
        })
    client = replicate.Client(api_token='x', transport=httpx.MockTransport(handle))
    client.poll_interval = 0
    monkeypatch.setattr(replicate_client, 'replicate_client', client)
    assert client.run('elevenlabs/scribe-v2', input={}) is None  # the reason not to use it
    answers.insert(0, ('processing', None))
    assert replicate_client.replicate_execute('elevenlabs/scribe-v2', {}) == 'Hello'
    answers[:] = [('failed', None)]
    with pytest.raises(replicate.exceptions.ModelError):
        replicate_client.replicate_execute('elevenlabs/scribe-v2', {})

    # Nobody waits for it anymore
    monkeypatch.setattr(replicate_client, 'STOPPABLE_POLL_INTERVAL', .01)
    stop = threading.Event()
    answers[:] = [('processing', None), ('processing', None), ('succeeded', 'Hello')]
    assert replicate_client.replicate_execute('elevenlabs/scribe-v2', {}, stop) == 'Hello'
    assert not any(x.endswith('/cancel') for x in paths)
    answers[:] = [('processing', None)]
    threading.Timer(.05, stop.set).start()
    with pytest.raises(TimeoutError):
        replicate_client.replicate_execute('elevenlabs/scribe-v2', {}, stop)
    assert paths[-1].endswith('/predictions/x/cancel')


def test_requests_to_replicate_have_timeouts(monkeypatch):
    import httpx

    timeouts = []

    def handle(request):
        timeouts.append(request.extensions['timeout'])
        return httpx.Response(200, json={
            'id': 'x', 'model': 'a/b', 'version': 'hidden', 'status': 'succeeded', 'input': {}, 'output': 'Hello', 'logs': '',
            'error': None, 'metrics': None, 'created_at': None, 'started_at': None, 'completed_at': None, 'urls': {}
        })
    client = replicate_client.replicate_client
    monkeypatch.setenv('REPLICATE_API_TOKEN', 'x')
    monkeypatch.setattr(replicate_client, 'replicate_client', type(client)(
        transport=httpx.MockTransport(handle), **client._client_kwargs
    ))
    assert replicate_client.replicate_execute('a/b', {}, threading.Event()) == 'Hello'
    assert replicate_client.replicate_execute('a/b', {}) == 'Hello'
    assert timeouts[0] == {'connect': 5, 'read': 30, 'write': 30, 'pool': 30}
    assert timeouts[1]['read'] == 60.5  # Replicate itself holds the answer for a minute


@pytest.mark.parametrize('failures,is_heard', [(2, True), (100, False)])
def test_connection_is_lost_while_waiting(monkeypatch, failures, is_heard):
    monkeypatch.setattr(replicate_client, 'STOPPABLE_POLL_INTERVAL', 0)
    calls = []

    class Prediction:
        status, output = 'processing', 'Hello'

        def reload(self):
            calls.append('reload')
            if len(calls) <= failures:
                raise ConnectionError('timeout')
            self.status = 'succeeded'

        def cancel(self):
            calls.append('cancel')

    prediction = Prediction()
    if is_heard:
        replicate_client._wait_or_cancel(prediction, threading.Event())
        assert prediction.status == 'succeeded' and 'cancel' not in calls
    else:
        with pytest.raises(replicate_client.PredictionLost):  # it may be paid
            replicate_client._wait_or_cancel(prediction, threading.Event())
        assert calls == ['reload'] * replicate_client.MAX_POLL_FAILURES + ['cancel']
