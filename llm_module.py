import asyncio
import base64
from typing import Callable, Coroutine
import functools
import re
from typing import Any
from contextlib import aclosing
from io import BytesIO

from telebot.types import Message, MessageGenerationStopped
from pydub import AudioSegment
from telebot.asyncio_helper import ApiTelegramException

import config
from lib import conversation_store, user_roles
from lib.llm import AIProvider, ConversationManager, MessageRole, MessageType, LLMModel
from lib.llm import openai_instance
from lib.llm import LLM_RESPONSE_TIMEOUT
from lib.llm.errors import describe_error, is_context_exceeded
from lib.llm_models import AVAILABLE_LLM_MODELS, get_model_title
from lib.agents import OPENAI_IMAGE_MODELS, load_known_images
from lib.audio import AudioError, get_audio, get_audio_title, load_audio, make_llm_audio
from lib.chat_call import MAX_PAUSE
from lib.conversation_store import CHAT_ROLES, DEFAULT_ROLE, apply_role, save_conversation
from lib.documents import Document, DocumentError, describe_text, get_document, load_document
from lib.incoming import ALBUM_PAUSE, MESSAGE_PAUSE, Arrival
from lib.interests import get_base_url as get_interests_url, is_connected as is_interests_connected
from lib.live_call import is_call_available
from lib.media_models import choose_model, get_drawing_models, get_music_models, get_video_models
from lib.permissions import is_llm_model_allowed, is_permitted, is_replicate_available
from lib.reply_context import get_replied_photo_id, get_replied_source, get_reply_context
from lib.speech import OPENAI_STT_MODEL, recognize_speech
from lib.speech_models import accepts_audio, get_call_models, get_speech_models, get_transcription_models
from lib.telegram_format import RICH_OUTPUT_HINT
from lib.telegram_reply import ReplySender, stop_generation
from lib.tool_context import ToolContext
from lib.user_roles import RoleError
from lib.user_settings import DRAFT_INTERVALS, get_enabled_features, get_settings, set_setting
from lib.widgets import are_widgets_blocked
from interests_module import show_interests
from live_call_module import get_call_page
from telebot_nav import TeleBotNav
from logger import logger
from help_content import HELP_CONTENT


SPEECH_MODELS = [
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "fable",
    "nova",
    "onyx",
    "sage",
    "shimmer"
]

# Setting -> title and models available to the user
MEDIA_PREFERENCES: dict[str, tuple[str, Callable[[int], list[str]]]] = {
    'drawing_model': ('🎨 Drawing', lambda user_id: [*get_drawing_models(user_id), *OPENAI_IMAGE_MODELS]),
    'video_model': ('🎬 Video', get_video_models),
    'music_model': ('🎵 Music', get_music_models),
    'tts_model': ('🔊 Text to speech', get_speech_models),
    'stt_model': ('🎙 Speech to text', lambda user_id: [OPENAI_STT_MODEL, *get_transcription_models(user_id)]),
    'call_tts_model': ('📞 Voice in calls', lambda user_id: get_call_models(user_id, 'is_speech') if is_call_available(user_id) else []),
    'call_stt_model': ('📞 Recognition in calls', lambda user_id: get_call_models(user_id, 'is_transcription') if is_call_available(user_id) else []),
}

MESSAGE_LIMIT = 4096
SPLIT_MESSAGE = 3900  # a longer message may be a part of a text split by Telegram
PROMPT_PREVIEW = 1000
CALL_PAUSES = (4, 6, 8, 10, 15, 20)  # seconds

OLD_CONVERSATION_TIMEOUT = 3600 # 1 hour

# Switch of a capability -> the setting with its model
CAPABILITY_MODELS = {'images': 'drawing_model', 'video': 'video_model', 'music': 'music_model'}


async def openai_send_speech(botnav: TeleBotNav, message: Message, text: str, speech_model: str) -> None:
    audio_file = await botnav.await_coro_sending_action(
        message.chat.id,
        SpeechHelper.tts_generate_audio(text, speech_model),
        'record_voice'
    )

    await botnav.bot.send_voice(message.chat.id, audio_file)


def can_connect_interests(message: Message, user_id: int) -> bool:
    # The token must not be sent to a group
    return bool(message.chat.type == 'private' and get_interests_url() and is_permitted(user_id, 'can_use_tools'))


def get_available_models(botnav: TeleBotNav, message: Message) -> dict[str, LLMModel]:
    available_models: dict[str, LLMModel] = {}
    user_id = botnav.get_user(message).id
    for name, model in AVAILABLE_LLM_MODELS.items():
        if model.provider == AIProvider.OPENAI and not config.OPENAI_API_KEY:
            continue
        if model.provider == AIProvider.ANTHROPIC and not config.ANTHROPIC_API_KEY:
            continue
        if model.provider == AIProvider.OLLAMA and not config.OLLAMA_HOST:
            continue
        if model.provider == AIProvider.OPENROUTER and not config.OPENROUTER_API_KEY:
            continue

        if not is_llm_model_allowed(user_id, model):
            continue

        available_models[name] = model
    return available_models


def get_or_create_conversation(botnav: TeleBotNav, message: Message) -> ConversationManager:
    user_id = botnav.get_user(message).id
    if not conversation_store.has_conversation(user_id, message.chat.id):
        return start_conversation(botnav, message)
    return conversation_store.get_conversation(user_id, message.chat.id)


def start_conversation(botnav: TeleBotNav, message: Message) -> ConversationManager:
    return conversation_store.start_conversation(botnav.get_user(message).id, message.chat.id)


def encode_jpg_image(image: bytes):
    return "data:image/jpeg;base64," + base64.b64encode(image).decode('utf-8')
 

class SpeechHelper:
    @classmethod
    def get_mp3_from_ogg(cls, file_content: bytes) -> BytesIO:
        file = BytesIO(file_content)
        file.seek(0)
        ogg: AudioSegment = AudioSegment.from_ogg(file)
        mp3 = BytesIO()
        ogg.export(mp3, format='mp3')
        mp3.seek(0)
        return mp3

    @classmethod
    async def extract_text_from_voice(cls, botnav: TeleBotNav, message: Message) -> str | None:
        if not message.voice:
            return

        file_info = await botnav.bot.get_file(message.voice.file_id)
        file_content = await botnav.bot.download_file(file_info.file_path)
        if file_info.file_path.endswith('.ogg') or file_info.file_path.endswith('.oga'):
            file = await asyncio.to_thread(cls.get_mp3_from_ogg, file_content)
            file.name = 'voice.mp3'
        elif file_info.file_path.endswith('.mp3'):
            file = BytesIO(file_content)
            file.name = 'voice.mp3'
        else:
            raise ValueError("Unsupported audio format")

        return await recognize_speech(botnav.get_user(message).id, file)

    @classmethod
    async def tts_generate_audio(cls, text: str, voice: str) -> BytesIO:
        response = await openai_instance.client.audio.speech.create(
            model='gpt-4o-mini-tts',
            input=text,
            voice=voice,
            response_format='mp3'
        )

        audio_file = BytesIO(response.read())
        audio_file.name = 'speech.mp3'
        audio_file.seek(0)
        return audio_file


class RoleEditor:
    """Roles of the user: name, prompt, model, one off and thinking"""
    @classmethod
    async def _show(cls, botnav: TeleBotNav, message: Message, text: str, buttons: dict[str, Any], row_width: int = 1) -> None:
        # An answer to a message of the user is a new message
        await botnav.print_buttons(
            message.chat.id, buttons, text=text, row_width=row_width,
            message_to_rewrite=message if message.from_user.is_bot else None
        )

    @classmethod
    async def show_roles(cls, botnav: TeleBotNav, message: Message) -> None:
        botnav.clean_next_handler(message)
        roles = user_roles.get_user_roles(botnav.get_user(message).id)
        buttons: dict[str, Any] = {f'⭐ {x}': functools.partial(cls.show_role, x) for x in roles}
        buttons['➕ New role'] = functools.partial(cls.request_name, None)
        buttons['📥 Import a role'] = cls.request_import
        buttons['⬅️ Back'] = LLMRouter.show_roles_list
        await cls._show(botnav, message, 'Your roles:' if roles else 'You have no roles yet', buttons, 2)

    @classmethod
    async def show_role(cls, name: str, botnav: TeleBotNav, message: Message, note: str = '') -> None:
        botnav.clean_next_handler(message)
        role = user_roles.get_user_roles(botnav.get_user(message).id).get(name)
        if not role:
            # A button of an old message
            await cls.show_roles(botnav, message)
            return

        model = AVAILABLE_LLM_MODELS.get(role['model'])
        prompt = role['system_prompt']
        if len(prompt) > PROMPT_PREVIEW:
            prompt = f'{prompt[:PROMPT_PREVIEW]}…'
        await cls._show(botnav, message, f'{note}\n\n👥 {name}\n\n{prompt}'.strip(), {
            '▶️ Use this role': functools.partial(LLMRouter.set_role, name),
            '🏷 Rename': functools.partial(cls.request_name, name),
            '📝 System prompt': functools.partial(cls.request_prompt, name),
            f'🤖 Model({get_model_title(model) if model else "default"})': functools.partial(cls.show_models, name),
            f'🎯 One Off {"✅" if role["one_off"] else "❌"}': functools.partial(cls.toggle, name, 'one_off'),
            f'🧠 Thinking {"✅" if role["thinking"] else "❌"}': functools.partial(cls.toggle, name, 'thinking'),
            f'📞 End of phrase in calls {"✅" if role["turn_prompt"] else "❌"}': functools.partial(cls.request_turn_prompt, name),
            f'⏳ Max pause in calls({role["max_pause"] or MAX_PAUSE}s)': functools.partial(cls.show_pauses, name),
            '📤 Export': functools.partial(cls.export, name),
            '🗑️ Delete': functools.partial(cls.request_delete, name),
            '⬅️ Back': cls.show_roles,
        })

    @classmethod
    async def _update(cls, name: str, botnav: TeleBotNav, message: Message, **params: Any) -> None:
        user_id = botnav.get_user(message).id
        # Changes of the role which is in use work at once in all chats
        old_params = conversation_store.get_role_params(user_id, name)
        user_roles.update_role(user_id, name, **params)
        conversation_store.update_role_in_chats(user_id, message.chat.id, name, old_params, params)
        await cls.show_role(name, botnav, message)

    # Name

    @classmethod
    async def request_name(cls, name: str | None, botnav: TeleBotNav, message: Message, error: str = '') -> None:
        botnav.set_next_handler(message, functools.partial(cls.receive_name, name))
        text = f'Send a new name for the role "{name}"' if name else 'Send a name for the new role'
        await cls._show(botnav, message, f'{error}\n\n{text}'.strip(), {'⬅️ Cancel': cls._get_way_back(name)})

    @classmethod
    def _get_way_back(cls, name: str | None) -> Callable[..., Coroutine[Any, Any, Any]]:
        return functools.partial(cls.show_role, name) if name else LLMRouter.show_roles_list

    @classmethod
    async def receive_name(cls, name: str | None, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        try:
            new_name = user_roles.check_name(user_id, message.text, CHAT_ROLES, name)
        except RoleError as exc:
            await cls.request_name(name, botnav, message, str(exc))
            return
        if not name:
            await cls.request_prompt(new_name, botnav, message)
            return
        user_roles.rename_role(user_id, name, new_name)
        for conversation in conversation_store.get_user_conversations(user_id):
            if conversation.role_name == name:
                conversation.role_name = new_name
        await cls.show_role(new_name, botnav, message)

    # Prompt

    @classmethod
    async def request_prompt(cls, name: str, botnav: TeleBotNav, message: Message, error: str = '') -> None:
        """Also the last step of creation, then there is no role with this name yet"""
        botnav.set_next_handler(message, functools.partial(cls.receive_prompt, name, ''))
        role = user_roles.get_user_roles(botnav.get_user(message).id).get(name)
        text = f'Send the system prompt for the role "{name}" as a message or as a .txt file'
        buttons = {'⬅️ Cancel': cls._get_way_back(name if role else None)}
        if not role:
            buttons = {'📋 Copy the current system prompt': functools.partial(cls.copy_prompt, name), **buttons}
        elif not error:
            prompt = role['system_prompt']
            if len(prompt) <= MESSAGE_LIMIT:
                await botnav.bot.send_message(message.chat.id, prompt)
            else:
                file = BytesIO(prompt.encode())
                file.name = 'prompt.txt'
                await botnav.bot.send_document(message.chat.id, file)
            # The current prompt is above, so the question must be below it
            await botnav.print_buttons(message.chat.id, buttons, text=text)
            return
        await cls._show(botnav, message, f'{error}\n\n{text}'.strip(), buttons)

    @classmethod
    async def copy_prompt(cls, name: str, botnav: TeleBotNav, message: Message) -> None:
        await cls._save_prompt(name, get_or_create_conversation(botnav, message).config.system_prompt, botnav, message)

    @classmethod
    async def receive_prompt(cls, name: str, beginning: str, botnav: TeleBotNav, message: Message) -> None:
        text = message.text
        if text and len(text) >= SPLIT_MESSAGE:
            # Telegram splits long texts. The handler is set before any await: the rest may be already here
            prompt = f'{beginning}\n{text}' if beginning else text
            botnav.set_next_handler(message, functools.partial(cls.receive_prompt, name, prompt))
            await cls._show(botnav, message, f'Received {len(prompt)} characters. If there is more, send the rest', {
                '✅ That is all': functools.partial(cls._save_prompt, name, prompt),
                '⬅️ Cancel': LLMRouter.show_roles_list
            })
            return
        try:
            if message.content_type == 'document':
                text = await cls._read_document(botnav, message)
        except RoleError as exc:
            await cls.request_prompt(name, botnav, message, str(exc))
            return
        await cls._save_prompt(name, f'{beginning}\n{text}' if beginning and text else text, botnav, message)

    @classmethod
    async def _read_document(cls, botnav: TeleBotNav, message: Message) -> str:
        if (message.document.file_size or 0) > user_roles.MAX_FILE_SIZE:
            raise RoleError('The file is too big')
        file_info = await botnav.bot.get_file(message.document.file_id)
        try:
            return (await botnav.bot.download_file(file_info.file_path)).decode('utf-8-sig')
        except UnicodeDecodeError:
            raise RoleError('The file must be a text in UTF-8') from None

    @classmethod
    async def _save_prompt(cls, name: str, prompt: str | None, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        try:
            prompt = user_roles.check_prompt(prompt)
            if name not in user_roles.get_user_roles(user_id):
                user_roles.add_role(user_id, user_roles.check_name(user_id, name, CHAT_ROLES), prompt)
        except RoleError as exc:
            await cls.request_prompt(name, botnav, message, str(exc))
            return
        await cls._update(name, botnav, message, system_prompt=prompt)

    # Calls

    @classmethod
    async def request_turn_prompt(cls, name: str, botnav: TeleBotNav, message: Message, error: str = '') -> None:
        role = user_roles.get_user_roles(botnav.get_user(message).id).get(name)
        if not role:
            await cls.show_roles(botnav, message)
            return
        botnav.set_next_handler(message, functools.partial(cls.receive_turn_prompt, name))
        prompt = role['turn_prompt']
        text = (
            'In calls with the model of the chat Jev decides whether you have finished the phrase. Send what it has to know '
            'about your speech, for example: "The user is a beginner in Greek and makes long pauses to recall words"'
        )
        if prompt:
            text += f'\n\nNow:\n{prompt}'
        buttons: dict[str, Any] = {'⬅️ Cancel': functools.partial(cls.show_role, name)}
        if prompt:
            buttons = {'🧹 Remove': functools.partial(cls._update_call, name, 'turn_prompt', ''), **buttons}
        await cls._show(botnav, message, f'{error}\n\n{text}'.strip(), buttons)

    @classmethod
    async def receive_turn_prompt(cls, name: str, botnav: TeleBotNav, message: Message) -> None:
        if message.text and len(message.text) >= SPLIT_MESSAGE:
            await cls.refuse_turn_prompt(name, botnav, message)
            return
        try:
            prompt = user_roles.check_prompt(message.text, user_roles.MAX_TURN_PROMPT)
        except RoleError as exc:
            await cls.request_turn_prompt(name, botnav, message, str(exc))
            return
        await cls._update(name, botnav, message, turn_prompt=prompt)

    @classmethod
    async def refuse_turn_prompt(cls, name: str, botnav: TeleBotNav, message: Message) -> None:
        """The next messages may be the rest of a text split by Telegram, so only the button allows to send another one"""
        botnav.set_next_handler(message, functools.partial(cls.refuse_turn_prompt, name))
        await cls._show(
            botnav, message, f'The text is too long, the limit is {user_roles.MAX_TURN_PROMPT} characters. Nothing is saved', {
                '✏️ Send another text': functools.partial(cls.request_turn_prompt, name),
                '⬅️ Cancel': functools.partial(cls.show_role, name)
            }
        )

    @classmethod
    async def show_pauses(cls, name: str, botnav: TeleBotNav, message: Message) -> None:
        buttons: dict[str, Any] = {f'Default ({MAX_PAUSE}s)': functools.partial(cls._update_call, name, 'max_pause', None)}
        for pause in CALL_PAUSES:
            buttons[f'{pause}s'] = functools.partial(cls._update_call, name, 'max_pause', pause)
        buttons['⬅️ Back'] = functools.partial(cls.show_role, name)
        await cls._show(botnav, message, 'How long to wait in calls if the phrase looks unfinished:', buttons)

    @classmethod
    async def _update_call(cls, name: str, key: str, value: Any, botnav: TeleBotNav, message: Message) -> None:
        await cls._update(name, botnav, message, **{key: value})

    # Export and import

    @classmethod
    async def export(cls, name: str, botnav: TeleBotNav, message: Message) -> None:
        role = user_roles.get_user_roles(botnav.get_user(message).id).get(name)
        if not role:
            await cls.show_roles(botnav, message)
            return
        file = BytesIO(user_roles.export_role(name, role).encode())
        file.name = f'role_{re.sub(r"[^\w-]+", "_", name)}.json'
        await botnav.bot.send_document(message.chat.id, file)

    @classmethod
    async def request_import(cls, botnav: TeleBotNav, message: Message, error: str = '') -> None:
        botnav.set_next_handler(message, cls.receive_import)
        await cls._show(
            botnav, message, f'{error}\n\nSend the JSON file of an exported role'.strip(), {'⬅️ Cancel': LLMRouter.show_roles_list}
        )

    @classmethod
    async def receive_import(cls, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        try:
            if message.content_type != 'document':
                raise RoleError('This is not a file')
            name, role, note = user_roles.parse_role(
                user_id, await cls._read_document(botnav, message), CHAT_ROLES, get_available_models(botnav, message)
            )
        except RoleError as exc:
            await cls.request_import(botnav, message, str(exc))
            return
        if name in user_roles.get_user_roles(user_id):
            await cls._show(botnav, message, f'You already have the role "{name}". Replace it? The old one can not be restored', {
                '✅ Yes, replace': functools.partial(cls.save_imported, name, role, note),
                '⬅️ Cancel': LLMRouter.show_roles_list
            })
            return
        await cls.save_imported(name, role, note, botnav, message)

    @classmethod
    async def save_imported(cls, name: str, role: dict[str, Any], note: str, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        old_params = conversation_store.get_role_params(user_id, name)
        try:
            user_roles.save_role(user_id, name, role)
        except RoleError as exc:
            await cls.request_import(botnav, message, str(exc))
            return
        conversation_store.update_role_in_chats(user_id, message.chat.id, name, old_params)
        await cls.show_role(name, botnav, message, f'✅ The role is imported\n{note}'.strip())

    # Other parameters

    @classmethod
    async def show_models(cls, name: str, botnav: TeleBotNav, message: Message) -> None:
        buttons: dict[str, Any] = {'Default model of the bot': functools.partial(cls.set_model, name, None)}
        for key, model in get_available_models(botnav, message).items():
            buttons[f'{get_model_title(model)} ({model.provider.value})'] = functools.partial(cls.set_model, name, key)
        buttons['⬅️ Back'] = functools.partial(cls.show_role, name)
        await cls._show(botnav, message, f'Model for the role "{name}":', buttons)

    @classmethod
    async def set_model(cls, name: str, model: str | None, botnav: TeleBotNav, message: Message) -> None:
        await cls._update(name, botnav, message, model=model)

    @classmethod
    async def toggle(cls, name: str, key: str, botnav: TeleBotNav, message: Message) -> None:
        role = user_roles.get_user_roles(botnav.get_user(message).id).get(name, {})
        await cls._update(name, botnav, message, **{key: not role.get(key)})

    @classmethod
    async def request_delete(cls, name: str, botnav: TeleBotNav, message: Message) -> None:
        await cls._show(botnav, message, f'Delete the role "{name}"? It can not be restored', {
            '🗑️ Yes, delete': functools.partial(cls.delete, name),
            '⬅️ Cancel': functools.partial(cls.show_role, name)
        })

    @classmethod
    async def delete(cls, name: str, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        old_params = conversation_store.get_role_params(user_id, name)
        user_roles.delete_role(user_id, name)
        conversation_store.update_role_in_chats(user_id, message.chat.id, name, old_params)  # the default one instead of it
        await cls.show_roles(botnav, message)


class LLMRouter:
    @classmethod
    async def reset_conversation(cls, botnav: TeleBotNav, message: Message) -> None:
        start_conversation(botnav, message)

        if message.state_data:
            message.state_data.pop('delayed_message', None)
            message.state_data.pop('prettify_answers', None)
            message.state_data.pop('speech_model', None)

        await cls.show_chat_options(botnav, message)

    ## Options handlers
    @classmethod
    async def set_one_off(cls, botnav: TeleBotNav, message: Message) -> None:
        conversation = get_or_create_conversation(botnav, message)
        if conversation.config.one_off:
            conversation.set_config_param('one_off', False)
        else:
            conversation.set_config_param('one_off', True)

        await cls.show_chat_options(botnav, message)

    @classmethod
    async def switch_delayed_message_mode(cls, botnav: TeleBotNav, message: Message) -> None:
        if not message.state_data.get('delayed_message', False):
            message.state_data['delayed_message'] = True
        else:
            message.state_data['delayed_message'] = False

        await cls.show_chat_options(botnav, message)

    @classmethod
    async def request_set_max_tokens(cls, botnav: TeleBotNav, message: Message) -> None:
        await botnav.bot.edit_message_text("Set maximum tokens in response"
            " randomnes in its responses)", message.chat.id, message.message_id)

        botnav.set_next_handler(message, cls.set_max_tokens)

    @classmethod
    async def set_max_tokens(cls, botnav: TeleBotNav, message: Message) -> None:
        conversation = get_or_create_conversation(botnav, message)
        try:
            if not message.text:
                raise ValueError()

            max_tokens = int(message.text)

            if max_tokens <= 0:
                raise ValueError()

            conversation.set_config_param('max_tokens', max_tokens)
            print(max_tokens)
            await cls.show_chat_options(botnav, message)
        except (ValueError, TypeError):
            await botnav.bot.send_message(message.chat.id, "Invalid max tokens value, must be a positive integer")
            return

    @classmethod
    async def request_set_system_prompt(cls, botnav: TeleBotNav, message: Message) -> None:
        conversation = get_or_create_conversation(botnav, message)
        await botnav.bot.edit_message_text(
            f"Set the prompt of your opponent, current prompt: \n{conversation.config.system_prompt}",
            message.chat.id,
            message.message_id
        )

        botnav.set_next_handler(message, cls.set_system_prompt)

    @classmethod
    async def set_system_prompt(cls, botnav: TeleBotNav, message: Message) -> None:
        conversation = get_or_create_conversation(botnav, message)
        conversation.set_config_param('system_prompt', message.text)
        # They describe the user of the previous role
        conversation.set_config_param('turn_prompt', None)
        conversation.set_config_param('max_pause', None)

        await cls.show_chat_options(botnav, message)

    @classmethod
    async def clean_conversation(cls, botnav: TeleBotNav, message: Message) -> None:
        conversation = get_or_create_conversation(botnav, message)
        last_len = len(conversation.messages)
        conversation.clear_conversation()

        if len(conversation.messages) == last_len:
            return

        await cls.show_chat_options(botnav, message)

    @classmethod
    async def show_models_list(cls, botnav: TeleBotNav, message: Message) -> None:
        buttons: dict[str, Callable[..., Coroutine[Any, Any, Any]]] = {
            f"{get_model_title(model)} ({model.provider.value})": functools.partial(
                cls.switch_llm_model,
                model
            ) for name, model in get_available_models(botnav, message).items()
        }
        buttons['⬅️ Back'] = cls.show_chat_options

        await botnav.print_buttons(
            message.chat.id,
            buttons,
            message_to_rewrite=message,
            text='Available models:',
            row_width=1,
        )

    @classmethod
    async def switch_llm_model(cls, model: LLMModel, botnav: TeleBotNav, message: Message) -> None:
        conversation = get_or_create_conversation(botnav, message)
        user_id = botnav.get_user(message).id

        if is_llm_model_allowed(user_id, model):
            conversation.set_model(model)

        await cls.show_chat_options(botnav, message)

    @classmethod
    async def show_roles_list(cls, botnav: TeleBotNav, message: Message) -> None:
        botnav.clean_next_handler(message)
        own_roles = user_roles.get_user_roles(botnav.get_user(message).id)
        buttons: dict[str, Callable[..., Coroutine[Any, Any, Any]]] = {
            x: functools.partial(cls.set_role, x) for x in CHAT_ROLES.keys()
        }
        buttons.update({f'⭐ {x}': functools.partial(cls.set_role, x) for x in own_roles})
        buttons['➕ New role'] = functools.partial(RoleEditor.request_name, None)
        buttons['📥 Import a role'] = RoleEditor.request_import
        if own_roles:
            buttons['✏️ Edit my roles'] = RoleEditor.show_roles
        buttons['⬅️ Back'] = cls.show_chat_options

        await botnav.print_buttons(
            message.chat.id,
            buttons,
            message_to_rewrite=message,
            text='Available roles:',
            row_width=2,
        )

    @classmethod
    async def set_role(cls, role: str, botnav: TeleBotNav, message: Message) -> None:
        botnav.clean_next_handler(message)
        apply_role(botnav.get_user(message).id, get_or_create_conversation(botnav, message), role)
        await cls.show_chat_options(botnav, message)

    @classmethod
    async def show_memory_list(cls, botnav: TeleBotNav, message: Message) -> None:
        conversation = get_or_create_conversation(botnav, message)

        if not conversation.memory:
            conversation.load_memory()

        is_empty = not conversation.memory

        buttons: dict[str, Callable[..., Coroutine[Any, Any, Any]]] = {
            x: functools.partial(cls.show_memory, x) for x in conversation.memory.keys()
        }
        buttons['⏸ Switch off' if conversation.config.memory else '▶️ Switch on'] = cls.toggle_memory
        buttons['⬅️ Back'] = cls.show_capabilities

        await botnav.print_buttons(
            message.chat.id,
            buttons,
            row_width=1,
            message_to_rewrite=message,
            text=(
                f'💾 Memory is {"on" if conversation.config.memory else "off, nothing is deleted"}. '
                + ('It is empty.' if is_empty else 'What the model remembers about you, press to see or delete:')
            )
        )

    @classmethod
    async def show_memory(cls, key: str, botnav: TeleBotNav, message: Message) -> None:
        conversation = get_or_create_conversation(botnav, message)

        if not conversation.memory or key not in conversation.memory:
            return

        value = conversation.memory.get(key, '')

        await botnav.print_buttons(
            message.chat.id,
            {
                '🗑️ Delete': functools.partial(cls.delete_memory, key),
                '⬅️ Back': cls.show_memory_list
            },
            row_width=1,
            message_to_rewrite=message,
            text=f"Memory key: {key}\nValue: {value}"
        )

    @classmethod
    async def delete_memory(cls, key: str, botnav: TeleBotNav, message: Message) -> None:
        conversation = get_or_create_conversation(botnav, message)

        if not conversation.memory or key not in conversation.memory:
            return

        if key in conversation.memory:
            conversation.delete_memory(key)

        await botnav.bot.send_message(
            message.chat.id,
            f"Memory key: {key} deleted"
        )
        await cls.show_memory_list(botnav, message)

    @classmethod
    async def toggle_memory(cls, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        if not is_permitted(user_id, 'can_use_memory_tool'):
            return

        cls._switch_memory(botnav, message)
        await cls.show_memory_list(botnav, message)

    @classmethod
    def _switch_memory(cls, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        is_on = not get_or_create_conversation(botnav, message).config.memory
        conversation_store.set_user_param(user_id, 'memory', is_on)
        set_setting(user_id, 'memory', is_on)

    @classmethod
    def _get_capabilities(cls, botnav: TeleBotNav, message: Message) -> dict[str, tuple[str, bool]]:
        """Setting -> title and state, only what is allowed to the user"""
        user_id = botnav.get_user(message).id
        settings = get_settings(user_id)
        can_use_tools = is_permitted(user_id, 'can_use_tools')
        available = {
            'interests_enabled': ('📚 Interests', can_use_tools and can_connect_interests(message, user_id)),
            'web_pages': ('🌐 Web pages', can_use_tools),
            'web_apps': ('📱 App creator', can_use_tools),
            'images': ('🎨 Images', can_use_tools and get_drawing_models(user_id)),
            'video': ('🎬 Video', can_use_tools and get_video_models(user_id)),
            'music': ('🎵 Music', can_use_tools and get_music_models(user_id)),
            'memory': ('💾 Memory', is_permitted(user_id, 'can_use_memory_tool')),
        }
        states = settings | {
            'interests_enabled': is_interests_connected(user_id),
            'memory': get_or_create_conversation(botnav, message).config.memory
        }
        return {key: (title, states[key]) for key, (title, is_available) in available.items() if is_available}

    @classmethod
    async def show_capabilities(cls, botnav: TeleBotNav, message: Message) -> None:
        botnav.clean_next_handler(message)
        user_id = botnav.get_user(message).id
        buttons: dict[str, Callable[..., Coroutine[Any, Any, Any]]] = {}
        for key, (title, is_on) in cls._get_capabilities(botnav, message).items():
            details = ''
            if key in CAPABILITY_MODELS:
                handler = functools.partial(cls.show_media_models, CAPABILITY_MODELS[key])
                details = f'({cls._get_media_model(CAPABILITY_MODELS[key], botnav, message)})'
            elif key == 'interests_enabled':
                handler = functools.partial(show_interests, cls.show_capabilities)
            elif key == 'memory':
                handler = cls.show_memory_list
            else:
                handler = functools.partial(cls.toggle_capability, key)
            buttons[f'{title}{details} {"✅" if is_on else "❌"}'] = handler
        for key in ('tts_model', 'stt_model', 'call_tts_model', 'call_stt_model'):
            title, get_models = MEDIA_PREFERENCES[key]
            if get_models(user_id):
                current = cls._get_media_model(key, botnav, message)
                buttons[f'{title}({current})'] = functools.partial(cls.show_media_models, key)
        buttons['⬅️ Back'] = cls.show_chat_options

        await botnav.print_buttons(
            message.chat.id,
            buttons,
            message_to_rewrite=message if message.from_user.is_bot else None,
            text=(
                'What the model can do and its settings. Web pages and App creator are switched right here, '
                'the others have their own menu.\n\n'
                '🌐 Web pages - reading a page by its address. Web search is not affected, GPT reads pages with it'
            ),
            row_width=1,
        )

    @classmethod
    async def toggle_capability(cls, key: str, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        # Otherwise it is a button of an old message
        if key in cls._get_capabilities(botnav, message):
            set_setting(user_id, key, not get_settings(user_id)[key])
        if key in CAPABILITY_MODELS:
            await cls.show_media_models(CAPABILITY_MODELS[key], botnav, message)
        else:
            await cls.show_capabilities(botnav, message)

    @classmethod
    async def toggle_prettyfy_answers(cls, botnav: TeleBotNav, message: Message) -> None:
        if not message.state_data.get('prettify_answers', True):
            message.state_data['prettify_answers'] = True
        else:
            message.state_data['prettify_answers'] = False
        await cls.show_chat_options(botnav, message)

    @classmethod
    async def show_telegram_features(cls, botnav: TeleBotNav, message: Message) -> None:
        settings = get_settings(botnav.get_user(message).id)

        titles = {
            'streaming': '⚡ Streaming answers',
            'stop_button': '⏹ Stop button',
            'tool_status': '🔧 Show used tools',
            'rich_messages': '📰 Rich messages',
            'charts': '📊 Charts',
            'widgets': '🧩 HTML widgets',
            'reply_context': '💬 Replies and quotes',
        }
        buttons: dict[str, Callable[..., Coroutine[Any, Any, Any]]] = {
            f'{title} {"✅" if settings[key] else "❌"}': functools.partial(cls.toggle_telegram_feature, key)
            for key, title in titles.items()
        }
        if are_widgets_blocked():
            note = 'Telegram does not allow bots to send widgets now: charts are sent as pictures, other widgets are off.'
        else:
            note = 'If Telegram refuses a widget, a chart is sent as a picture.'
        buttons[f'⏱ Streaming update interval({settings["draft_interval"]:g}s)'] = cls.switch_draft_interval
        buttons['⬅️ Back'] = cls.show_chat_options

        await botnav.print_buttons(
            message.chat.id,
            buttons,
            message_to_rewrite=message,
            text=(
                'Telegram features:\n\n'
                '⚡ Streaming - the answer appears while it is being generated. '
                'Stop button, used tools and interval work only with streaming\n'
                '📰 Rich - tables, headings and formulas, needs "Prettify answers"\n'
                f'📊 Charts and 🧩 widgets - the model can show interactive blocks in the chat. {note}\n'
                '💬 Replies - the model sees the message, the quote or the photo you reply to\n\n'
                'Streaming, charts and widgets work only in private chats. '
                'If something is not displayed, update Telegram or turn the feature off.'
            ),
            row_width=1,
        )

    @classmethod
    async def toggle_telegram_feature(cls, key: str, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        set_setting(user_id, key, not get_settings(user_id)[key])
        await cls.show_telegram_features(botnav, message)

    @classmethod
    async def switch_draft_interval(cls, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        position = DRAFT_INTERVALS.index(get_settings(user_id)['draft_interval'])
        set_setting(user_id, 'draft_interval', DRAFT_INTERVALS[(position + 1) % len(DRAFT_INTERVALS)])
        await cls.show_telegram_features(botnav, message)

    @classmethod
    async def stop_generation_handler(cls, update: MessageGenerationStopped) -> None:
        stop_generation(update.chat.id, update.draft_id)

    @classmethod
    async def show_speech_models_list(cls, botnav: TeleBotNav, message: Message) -> None:
        buttons: dict[str, Callable[..., Coroutine[Any, Any, Any]]] = {
            f"{name}": functools.partial(
                cls.switch_speech_model,
                name
            ) for name in SPEECH_MODELS
        }

        buttons['Off'] = functools.partial(
            cls.switch_speech_model,
            'Off'
        )
        buttons['⬅️ Back'] = cls.show_chat_options

        await botnav.print_buttons(
            message.chat.id,
            buttons,
            message_to_rewrite=message,
            text='Available speech models:',
            row_width=2,
        )

    @classmethod
    def _get_media_model(cls, key: str, botnav: TeleBotNav, message: Message) -> str:
        models = MEDIA_PREFERENCES[key][1](botnav.get_user(message).id)
        preferred = getattr(get_or_create_conversation(botnav, message).config, key)
        # Models of OpenAI are not in the list of Replicate
        return preferred if preferred in models else choose_model(preferred, models)

    @classmethod
    async def show_media_models(cls, key: str, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        title, get_models = MEDIA_PREFERENCES[key]
        current = cls._get_media_model(key, botnav, message)
        buttons: dict[str, Callable[..., Coroutine[Any, Any, Any]]] = {}
        text = title
        for capability, model_key in CAPABILITY_MODELS.items():
            if model_key == key:
                is_on = get_settings(user_id)[capability]
                buttons['⏸ Switch off' if is_on else '▶️ Switch on'] = functools.partial(cls.toggle_capability, capability)
                text += f' is {"on" if is_on else "off"}'
        buttons |= {
            f'{"☑️ " if name == current else ""}{name}': functools.partial(cls.switch_media_model, key, name)
            for name in get_models(user_id)
        }
        buttons['⬅️ Back'] = cls.show_capabilities

        notes = {
            'drawing_model': 'It also edits and upscales pictures. Pictures found on the internet are shown even when it is off.',
            'tts_model': 'It also reads aloud in the Greek app. Models with or/ work through OpenRouter, the others through Replicate.',
            'stt_model': 'It also recognizes your voice messages. Models with or/ work through OpenRouter, whisper-1 through OpenAI, '
                'the others through Replicate.',
            'call_tts_model': 'Reads aloud in calls with "Model of the chat". The first ones answer faster, '
                'or/gemini-3.8-flash-tts and or/speech-2.8-turbo add 1-3 seconds of silence. '
                'Models without or/ work through Replicate, they are slower, but don\'t need OpenRouter. The voice is chosen on the page of the call.',
            'call_stt_model': 'Recognizes your speech in calls with "Model of the chat". or/scribe-v3 is one of the fastest. '
                'Models without or/ work through Replicate, they are slower, but don\'t need OpenRouter.',
        }
        await botnav.print_buttons(
            message.chat.id,
            buttons,
            message_to_rewrite=message,
            text='\n\n'.join(x for x in (
                text, notes.get(key),
                'It works from the next call:' if key.startswith('call_')
                else 'The model used by default. To use another one once, just name it in your message:'
            ) if x),
            row_width=2,
        )

    @classmethod
    async def switch_media_model(cls, key: str, model_name: str, botnav: TeleBotNav, message: Message) -> None:
        user_id = botnav.get_user(message).id
        set_setting(user_id, key, model_name)
        conversation_store.set_user_param(user_id, key, model_name)
        await cls.show_media_models(key, botnav, message)

    @classmethod
    async def switch_speech_model(cls, model_name: str, botnav: TeleBotNav, message: Message) -> None:
        message.state_data['speech_model'] = model_name
        await cls.show_chat_options(botnav, message)

    @classmethod
    async def show_help(cls, botnav: TeleBotNav, message: Message) -> None:
        # It is longer than one message
        settings = get_settings(botnav.get_user(message).id) | {'streaming': False, 'rich_messages': False}
        async with ReplySender(botnav.bot, message.chat.id, settings) as sender:
            await sender.feed(HELP_CONTENT.strip())
            await sender.finish()

    @classmethod
    async def continue_with_new_conversation(cls, botnav: TeleBotNav, message: Message) -> None:
        conversation = get_or_create_conversation(botnav, message)
        conversation.clear_conversation(older_than=OLD_CONVERSATION_TIMEOUT)
        await cls.get_reply(botnav, message)

    @classmethod
    async def continue_with_old_conversation(cls, botnav: TeleBotNav, message: Message) -> None:
        conversation = get_or_create_conversation(botnav, message)
        conversation.refresh_last_message_time()
        await cls.get_reply(botnav, message)

    @classmethod
    async def show_chat_options(cls, botnav: TeleBotNav, message: Message) -> None:
        # Otherwise the next question would be taken for a token or another value which is not expected anymore
        botnav.clean_next_handler(message)
        user_id = botnav.get_user(message).id
        conversation = get_or_create_conversation(botnav, message)
        one_off_status = "✅" if conversation.config.one_off else "❌"
        max_tokens = conversation.config.max_tokens
        send_mode = "✅" if message.state_data.get('delayed_message', False) else "❌"
        conversation_length = len(conversation.messages)
        role = conversation.role_name
        model = conversation.config.model
        prettyfy_answers = "✅" if message.state_data.get('prettify_answers', True) else "❌"
        speech_model = message.state_data.get('speech_model', 'Off')
        model_title = get_model_title(model)
        # Telegram opens Mini Apps only from private chats
        can_call = message.chat.type == 'private' and is_call_available(user_id)

        try:
            await botnav.print_buttons(
                message.chat.id,
                {
                    '📞 Live call': get_call_page() if can_call else None,
                    f'🎨 Prettify answers {prettyfy_answers}': cls.toggle_prettyfy_answers,
                    '✨ Telegram features': cls.show_telegram_features,
                    f'🎯 One Off {one_off_status}': cls.set_one_off,
                    f'📤 Send upon command {send_mode}': cls.switch_delayed_message_mode,
                    f'🔢 Max tokens({max_tokens})': cls.request_set_max_tokens,
                    '🏁 Set system prompt': cls.request_set_system_prompt,
                    f'🤖 Model({model_title})': cls.show_models_list,
                    f'👥 Role({role})': cls.show_roles_list,
                    '🛠 Capabilities': (
                        cls.show_capabilities if cls._get_capabilities(botnav, message) or is_replicate_available(user_id) or can_call else None
                    ),
                    f'🗣️ Speech Model({speech_model})': cls.show_speech_models_list,
                    '🔄 Reset conversation': cls.reset_conversation,
                    f'🧹 Clean conversation({conversation_length})': cls.clean_conversation,
                    '❓ Help': cls.show_help,
                },
                row_width=1,
                message_to_rewrite=message if message.from_user.is_bot else None,
                text='Send message to chat, additional options:'
            )
        except ApiTelegramException as exc:
            if 'Bad Request: message is not modified' in exc.description:
                return
            raise exc

    @classmethod
    async def attach_audio(
        cls, botnav: TeleBotNav, message: Message, conversation: ConversationManager, media: Any, title: str
    ) -> tuple[str, str | None]:
        """Note about the audio with its id for media models, and the recording itself if the model can listen to it"""
        data = await botnav.await_coro_sending_action(message.chat.id, load_audio(botnav.bot, media), 'typing')
        recording = None
        note = ''
        if conversation.config.model.audio:
            recording = await botnav.await_coro_sending_action(message.chat.id, make_llm_audio(data), 'typing')
            if not recording:
                note = ' [It is too long, so you can not hear it]'
        return f'[{title} "{get_audio_title(media)}", audio_id: {conversation.cache_data(data)}]{note}', recording

    @classmethod
    async def get_replied_image(cls, botnav: TeleBotNav, message: Message) -> bytes | None:
        file_id = get_replied_photo_id(message)
        if not file_id:
            return None
        try:
            file_info = await botnav.bot.get_file(file_id)
            return await botnav.bot.download_file(file_info.file_path)
        except Exception as exc:
            # The question itself is more important than the picture
            logger.warning(f'Failed to download the replied photo: {type(exc).__name__}')
            return None

    @classmethod
    async def chat_message_handler(cls, botnav: TeleBotNav, message: Message) -> None:
        incoming = get_or_create_conversation(botnav, message).incoming
        is_album = message.content_type != 'text' and bool(message.media_group_id)
        # Only the message with the caption requests the answer to an album, if the answer has not been given without the others
        is_silent = is_album and message.caption is None
        pause = ALBUM_PAUSE if message.media_group_id else MESSAGE_PAUSE
        with incoming.receive(pause, message.date, is_album, is_silent) as arrival:
            if not await cls.receive_message(botnav, message, arrival):
                return

        if is_silent and not arrival.is_missed and not arrival.is_late:
            return

        with incoming.ask(arrival):
            # Forwarded messages and other images of an album come after the message with the question
            await botnav.await_coro_sending_action(message.chat.id, incoming.wait_for_all(arrival), 'typing')
            await asyncio.wait_for(cls.get_reply(botnav, message, is_requested=False), timeout=LLM_RESPONSE_TIMEOUT)

    @classmethod
    async def receive_message(cls, botnav: TeleBotNav, message: Message, arrival: Arrival) -> bool:
        """Adds the message to the conversation, returns True if it can be answered"""
        audio = get_audio(message) if message.content_type in ('audio', 'document') else None
        file = get_document(message) if message.content_type == 'document' else None
        if message.content_type not in ('text', 'voice', 'photo') and not audio and not file:
            return False

        text = ''
        image = None
        recordings: list[str] = []
        documents: list[Document] = []
        user_id = botnav.get_user(message).id
        conversation = get_or_create_conversation(botnav, message)
        can_attach_audio = conversation.config.model.audio or accepts_audio(user_id)

        if audio:
            if not can_attach_audio:
                await botnav.bot.send_message(
                    message.chat.id, 'This model can not listen to audio, choose the one with 👂 in the options'
                )
                return False
            try:
                text, recording = await cls.attach_audio(botnav, message, conversation, audio, 'The user attached audio')
            except AudioError as exc:
                await botnav.bot.send_message(message.chat.id, str(exc))
                return False
            if recording:
                recordings.append(recording)
            if message.caption:
                text += f'\n\n{message.caption}'

        if file:
            try:
                document = await botnav.await_coro_sending_action(
                    message.chat.id, load_document(botnav.bot, file), 'typing'
                )
            except DocumentError as exc:
                await botnav.bot.send_message(message.chat.id, str(exc))
                return False
            text = message.caption or ''
            image = document.picture
            if not image:
                documents.append(document)

        if message.content_type == 'voice' and conversation.config.model.audio:
            try:
                note, recording = await cls.attach_audio(
                    botnav, message, conversation, message.voice, 'The user speaks to you in the recording, answer them:'
                )
            except AudioError as exc:
                await botnav.bot.send_message(message.chat.id, str(exc))
                return False
            if recording:
                text = note
                recordings.append(recording)

        # Too long recordings are recognized even if the model can listen
        if message.content_type == 'voice' and not recordings:
            result = await botnav.await_coro_sending_action(
                message.chat.id,
                SpeechHelper.extract_text_from_voice(botnav, message),
                'typing'
            )

            if result:
                text = result
                await botnav.bot.send_message(message.chat.id, f'You said: "{text}"')

        if message.content_type == 'text' and message.text:
            text = message.text

        if message.content_type == 'photo' and message.photo:
            if message.caption:
                text = message.caption
            file_info = await botnav.bot.get_file(message.photo[-1].file_id)
            image = await botnav.bot.download_file(file_info.file_path)

        if not text and not image and not documents:
            return False

        images = [image] if image else []
        # Only one message of an album has a caption, others would repeat the same context
        if get_settings(user_id)['reply_context'] and (text or not message.media_group_id):
            context = get_reply_context(message)
            if context:
                text = f'{context}\n\n{text}'.strip()
            replied_image = await cls.get_replied_image(botnav, message)
            if replied_image:
                images.insert(0, replied_image)
            replied_audio = get_audio(get_replied_source(message))
            if replied_audio and can_attach_audio:
                try:
                    note, recording = await cls.attach_audio(
                        botnav, message, conversation, replied_audio, 'Audio of the replied message'
                    )
                    if recording:
                        recordings.insert(0, recording)
                except AudioError as exc:
                    note = f'[Audio of the replied message is not available: {exc}]'
                text = f'{note}\n{text}'
            replied_file = get_document(get_replied_source(message))
            # An old conversation may be cleared before the answer
            is_known = replied_file and not conversation.is_old_conversation(OLD_CONVERSATION_TIMEOUT) \
                and conversation.has_file(replied_file.file_unique_id)
            if replied_file and not is_known:
                try:
                    document = await botnav.await_coro_sending_action(
                        message.chat.id, load_document(botnav.bot, replied_file), 'typing'
                    )
                    if document.picture:
                        images.insert(0, document.picture)
                    else:
                        documents.insert(0, document)
                except DocumentError as exc:
                    text = f'[The file of the replied message is not available: {exc}]\n{text}'

        # One message with the question, otherwise "One Off" mode and models would see them as separate questions
        text = '\n\n'.join([*(describe_text(x) for x in documents if x.text), text]).strip()
        pdfs = [x for x in documents if x.pdf]

        # Wait for the current answer, otherwise the question would get in the middle of it
        async with conversation.lock:
            is_old_conversation = conversation.is_old_conversation(OLD_CONVERSATION_TIMEOUT)

            is_continued = arrival.is_missed or arrival.is_late

            def add_message(**params: Any) -> None:
                added = conversation.add_message(role=MessageRole.USER, is_continued=is_continued, **params)
                arrival.message_ids.append(added.id)

            if text:
                add_message(
                    content=text,
                    file_ids=[x.file_id for x in documents if x.text and x.file_id]
                )

            for document in pdfs:
                if document.file_id:
                    conversation.remove_document(document.file_id)
                add_message(
                    content=document.pdf,
                    content_type=MessageType.DOCUMENT,
                    file_name=document.name,
                    file_ids=[document.file_id] if document.file_id else []
                )

            for recording in recordings:
                add_message(
                    content=recording,
                    content_type=MessageType.AUDIO
                )

            for image in images:
                encoded_image = encode_jpg_image(image)
                image_id = conversation.cache_data(image)

                add_message(
                    content=encoded_image,
                    content_type=MessageType.IMAGE,
                    image_id=image_id
                )

        if pdfs and not conversation.config.model.documents:
            await botnav.bot.send_message(
                message.chat.id,
                f'📄 {conversation.config.model.title or conversation.config.model.name} can not read PDF. '
                'Choose a model with 📄 in the options, the file stays in the conversation'
            )
            if not text:
                return False

        if is_old_conversation:
            await botnav.print_buttons(
                message.chat.id,
                {
                    '🧹 New': cls.continue_with_new_conversation,
                    '📩 Old': cls.continue_with_old_conversation,
                },
                'Do you want to continue the old conversation or start a new one?'
            )
            return False

        if message.state_data.get('delayed_message', False):
            await botnav.print_buttons(
                message.chat.id,
                {
                    '📩 Send': cls.get_reply,
                },
                'Press to send'
            )
            return False

        return True

    @classmethod
    async def get_reply(cls, botnav: TeleBotNav, message: Message, is_requested: bool = True) -> None:
        """`is_requested` is for the buttons, they are about the question which could be asked before a call"""
        conversation = get_or_create_conversation(botnav, message)

        async with conversation.lock:
            if is_requested:
                conversation.resume_question()
            # Several messages sent in a row are answered together
            if conversation.has_unanswered_question():
                conversation.postponed_ids = set()
                if conversation.incoming.has_missed():
                    try:
                        await botnav.bot.send_message(
                            message.chat.id,
                            '⏳ Not everything you sent is loaded yet. I answer without it, and to the rest when it comes'
                        )
                    except Exception as exc:
                        logger.warning(f'Failed to warn about missed messages: {exc}')
                with conversation.incoming.answer():
                    await cls.answer(botnav, message, conversation)

    @classmethod
    async def answer(cls, botnav: TeleBotNav, message: Message, conversation: ConversationManager) -> None:
        user = botnav.get_user(message)
        chat_id = message.chat.id
        is_private = message.chat.type == 'private'
        speech_model: str = message.state_data.get('speech_model', 'Off')
        error: Exception | None = None

        async def send_speech(text: str) -> None:
            await openai_send_speech(botnav, message, text, speech_model)

        async def show_typing() -> None:
            if not sender.shows_progress:
                await botnav.send_chat_action(chat_id, 'typing')

        async def generate() -> None:
            answer = conversation.make_request(
                ToolContext(
                    user_id=user.id, chat_id=chat_id, botnav=botnav,
                    features=get_enabled_features(user.id, is_private),
                    inline_images=sender.pending_images if sender.rich else None,
                    processing_callback=show_typing, status_callback=sender.set_status
                )
            )
            async with aclosing(answer):
                async for chunk in answer:
                    if chunk is None:
                        await sender.flush()
                    else:
                        await sender.feed(chunk)

        async def load_images(urls: list[str]) -> dict[str, bytes]:
            return (await load_known_images(conversation, urls))[0]

        async with ReplySender(
            botnav.bot,
            chat_id,
            get_settings(user.id),
            is_private=is_private,
            prettify=message.state_data.get('prettify_answers', True),
            speech_callback=send_speech if speech_model != 'Off' else None,
            get_image=conversation.get_cached_data,
            load_images=load_images
        ) as sender:
            conversation.set_config_param('output_hint', RICH_OUTPUT_HINT if sender.rich else None)
            try:
                await show_typing()
            except Exception as exc:
                logger.warning(f'Failed to send chat action: {exc}')
            try:
                await sender.run(generate())
            except Exception as exc:
                logger.exception(exc)
                error = exc
            # What is already generated is useful even if the rest has failed
            try:
                await sender.finish()
            except Exception as exc:
                logger.exception(exc)
                error = error or exc

        if sender.stopped and conversation.has_unanswered_question():
            # Otherwise the stopped question would be answered together with the next one
            conversation.add_message(role=MessageRole.ASSISTANT, content='(stopped by the user)')

        save_conversation(user.id, conversation)

        if error is None:
            return
        if is_context_exceeded(error):
            conversation.clear_conversation()
            await botnav.bot.send_message(
                chat_id, 'The conversation is too long for this model, its history is cleared. Send your message again'
            )
        elif getattr(error, 'status_code', None) in (400, 413) and conversation.remove_documents():
            await botnav.bot.send_message(
                chat_id,
                'The model did not accept the request, most likely because of the PDF: it may be protected by a password '
                'or have too many pages. The file is removed from the conversation, send another one or ask without it'
            )
        elif conversation.has_unanswered_question():
            await botnav.print_buttons(chat_id, {'🔁 Retry': cls.get_reply}, describe_error(error))
        else:
            await botnav.bot.send_message(chat_id, describe_error(error))

    @classmethod
    async def run(cls, botnav: TeleBotNav, message: Message) -> None:
        botnav.wipe_commands(message, preserve=['start', 'openai'])
        botnav.add_command(message, 'chat_gpt_reset', '🔄 Reset conversation', cls.reset_conversation)
        botnav.add_command(message, 'chat_gpt_clean', '🧹 Clean conversation', cls.clean_conversation)
        botnav.add_command(message, 'chat_gpt_options', '⚙️ Chat gpt Options', cls.show_chat_options)
        botnav.set_default_handler(message, cls.chat_message_handler)
        botnav.clean_next_handler(message)
        get_or_create_conversation(botnav, message)
        await botnav.send_commands(message)
        await cls.show_chat_options(botnav, message)
