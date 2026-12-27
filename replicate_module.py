"""Menu of the models of Replicate"""
import functools
from io import BytesIO
from copy import copy
from typing import Any

from telebot.types import Message
from replicate.exceptions import ModelError

from lib import media_runner
from lib.audio import AudioError, get_audio, is_audio_url, load_audio, make_audio_file
from lib.media_models import REPLICATE_MODELS, InputError, convert_param, get_allowed_replicate_models, get_input_field
from lib.media_runner import MediaLimitError
from telebot_nav import TeleBotNav
from logger import logger


def get_model_params(telebot_nav: TeleBotNav, user_id: int, model_name: str) -> dict[str, Any]:
    if model_name not in get_allowed_replicate_models(user_id):
        return {}
    return REPLICATE_MODELS[model_name]


async def replicate_set_select_param(param_name: str, value: str, botnav: TeleBotNav, message: Message):
    await botnav.bot.delete_message(message.chat.id, message.message_id)
    message.state_data['replicate_params'][param_name] = value
    await botnav.bot.send_message(message.chat.id, f"Param {param_name} was set to: {value}")
    await replicate_print_params_buttons(botnav, message)


async def replicate_set_input_param(param_name: str, botnav: TeleBotNav, message: Message):
    param = REPLICATE_MODELS[message.state_data['replicate_model']]['available_params'][param_name]
    value = message.text

    if param['type'] in ('int', 'float', 'bool', 'str'):
        if not value:
            await botnav.bot.send_message(
                message.chat.id, f'{param_name} has to be a text message, choose the parameter and try again'
            )
            return
        try:
            value = convert_param(param_name, param, value)
        except InputError as exc:
            await botnav.bot.send_message(message.chat.id, f'{exc}, choose the parameter and try again')
            return

    if param['type'] == 'photo':
        file_info = await botnav.bot.get_file(message.photo[-1].file_id)
        file_content = await botnav.bot.download_file(file_info.file_path)
        value = BytesIO(file_content)

    if param['type'] == 'photo_list':
        if not message.state_data['replicate_params'].get(param_name):
            message.state_data['replicate_params'][param_name] = []

        value = message.state_data['replicate_params'][param_name]

        file_info = await botnav.bot.get_file(message.photo[-1].file_id)
        file_content = await botnav.bot.download_file(file_info.file_path)
        value.append(BytesIO(file_content))

    if param['type'] == 'audio':
        await replicate_set_audio_param(param_name, botnav, message)
        return

    message.state_data['replicate_params'][param_name] = value
    await botnav.bot.send_message(message.chat.id, f"Param {param_name} was set to: {value}")
    await replicate_print_params_buttons(botnav, message)


async def replicate_set_audio_param(param_name: str, botnav: TeleBotNav, message: Message) -> None:
    media = get_audio(message)
    if not media:
        url = (message.text or '').strip()
        if not is_audio_url(url):
            await botnav.bot.send_message(
                message.chat.id, 'This is not an audio file or a link to it, choose the parameter and try again'
            )
            return
        message.state_data['replicate_params'][param_name] = url
        await botnav.bot.send_message(message.chat.id, f'Param {param_name} was set, now send the prompt')
        return
    try:
        data = await botnav.await_coro_sending_action(message.chat.id, load_audio(botnav.bot, media), 'typing')
    except AudioError as exc:
        await botnav.bot.send_message(message.chat.id, str(exc))
        return
    message.state_data['replicate_params'][param_name] = make_audio_file(data)
    await botnav.bot.send_message(message.chat.id, f'Param {param_name} was set, now send the prompt')


async def replicate_choose_param(model_name_param_name: str, botnav: TeleBotNav, message: Message):
    model_name, param_name = model_name_param_name.split(':')
    user_id = botnav.get_user(message).id
    model = get_model_params(botnav, user_id, model_name)

    if not model:
        return

    if param_name not in model['available_params']:
        return

    param = model['available_params'][param_name]
    await botnav.bot.delete_message(user_id, message.message_id)

    if param['type'] == 'bool':
        text = "Please enter bool value 1 for True or 0 for False"

        botnav.set_next_handler(message, functools.partial(replicate_set_input_param, param_name))
        await botnav.bot.send_message(user_id, text)
        return


    if param['type'] == 'int':
        text = "Please enter integer value "
        if param.get('description'):
            text += f"({param['description']}) "
        if param.get('min'):
            text += f"greater than {param['min']} "
        if param.get('max'):
            text += f"less than {param['max']} "
        if param.get('default'):
            text += f"or leave empty for default value ({param['default']})"

        botnav.set_next_handler(message, functools.partial(replicate_set_input_param, param_name))
        await botnav.bot.send_message(user_id, text)
        return

    if param['type'] == 'float':
        text = "Please enter integer value "
        if param.get('description'):
            text += f"({param['description']}) "
        if param.get('min'):
            text += f"greater than {param['min']} "
        if param.get('max'):
            text += f"less than {param['max']} "
        if param.get('default'):
            text += f"or leave empty for default value ({param['default']})"

        botnav.set_next_handler(message, functools.partial(replicate_set_input_param, param_name))
        await botnav.bot.send_message(user_id, text)
        return

    if param['type'] == 'str':
        text = "Please enter string value "
        if param.get('description'):
            text += f"({param['description']}) "
        if param.get('default'):
            text += f"or leave empty for default value ({param['default']})"

        botnav.set_next_handler(message, functools.partial(replicate_set_input_param, param_name))
        await botnav.bot.send_message(user_id, text)
        return

    if param['type'] == 'photo':
        text = "Please send photo"
        if param.get('description'):
            text += f"({param['description']}) "

        botnav.set_next_handler(message, functools.partial(replicate_set_input_param, param_name))
        await botnav.bot.send_message(user_id, text)
        return

    if param['type'] == 'audio':
        botnav.set_next_handler(message, functools.partial(replicate_set_input_param, param_name))
        await botnav.bot.send_message(user_id, (
            f"Please send an audio file, a voice message or a direct link to mp3 or wav ({param['description']})"
        ))
        return

    if param['type'] == 'photo_list':
        text = "Please send photos"
        if param.get('description'):
            text += f"({param['description']}) "

        botnav.set_next_handler(message, functools.partial(replicate_set_input_param, param_name))
        await botnav.bot.send_message(user_id, text)
        return

    if param['type'] == 'select':
        text = "Please choose one of the following options "
        if param.get('description'):
            text += f"({param['description']}) "

        buttons = {
            str(x): functools.partial(replicate_set_select_param, param_name, x) for x in param['options']
        }

        await botnav.print_buttons(
            user_id,
            buttons,
            text=text,
            row_width=2,
        )


def replicate_get_params_buttons(model_name: str):
    model = REPLICATE_MODELS[model_name]
    buttons = {
        x: functools.partial(replicate_choose_param, f'{model_name}:{x}') for x in model['available_params'].keys()
    }

    return buttons


async def replicate_print_params_buttons(botnav: TeleBotNav, message: Message):
    model = REPLICATE_MODELS[message.state_data['replicate_model']]

    if model.get('available_params'):
        buttons = replicate_get_params_buttons(message.state_data['replicate_model'])

        await botnav.print_buttons(
            message.chat.id,
            buttons,
            text="If you want to set additional params use buttons:",
            row_width=2,
        )


async def replicate_choose_model(model_name: str, botnav: TeleBotNav, message: Message) -> None:
    user_id = botnav.get_user(message).id
    model = get_model_params(botnav, user_id, model_name)
    if not model:
        return

    default_params = copy(model.get('default_params', {}))

    message.state_data['replicate_model'] = model_name
    message.state_data['replicate_params'] = default_params

    await botnav.bot.send_message(user_id, "Model has been set to: " + model['description'])

    if model.get('available_params'):
        await replicate_print_params_buttons(botnav, message)

async def replicate_message_handler(botnav: TeleBotNav, message: Message) -> None:
    replicate_model_name = message.state_data.get('replicate_model', None)
    user_id = botnav.get_user(message).id

    replicate_model = get_model_params(botnav, user_id, replicate_model_name)

    if not replicate_model:
        return

    input_data = message.state_data.get('replicate_params', {})

    media = get_audio(message)
    if media and replicate_model['input_type'] != 'audio':
        for param_name, param in replicate_model.get('available_params', {}).items():
            if param['type'] == 'audio':
                await replicate_set_audio_param(param_name, botnav, message)
        return

    if media:
        try:
            data = await botnav.await_coro_sending_action(message.chat.id, load_audio(botnav.bot, media), 'typing')
        except AudioError as exc:
            await botnav.bot.send_message(message.chat.id, str(exc))
            return
        input_data[get_input_field(replicate_model)] = make_audio_file(data)
    elif message.content_type != replicate_model['input_type']:
        return

    if message.content_type == 'text':
        input_field = replicate_model.get('input_field', 'prompt')
        input_data[input_field] = message.text

    if message.content_type == 'photo':
        file_info = await botnav.bot.get_file(message.photo[-1].file_id)
        file_content = await botnav.bot.download_file(file_info.file_path)
        input_data[replicate_model.get('input_field', 'image')] = BytesIO(file_content)

    try:
        result = await media_runner.run_with_status(botnav, user_id, user_id, replicate_model_name, input_data)
        await media_runner.deliver(botnav, user_id, replicate_model_name, input_data, result)
    except MediaLimitError as exc:
        await botnav.bot.send_message(user_id, str(exc))
    except InputError as exc:
        await botnav.bot.send_message(user_id, f'{exc}. To reset the parameters choose the model again')
    except ModelError as exc:
        await botnav.bot.send_message(user_id, f"Model error occurred: {exc}")
    except Exception as exc:
        await botnav.bot.send_message(user_id, "Something went wrong, try again later")
        logger.exception(exc)
        message.state_data.clear()


async def start_replicate(botnav: TeleBotNav, message: Message) -> None:
    user_id = botnav.get_user(message).id
    await botnav.print_buttons(
        user_id,
        {
            x: functools.partial(replicate_choose_model, x) for x in REPLICATE_MODELS.keys() if get_model_params(botnav, user_id, x)
        },
        row_width=2,
        text='Choose model:'
    )

    botnav.wipe_commands(message, preserve=['start'])
    botnav.add_command(message, 'replicate_models', '🧰 Replicate models', start_replicate)
    await botnav.send_commands(message)
    botnav.set_default_handler(message, replicate_message_handler)
    botnav.clean_next_handler(message)
