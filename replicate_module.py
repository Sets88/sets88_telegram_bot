import os
import asyncio
import functools
import threading
from io import BytesIO
from copy import copy, deepcopy
from typing import Any
from urllib.parse import urlparse

from telebot.asyncio_helper import ApiTelegramException
from telebot.types import Message
from telebot.util import smart_split
import replicate
from replicate.helpers import FileOutput, transform_output
from replicate.exceptions import ModelError
import aiohttp
import httpx

from lib import public_files
from lib.audio import AudioError, get_audio, get_audio_format, is_audio_url, load_audio, make_audio_file
from lib.permissions import get_allowed_replicate_models
import config
from telebot_nav import TeleBotNav
from logger import logger


if config.REPLICATE_API_KEY:
    os.environ['REPLICATE_API_TOKEN'] = config.REPLICATE_API_KEY


STOPPABLE_POLL_INTERVAL = .2  # seconds, the user of a call is waiting
MAX_POLL_FAILURES = 10  # in a row
REQUEST_TIMEOUT = httpx.Timeout(30, connect=5)


def _limit_request(request: httpx.Request) -> None:
    """The library switches timeouts off when a prediction is created without waiting, a lost connection would hang forever"""
    timeout = request.extensions.get('timeout') or {}
    limits = REQUEST_TIMEOUT.as_dict()
    request.extensions['timeout'] = {key: limits[key] if timeout.get(key) is None else timeout[key] for key in limits}


# Only for blocking calls: the hook doesn't fit the async client
replicate_client = replicate.Client(event_hooks={'request': [_limit_request]})

GEMINI_VOICES = [
    'Achernar', 'Achird', 'Algenib', 'Algieba', 'Alnilam', 'Aoede', 'Autonoe', 'Callirrhoe', 'Charon', 'Despina',
    'Enceladus', 'Erinome', 'Fenrir', 'Gacrux', 'Iapetus', 'Kore', 'Laomedeia', 'Leda', 'Orus', 'Pulcherrima', 'Puck',
    'Rasalgethi', 'Sadachbia', 'Sadaltager', 'Schedar', 'Sulafat', 'Umbriel', 'Vindemiatrix', 'Zephyr', 'Zubenelgenubi'
]

# Speech models differ only in names and prices inside of a family. `study_params` make the speech slow and clear for
# learners, `language_param` is a field for the language: its name or its code, `call_params` give the sound for calls
# without compression, so it doesn't need ffmpeg
MINIMAX_SPEECH: dict[str, Any] = {
    'is_speech': True,
    'input_type': 'text',
    'input_field': 'text',
    'output_type': 'audio',
    'study_params': {'speed': 0.8, 'emotion': 'neutral'},
    'language_param': ('language_boost', 'name'),
    'call_params': {'audio_format': 'wav', 'sample_rate': 24000},
    'available_params': {
        'speed': {
            'type': 'float',
            'default': 1.0,
            'min': 0.5,
            'max': 2.0,
            'description': 'Speech speed multiplier'
        },
        'emotion': {
            'type': 'select',
            'options': ['neutral', 'happy', 'sad', 'angry'],
            'description': 'Emotion of the speech'
        }
    }
}

GEMINI_SPEECH: dict[str, Any] = {
    'is_speech': True,
    'input_type': 'text',
    'input_field': 'text',
    'output_type': 'audio',
    'study_params': {'style': 'speaking slowly and clearly'},
    'call_params': {'output_format': 'wav'},
    'fixed_params': {'output_format': 'mp3'},
    'available_params': {
        'style': {
            'type': 'str',
            'description': 'How to say it in a few words, like "whispered urgently", natural when omitted'
        },
        'voice': {
            'type': 'select',
            'options': GEMINI_VOICES,
            'default': 'Kore',
            'description': 'Voice'
        },
        'second_voice': {
            'type': 'select',
            'options': ['none', *GEMINI_VOICES],
            'description': 'Voice of the second speaker of a dialogue'
        }
    }
}

ELEVENLABS_SPEECH: dict[str, Any] = {
    'is_speech': True,
    'input_type': 'text',
    'output_type': 'audio',
    'study_params': {'speed': 0.8},
    'language_param': ('language_code', 'code'),
    'available_params': {
        'language_code': {
            'type': 'str',
            'default': 'en',
            'description': 'Two-letter code of the language of the text, like ru or el'
        },
        'voice': {
            'type': 'select',
            'options': [
                'Rachel', 'Drew', 'Clyde', 'Paul', 'Aria', 'Domi', 'Dave', 'Roger', 'Fin', 'Sarah', 'James', 'Jane',
                'Juniper', 'Arabella', 'Hope', 'Bradford', 'Reginald', 'Austin', 'Mark'
            ],
            'default': 'Rachel',
            'description': 'Voice'
        },
        'speed': {
            'type': 'float',
            'default': 1.0,
            'min': 0.7,
            'max': 1.2,
            'description': 'Speech speed multiplier'
        }
    }
}

# One registry for the menu, tools of the LLM and web apps. Models without `input_field` get the text as `prompt`
# and the photo as `image`, `fixed_params` are not shown to anyone, `rules` are checked before the paid run:
# the text is an error when the condition is true
REPLICATE_MODELS = {
    'image-upscale': {
        'description': 'P-Image-Upscale, increases resolution of a photo up to 8 times',
        'replicate_id': 'prunaai/p-image-upscale',
        'input_type': 'photo',
        'output_type': 'file',
        'fixed_params': {'upscale_mode': 'factor', 'output_format': 'jpg'},
        'available_params': {
            'factor': {
                'type': 'float',
                'default': 4,
                'min': 1,
                'max': 8,
                'description': 'Scale factor'
            },
            'enhance_details': {
                'type': 'bool',
                'description': 'Enhance details'
            },
            'enhance_realism': {
                'type': 'bool',
                'description': 'Enhance realism'
            }
        }
    },
    'restore-image': {
        'description': 'Use FLUX Kontext to restore, fix scratches and damage, and colorize old photos',
        'replicate_id': 'flux-kontext-apps/restore-image',
        'input_type': 'photo',
        'output_type': 'photo',
        'input_field': 'input_image',
    },
    'nano-banana-3': {
        'description': 'Google\'s image generation and editing with multi-image fusion, transparent backgrounds and up to 8K',
        'replicate_id': 'google/nano-banana-3',
        'input_field': 'prompt',
        'input_type': 'text',
        'output_type': 'photo',
        'available_params': {
            'image_input': {
                'type': 'photo_list',
                'description': 'Input images'
            },
            'aspect_ratio': {
                'type': 'select',
                'options': ['1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9'],
                'description': 'Aspect ratio'
            },
            'resolution': {
                'type': 'select',
                'options': ['1K', '2K', '4K', '8K'],
                'default': '1K',
                'description': 'Resolution, the bigger the more expensive'
            },
            'transparent_background': {
                'type': 'bool',
                'description': 'Transparent background, also removes the background of an input image'
            }
        }
    },
    'gpt-image-2': {
        'description': 'OpenAI\'s image generation and editing, precise with text and complex instructions',
        'replicate_id': 'openai/gpt-image-2',
        'input_type': 'text',
        'output_type': 'photo',
        'fixed_params': {'output_format': 'jpeg'},
        'available_params': {
            'input_images': {
                'type': 'photo_list',
                'description': 'Input images'
            },
            'quality': {
                'type': 'select',
                'options': ['low', 'medium', 'high'],
                'default': 'medium',
                'description': 'Quality, high is several times more expensive'
            },
            'aspect_ratio': {
                'type': 'select',
                'options': ['1:1', '3:2', '2:3', '4:3', '3:4', '16:9', '9:16', 'auto'],
                'description': 'Aspect ratio'
            }
        }
    },
    'qwen-image-edit': {
        'description': 'The latest Qwen-Image’s iteration with improved multi-image editing, single-image consistency, and native support for ControlNet',
        'replicate_id': 'qwen/qwen-image-edit-plus',
        'input_field': 'prompt',
        'input_type': 'text',
        'output_type': 'photo',
        'available_params': {
            'image': {
                'type': 'photo_list',
                'required': True,
                'description': 'Input images'
            }
        }
    },
    'flux-3.1-image': {
        'description': 'Image generation and editing from Black Forest Labs, up to 10 input images',
        'replicate_id': 'black-forest-labs/flux-3.1-image',
        'input_type': 'text',
        'output_type': 'photo',
        'fixed_params': {'output_format': 'jpg'},
        'available_params': {
            'images': {
                'type': 'photo_list',
                'description': 'Input images'
            },
            'mask': {
                'type': 'photo',
                'description': 'Black-and-white mask for the first input image, white areas may change'
            },
            'mode': {
                'type': 'select',
                'options': ['quality', 'fast'],
                'default': 'quality',
                'description': 'Fast is two times cheaper'
            },
            'resolution': {
                'type': 'select',
                'options': ['1MP', '2MP', '4MP', '8MP'],
                'default': '1MP',
                'description': 'Resolution, the bigger the more expensive'
            },
            'aspect_ratio': {
                'type': 'select',
                'options': ['auto', '1:1', '3:2', '2:3', '4:3', '3:4', '16:9', '9:16', '21:9', '9:21'],
                'description': 'Aspect ratio'
            },
            'safety_tolerance': {
                'type': 'int',
                'default': 4,
                'min': 0,
                'max': 4,
                'description': 'Safety tolerance, 0 is most strict and 4 is most permissive'
            }
        }
    },
    'seedream-4.5': {
        'description': 'Unified text-to-image generation and precise single-sentence editing at up to 4K',
        'replicate_id': 'bytedance/seedream-4.5',
        'input_field': 'prompt',
        'input_type': 'text',
        'output_type': 'photo',
        'available_params': {
            'image_input': {
                'type': 'photo_list',
                'description': 'Input images'
            }
        }
    },
    'seedream-5-lite': {
        'description': 'Seedream 5.0 lite: image generation with built-in reasoning, example-based editing, and deep domain knowledge',
        'replicate_id': 'bytedance/seedream-5-lite',
        'input_field': 'prompt',
        'input_type': 'text',
        'output_type': 'photo',
        'available_params': {
            'image_input': {
                'type': 'photo_list',
                'description': 'Input images'
            },
            'output_format': {
                'type': 'select',
                'options': ['png', 'jpeg'],
                'default': 'jpeg',
                'description': 'Output image format'
            }
        }
    },
    'veo-3.1': {
        'description': 'New and improved version of Veo 3, with higher-fidelity video, context-aware audio, reference image and last frame support',
        'replicate_id': 'google/veo-3.1',
        'expensive': True,
        'input_type': 'text',
        'input_field': 'prompt',
        'output_type': 'video',
        'rules': [
            (lambda x: x.get('last_frame') and not x.get('image'), 'last_frame needs the first frame in image'),
            (lambda x: x.get('last_frame') and x.get('reference_images'),
             'last_frame can not be combined with reference_images'),
            (lambda x: x.get('reference_images') and x['duration'] != 8, 'reference_images need duration 8'),
        ],
        'available_params': {
            'image': {
                'type': 'photo',
                'description': 'First frame'
            },
            'last_frame': {
                'type': 'photo',
                'description': 'Last frame, needs the first one in image'
            },
            'reference_images': {
                'type': 'photo_list',
                'description': '1-3 images of subjects to keep, only with 8 seconds and without last_frame'
            },
            'duration': {
                'type': 'select',
                'options': [4, 6, 8],
                'default': 8,
                'description': 'Duration of the video in seconds'
            }
        }
    },
    'veo-3.1-fast': {
        'description': 'New and improved version of Veo 3 Fast, with higher-fidelity video, context-aware audio and last frame support',
        'replicate_id': 'google/veo-3.1-fast',
        'input_type': 'text',
        'input_field': 'prompt',
        'output_type': 'video',
        'rules': [
            (lambda x: x.get('last_frame') and not x.get('image'), 'last_frame needs the first frame in image'),
        ],
        'available_params': {
            'image': {
                'type': 'photo',
                'description': 'First frame'
            },
            'last_frame': {
                'type': 'photo',
                'description': 'Last frame, needs the first one in image'
            },
            'duration': {
                'type': 'select',
                'options': [4, 6, 8],
                'default': 8,
                'description': 'Duration of the video in seconds'
            }
        }
    },
    'seedance-2.6-flash': {
        'description': 'ByteDance\'s video with sound, up to 30 seconds, from a text, the first frame or reference images',
        'replicate_id': 'bytedance/seedance-2.6-flash',
        'input_type': 'text',
        'output_type': 'video',
        'rules': [
            (lambda x: x.get('last_frame_image') and not x.get('image'),
             'last_frame_image needs the first frame in image'),
            (lambda x: x.get('image') and x.get('reference_images'), 'image can not be combined with reference_images'),
            (lambda x: x.get('image') and x['aspect_ratio'] != 'adaptive', 'aspect_ratio has to be adaptive with image'),
        ],
        'available_params': {
            'image': {
                'type': 'photo',
                'description': 'First frame, can not be combined with reference_images'
            },
            'last_frame_image': {
                'type': 'photo',
                'description': 'Last frame, needs the first one in image'
            },
            'reference_images': {
                'type': 'photo_list',
                'description': 'Images of characters or style, the prompt mentions them as [Image1], [Image2]'
            },
            'duration': {
                'type': 'int',
                'default': 5,
                'min': 1,
                'max': 30,
                'description': 'Duration of the video in seconds'
            },
            'resolution': {
                'type': 'select',
                'options': ['720p', '1080p'],
                'default': '720p',
                'description': 'Resolution, 1080p is two times more expensive'
            },
            'aspect_ratio': {
                'type': 'select',
                'options': ['adaptive', '16:9', '4:3', '1:1', '3:4', '9:16', '21:9'],
                'default': 'adaptive',
                'description': 'Aspect ratio, has to be adaptive with the first frame'
            }
        }
    },
    'gemini-omni-1.2-flash': {
        'description': 'Google\'s inexpensive video, up to 15 seconds, from a text, the first frame or reference images',
        'replicate_id': 'google/gemini-omni-1.2-flash',
        'input_type': 'text',
        'output_type': 'video',
        'rules': [
            (lambda x: x.get('last_frame') and not x.get('image'), 'last_frame needs the first frame in image'),
            (lambda x: x.get('image') and x.get('reference_images'), 'image can not be combined with reference_images'),
            (lambda x: x.get('last_frame') and x['duration'] > 10, 'duration can be up to 10 with last_frame'),
        ],
        'available_params': {
            'image': {
                'type': 'photo',
                'description': 'First frame'
            },
            'last_frame': {
                'type': 'photo',
                'description': 'Last frame, needs the first one in image'
            },
            'reference_images': {
                'type': 'photo_list',
                'description': 'Up to 6 images of characters, products or styles, can not be combined with frames'
            },
            'duration': {
                'type': 'int',
                'default': 8,
                'min': 3,
                'max': 15,
                'description': 'Duration of the video in seconds'
            },
            'resolution': {
                'type': 'select',
                'options': ['360p', '720p', '1080p', '4k'],
                'default': '720p',
                'description': 'Resolution, the bigger the more expensive'
            },
            'aspect_ratio': {
                'type': 'select',
                'options': ['16:9', '9:16'],
                'default': '16:9',
                'description': 'Aspect ratio'
            }
        }
    },
    'lyria-4': {
        'description': 'Google\'s music by a description, the prompt can include lyrics and tags like [Verse] and [Chorus]',
        'replicate_id': 'google/lyria-4',
        'is_music': True,
        'input_type': 'text',
        'output_type': 'audio',
        'fixed_params': {'output_format': 'mp3'},
        'available_params': {
            'audio': {
                'type': 'audio',
                'description': 'Instrumental melody without any voice to build the song around or to take the style from'
            }
        }
    },
    'elevenlabs-music': {
        'description': 'ElevenLabs music of an exact length, good for jingles and background',
        'replicate_id': 'elevenlabs/music',
        'is_music': True,
        'input_type': 'text',
        'output_type': 'audio',
        'available_params': {
            'music_length_ms': {
                'type': 'int',
                'default': 30000,
                'min': 5000,
                'max': 300000,
                'description': 'Length in milliseconds, 30000 is half a minute, the price depends on it'
            },
            'force_instrumental': {
                'type': 'bool',
                'default': True,
                'description': 'Without vocals'
            }
        }
    },
    'music-2.6': {
        'description': 'MiniMax songs with own or generated lyrics, the prompt describes the style',
        'replicate_id': 'minimax/music-2.6',
        'is_music': True,
        'input_type': 'text',
        'output_type': 'audio',
        'derived_params': lambda x: {'lyrics_optimizer': not x.get('lyrics') and not x.get('is_instrumental')},
        'available_params': {
            'lyrics': {
                'type': 'str',
                'description': 'Lyrics up to 3500 characters with tags like [Verse], [Chorus], [Bridge], '
                    'written by the model itself when omitted'
            },
            'is_instrumental': {
                'type': 'bool',
                'description': 'Without vocals'
            }
        }
    },
    'music-cover': {
        'description': 'MiniMax cover: the same melody of a song with vocals in another style, the prompt describes the style',
        'replicate_id': 'minimax/music-cover',
        'input_type': 'text',
        'output_type': 'audio',
        'available_params': {
            'audio_url': {
                'type': 'audio',
                'required': True,
                'public_url': True,
                'description': 'The original song'
            },
            'lyrics': {
                'type': 'str',
                'description': 'New lyrics, the original ones are used when omitted'
            }
        }
    },
    'speech-2.8-turbo': {
        'description': 'MiniMax speech in 40+ languages, fast',
        'replicate_id': 'minimax/speech-2.8-turbo',
        **MINIMAX_SPEECH
    },
    'speech-2.8-hd': {
        'description': 'MiniMax speech in 40+ languages, the same as turbo with a better sound, costs more',
        'replicate_id': 'minimax/speech-2.8-hd',
        **MINIMAX_SPEECH
    },
    'gemini-3.8-flash-tts': {
        'description': 'Google\'s most expressive speech in 130 languages. The text can include tags like <laugh>, <sigh>, '
            '<short pause>. For a dialogue set second_voice and write every line as "Name: words"',
        'replicate_id': 'google/gemini-3.8-flash-tts',
        **GEMINI_SPEECH
    },
    'gemini-3.8-flash-lite-tts': {
        'description': 'Cheaper version of gemini-3.8-flash-tts with the same input, 101 languages',
        'replicate_id': 'google/gemini-3.8-flash-lite-tts',
        **GEMINI_SPEECH
    },
    'elevenlabs-v3': {
        'description': 'ElevenLabs expressive speech in 70+ languages. The text can include tags like [excited], [whispers], [sighs]',
        'replicate_id': 'elevenlabs/v3',
        **ELEVENLABS_SPEECH
    },
    'elevenlabs-flash-v2.5': {
        'description': 'ElevenLabs fast speech in 32 languages, half the price of elevenlabs-v3',
        'replicate_id': 'elevenlabs/flash-v2.5',
        **ELEVENLABS_SPEECH
    },
    # Models of OpenAI are not here: their key on Replicate is invalid, every recognition fails
    'scribe-v2': {
        'description': 'ElevenLabs speech recognition: a text of an audio file, 90+ languages',
        'replicate_id': 'elevenlabs/scribe-v2',
        'is_transcription': True,
        'input_type': 'audio',
        'input_field': 'audio',
        'output_type': 'text',
        'language_field': 'language_code',
        'fixed_params': {'tag_audio_events': False},
        'available_params': {
            'language_code': {
                'type': 'str',
                'description': 'Two-letter code of the language of the audio, like ru or el, it is detected when omitted'
            }
        }
    }
}


class InputError(ValueError):
    """Input is wrong, the text is shown to the user or to LLM"""


def accepts_audio(user_id: int) -> bool:
    return any(
        param['type'] == 'audio'
        for name in get_allowed_replicate_models(user_id)
        for param in REPLICATE_MODELS[name].get('available_params', {}).values()
    )


def check_input(model: dict[str, Any], full_params: dict[str, Any]) -> None:
    for param_name, param in model.get('available_params', {}).items():
        if param.get('required') and not full_params.get(param_name):
            raise InputError(f'{param_name} is required ({param["description"]})')
    for is_wrong, text in model.get('rules', []):
        if is_wrong(full_params):
            raise InputError(text)


def build_full_params(model: dict[str, Any], input_data: dict[str, Any]) -> dict[str, Any]:
    result_params = deepcopy(input_data)

    for param_name, param_info in model.get('available_params', {}).items():
        if param_name not in result_params and 'default' in param_info:
            result_params[param_name] = param_info.get('default', None)

    for param_name, value in model.get('fixed_params', {}).items():
        result_params.setdefault(param_name, value)

    if 'derived_params' in model:
        for param_name, value in model['derived_params'](result_params).items():
            result_params.setdefault(param_name, value)

    return result_params


def get_input_field(model: dict[str, Any]) -> str:
    return model.get('input_field') or ('image' if model['input_type'] == 'photo' else 'prompt')


def get_images_field(model_name: str) -> str | None:
    """Parameter with a list of images to edit"""
    for param_name, param in REPLICATE_MODELS[model_name].get('available_params', {}).items():
        if param['type'] == 'photo_list':
            return param_name
    return None


def get_drawing_models(user_id: int) -> list[str]:
    """Models which make a picture from a text and are available to the user"""
    return [
        name for name in get_allowed_replicate_models(user_id)
        if REPLICATE_MODELS[name]['output_type'] == 'photo' and REPLICATE_MODELS[name]['input_type'] == 'text'
    ]


def get_video_models(user_id: int) -> list[str]:
    """Models which make a video and are available to the user"""
    return [x for x in get_allowed_replicate_models(user_id) if REPLICATE_MODELS[x]['output_type'] == 'video']


def get_music_models(user_id: int) -> list[str]:
    """Models which make music from a text, without speech and covers"""
    return [x for x in get_allowed_replicate_models(user_id) if REPLICATE_MODELS[x].get('is_music')]


def choose_model(preferred: str | None, available: list[str]) -> str | None:
    """The preferred model may be not allowed, an expensive one replaces it only when there is nothing else"""
    if preferred in available:
        return preferred
    return min(available, key=lambda x: REPLICATE_MODELS.get(x, {}).get('expensive', False), default=None)


def describe_model(model_name: str, model: dict[str, Any], is_short: bool = False) -> str:
    """One line about the model for LLM, the short one is without its input"""
    output = 'image file' if model['output_type'] == 'file' else model['output_type']
    text = f'- {model_name} -> {output}. {model["description"]}'
    if is_short:
        return text
    main_type = {'photo': 'image_id, ', 'audio': 'audio_id or a direct public link to mp3 or wav, '}.get(model['input_type'], '')
    params = [f'{get_input_field(model)} ({main_type}required)']
    for param_name, param in model.get('available_params', {}).items():
        details = {
            'photo': 'image_id', 'photo_list': 'list of image_id', 'audio': 'audio_id or a direct public link to mp3 or wav', 'bool': 'true/false',
            'str': 'string',
            'select': '|'.join(str(x) for x in param.get('options', []))
        }.get(param['type'], param['type'])
        if 'min' in param and 'max' in param:
            details += f' {param["min"]}-{param["max"]}'
        if param.get('required'):
            details += ', required'
        if 'default' in param:
            details += f', default {param["default"]}'
        params.append(f'{param_name} ({details}; {param.get("description", "")})')
    return f'{text}. Input: {", ".join(params)}'


def get_model_params(telebot_nav: TeleBotNav, user_id: int, model_name: str) -> dict[str, Any]:
    if model_name not in get_allowed_replicate_models(user_id):
        return {}
    return REPLICATE_MODELS[model_name]


def _cancel(prediction: Any) -> None:
    try:
        prediction.cancel()
    except Exception as exc:
        logger.warning(f'Failed to cancel a prediction: {type(exc).__name__}: {exc}')


def _wait_or_cancel(prediction: Any, stop: threading.Event) -> None:
    failures = 0
    while prediction.status in ('starting', 'processing'):
        if stop.wait(STOPPABLE_POLL_INTERVAL):
            _cancel(prediction)
            raise TimeoutError('the prediction is not needed anymore')
        try:
            prediction.reload()
            failures = 0
        except Exception as exc:
            # The prediction goes on and is paid for, whatever happens to the connection
            failures += 1
            logger.warning(f'Failed to check a prediction: {type(exc).__name__}: {exc}')
            if failures >= MAX_POLL_FAILURES:
                _cancel(prediction)
                raise


def replicate_execute(replicate_id: str, input_data: dict, stop: threading.Event | None = None):
    """Blocks. The prediction is cancelled when `stop` is set, versions of models (with a colon) don't support it"""
    logger.info(input_data)
    if ':' in replicate_id:
        return replicate.run(replicate_id, input=input_data)
    # replicate.run returns the output of a model which is still working
    client = replicate_client
    prediction = client.models.predictions.create(replicate_id, input=input_data, wait=stop is None)
    if stop:
        # It is created without waiting: there is nothing to cancel until its id is known
        _wait_or_cancel(prediction, stop)
    else:
        prediction.wait()
    if prediction.status == 'failed':
        raise ModelError(prediction)
    if prediction.status != 'succeeded':
        raise RuntimeError(f'{replicate_id}: the prediction is {prediction.status}')
    output = transform_output(prediction.output, client)
    # Recognition gives also the time of every word
    return output['text'] if isinstance(output, dict) and 'text' in output else output


async def send_result(botnav: TeleBotNav, user_id: int, output_type: str, item: Any) -> None:
    """The result is already paid for, so the user gets at least a link to it"""
    url = item.url if isinstance(item, FileOutput) else str(item)
    is_link = url.startswith('http')

    try:
        # Telegram downloads small files by itself, other types are sent this way only as gif, pdf and zip
        if output_type in ('photo', 'video') and is_link:
            send = botnav.bot.send_photo if output_type == 'photo' else botnav.bot.send_video
            try:
                await botnav.await_coro_sending_action(user_id, send(user_id, url), f'upload_{output_type}')
                return
            except ApiTelegramException as exc:
                logger.warning(f'Telegram did not accept the link to the result: {exc.description}')

        if is_link:
            file = await botnav.await_coro_sending_action(user_id, download_file(url), 'upload_document')
        else:
            file = BytesIO(await asyncio.to_thread(item.read))
            file.name = getattr(item, 'name', 'result')

        send = {'video': botnav.bot.send_video, 'audio': botnav.bot.send_audio}.get(output_type, botnav.bot.send_document)
        await botnav.await_coro_sending_action(user_id, send(user_id, file, timeout=300), 'upload_document')
    except Exception as exc:
        if not is_link:
            raise
        logger.exception(exc)
        await botnav.bot.send_message(user_id, f'The result is ready, but it could not be sent. Download it soon: {url}')


async def replicate_execute_and_send(
    botnav: TeleBotNav, user_id: int, model_name: str, input_data: dict[str, Any], send: bool = True
) -> Any:
    """Texts are sent anyway"""
    replicate_model = get_model_params(botnav, user_id, model_name)

    if not replicate_model:
        raise ValueError(f'Unknown model {model_name}')

    request_input_data = build_full_params(replicate_model, input_data)
    check_input(replicate_model, request_input_data)
    output_type = replicate_model['output_type']

    links: list[str] = []
    for param_name, param in replicate_model.get('available_params', {}).items():
        file = request_input_data.get(param_name)
        if param.get('public_url') and isinstance(file, BytesIO):
            if not public_files.is_available():
                raise InputError('The bot has no public address to pass the file, use a direct link to mp3 or wav instead')
            data = file.getvalue()
            request_input_data[param_name] = public_files.publish(data, get_audio_format(data) or 'mp3')
            links.append(request_input_data[param_name])

    try:
        result = await botnav.await_coro_sending_action(
            user_id,
            asyncio.to_thread(replicate_execute, replicate_model['replicate_id'], request_input_data),
            get_await_action_type(replicate_model)
        )
    finally:
        for link in links:
            public_files.unpublish(link)

    if output_type != 'text':
        if not send:
            return result
        if output_type == 'photo' and request_input_data.get('transparent_background'):
            output_type = 'file'  # photos in Telegram have no transparency
        for item in result if isinstance(result, list) else [result]:
            await send_result(botnav, user_id, output_type, item)
        return result

    text = ''.join(result or []).strip()
    for part in smart_split(text or 'The model returned no text'):
        await botnav.bot.send_message(user_id, part)
    return text


async def replicate_set_select_param(param_name: str, value: str, botnav: TeleBotNav, message: Message):
    await botnav.bot.delete_message(message.chat.id, message.message_id)
    message.state_data['replicate_params'][param_name] = value
    await botnav.bot.send_message(message.chat.id, f"Param {param_name} was set to: {value}")
    await replicate_print_params_buttons(botnav, message)


async def replicate_set_input_param(param_name: str, botnav: TeleBotNav, message: Message):
    param = REPLICATE_MODELS[message.state_data['replicate_model']]['available_params'][param_name]
    value = message.text

    if param['type'] == 'int':
        value = int(value)

    if param['type'] == 'float':
        value = float(value)

    if param['type'] == 'bool':
        value = bool(int(value))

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


async def download_file(url: str):
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            if resp.status != 200:
                raise Exception('Could not download file')

            file = BytesIO(await resp.read())
            file.name = os.path.basename(urlparse(url).path)
            return file


def get_await_action_type(model):
    if model['output_type'] == 'photo':
        return 'upload_photo'
    if model['output_type'] == 'text':
        return 'typing'
    if model['output_type'] == 'file':
        return 'upload_document'
    if model['output_type'] == 'video':
        return 'upload_video'
    if model['output_type'] == 'audio':
        return 'upload_voice'
    return 'typing'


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
        await replicate_execute_and_send(botnav, user_id, replicate_model_name, input_data)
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
