"""Registry of the models of Replicate: what they accept, what they return and to whom they are allowed

One registry for the menu, tools of the LLM and web apps. They are run by lib/media_runner.py
"""
from copy import deepcopy
from typing import Any

from lib.permissions import get_permission, is_replicate_available


def get_allowed_replicate_models(user_id: int) -> list[str]:
    if not is_replicate_available(user_id):
        return []
    if get_permission(user_id, 'is_admin'):
        return list(REPLICATE_MODELS)
    exclude = get_permission(user_id, 'exclude_replicate_models') or []
    return [m for m in REPLICATE_MODELS if m not in exclude]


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


def convert_param(name: str, param: dict[str, Any], value: Any) -> Any:
    """Plain values come as texts from the menu, LLM and web apps. Files are not touched"""
    ptype = param['type']
    if ptype == 'select':
        for option in param['options']:
            if str(option) == str(value):
                return option
        raise InputError(f'{name} has to be one of: {", ".join(str(x) for x in param["options"])}')

    if ptype == 'bool':
        text = str(value).strip().lower()
        if text not in ('true', 'false', '1', '0'):
            raise InputError(f'{name} has to be true or false')
        return text in ('true', '1')

    if ptype in ('int', 'float'):
        try:
            value = int(value) if ptype == 'int' else float(value)
        except (TypeError, ValueError, OverflowError):
            raise InputError(f'{name} has to be a number') from None
        # Also False for nan
        if not param.get('min', value) <= value <= param.get('max', value):
            raise InputError(f'{name} has to be from {param["min"]} to {param["max"]}')
        return value

    return str(value) if ptype == 'str' else value


def prepare_input(model: dict[str, Any], input_data: dict[str, Any]) -> dict[str, Any]:
    """Everything what the model needs, checked before the paid run"""
    params = model.get('available_params', {})
    data = {
        key: convert_param(key, params[key], value) if key in params else value
        for key, value in input_data.items() if value is not None
    }
    data = build_full_params(model, data)
    main_field = get_input_field(model)
    if not data.get(main_field):
        raise InputError(f'{main_field} is required')
    check_input(model, data)
    return data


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


def get_media_kind(model: dict[str, Any]) -> str:
    """Limits are different for every kind"""
    if model.get('is_speech') or model['output_type'] == 'text':
        return 'speech'
    return {'video': 'video', 'audio': 'music'}.get(model['output_type'], 'image')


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
