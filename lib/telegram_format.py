"""Preparing markdown written by LLM for Telegram"""
import re
from typing import Callable


FENCE_RE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')
INLINE_CODE_RE = re.compile(r'(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)')
TAG_RE = re.compile(r'<(?=[a-zA-Z/!?])(?!(?:https?|mailto|tel):)')
ALLOWED_TAG_RE = re.compile(r'</?(?:u|sub|sup|details|summary)>|<details open>')
MAX_FENCE_LENGTH = 40
# Pictures of the bot itself. Ids are made by ConversationManager.cache_data, so it can't be an address
# The caption may have brackets, a title after the address is ignored
IMAGE_RE = re.compile(
    r'!\[((?:(?!\]\(|!\[)[^\n])*)\]\((?:image:|tg://photo\?id=)([0-9a-f]{32})(?:[ \t]+(?:"[^"\n]*"|\'[^\'\n]*\'))?[ \t]*\)'
)
UNFINISHED_IMAGE_RE = re.compile(
    r'!\[(?:[^\[\]\n]|\[[^\[\]\n]*\])*(?:\[[^\[\]\n]*)?(?:\](?:\([^)\n]*)?)?$'
)
MAX_INLINE_IMAGES = 20  # in one message, Telegram allows 50
_WEB_ADDRESS = r'https?://(?:[^\s()<>]|\([^\s()<>]*\))+'
WEB_IMAGE_RE = re.compile(
    r'!\[((?:(?!\]\(|!\[)[^\n])*)\]\(<?(' + _WEB_ADDRESS + r')>?(?:[ \t]+(?:"[^"\n]*"|\'[^\'\n]*\'))?[ \t]*\)'
)
# A line with nothing but a link to a picture
WEB_IMAGE_LINK_RE = re.compile(
    r'^\s*(?:(?:[-*+]|\d+[.)])\s+)?(?:\[([^\[\]\n]*)\]\((' + _WEB_ADDRESS + r')\)|<?(' + _WEB_ADDRESS + r')>?)\s*$'
)
IMAGE_FILE_RE = re.compile(r'\.(?:jpe?g|png|webp|gif)(?:[?#].*)?$', re.IGNORECASE)

RICH_OUTPUT_HINT = (
    'Your answer is shown in Telegram, which supports GitHub Flavored Markdown: headings, tables (up to 20 columns), '
    'task lists, code blocks with a language, quotes, footnotes, ==marked text==, formulas as $x^2$ or $$x^2$$ '
    '(not \\( \\) or \\[ \\]), and collapsible blocks: <details><summary>Title</summary>text</details>. '
    'Use this formatting only where it makes the answer clearer, short answers should stay plain. '
    'You can put a picture between paragraphs: write ![caption](image:IMAGE_ID) on a separate line, not inside of a '
    'sentence, a list or a table. Only an image_id from this conversation works. '
    'Pictures from the internet are not shown by their address: get an image_id for them with load_images if you have this '
    'tool. For a list with pictures, like movies with posters, make a short heading or paragraph for every item and put '
    'its picture right after it. '
    'Never send links instead of pictures the user asked for: if they can not be loaded, say so. '
    'Do not repeat pictures which are already sent to the user. Other HTML tags are not supported.'
)


def get_open_fence(text: str) -> str | None:
    """Return the opening line of the code block which is not closed in this text"""
    opened: str | None = None
    marker = ''
    for line in text.split('\n'):
        match = FENCE_RE.match(line)
        if not match:
            continue
        if opened is None:
            opened, marker = line.strip()[:MAX_FENCE_LENGTH], match.group(1)
        elif match.group(1)[0] == marker[0] and len(match.group(1)) >= len(marker) and not match.group(2).strip():
            opened = None
    return opened


def close_fence(text: str) -> str:
    opened = get_open_fence(text)
    if opened is None:
        return text
    marker = FENCE_RE.match(opened).group(1)
    return f'{text.rstrip()}\n{marker}'


def _get_cut_before_image(text: str, cut: int) -> int:
    """Markup of a picture, even if it is not finished yet, has to stay in one message"""
    start = text.rfind('![', 0, cut + 1)
    if start <= 0:
        return cut
    match = IMAGE_RE.match(text, start) or WEB_IMAGE_RE.match(text, start) or UNFINISHED_IMAGE_RE.match(text, start)
    # Code has no pictures, and a cut right after the opening line of a code block would make no progress
    if not match or match.end() <= cut or get_open_fence(text[:start]) is not None:
        return cut
    return start


def split_head(text: str, limit: int, max_lines: int | None = None) -> tuple[str, str]:
    """Cut the beginning which fits into one message, a code block is continued in the next one"""
    end = limit
    if max_lines is not None:
        lines = text.split('\n')
        if len(lines) > max_lines:
            end = min(limit, len('\n'.join(lines[:max_lines])))
    if len(text) <= end:
        return text, ''

    window = text[:end]
    cut = end
    # Not too close to the start: every cut has to make progress
    minimum = end // 2
    paragraph = window.rfind('\n\n')
    while paragraph > minimum and get_open_fence(window[:paragraph]) is not None:
        paragraph = window.rfind('\n\n', 0, paragraph)
    for position in (paragraph, window.rfind('\n'), window.rfind(' ')):
        if position > minimum:
            cut = position
            break
    cut = _get_cut_before_image(text, cut)

    head, tail = text[:cut], text[cut:]
    opened = get_open_fence(head)
    if opened is None:
        return head, tail.lstrip('\n')
    return close_fence(head), f'{opened}\n{tail.removeprefix(chr(10))}'


def split_text(text: str, limit: int) -> list[str]:
    parts: list[str] = []
    while text:
        head, text = split_head(text, limit)
        parts.append(head)
    return parts


def strip_images(text: str) -> str:
    """For messages which can't have pictures inside"""
    return IMAGE_RE.sub(lambda x: x.group(1), text)


def prepare_draft_images(text: str) -> str:
    """Files can't be uploaded to a draft"""
    return IMAGE_RE.sub(lambda x: f'🖼 {x.group(1)}'.strip(), UNFINISHED_IMAGE_RE.sub('', text))


def replace_web_images(text: str, get_id: Callable[[str], str | None], with_links: bool = False) -> str:
    """
    Models sometimes write an address of a picture instead of its id. Such pictures get ids here, the others are not
    changed. `with_links` also adds pictures after the lines which are only links to them
    """
    result: list[str] = []
    fence: str | None = None

    def replace(match: re.Match) -> str:
        image_id = get_id(match.group(2))
        return f'![{match.group(1)}](image:{image_id})' if image_id else match.group(0)

    for line in text.split('\n'):
        match = FENCE_RE.match(line)
        if fence is not None:
            if match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence) and not match.group(2).strip():
                fence = None
            result.append(line)
            continue
        if match:
            fence = match.group(1)
            result.append(line)
            continue

        prepared = ''
        position = 0
        for code in INLINE_CODE_RE.finditer(line):
            prepared += WEB_IMAGE_RE.sub(replace, line[position:code.start()]) + code.group(0)
            position = code.end()
        result.append(prepared + WEB_IMAGE_RE.sub(replace, line[position:]))

        link = WEB_IMAGE_LINK_RE.match(line) if with_links else None
        url = link and (link.group(2) or link.group(3))
        if url and IMAGE_FILE_RE.search(url):
            image_id = get_id(url)
            if image_id:
                result.extend(['', f'![{link.group(1) or ""}](image:{image_id})', ''])
    return '\n'.join(result)


def _sanitize_inline(text: str) -> str:
    # Telegram downloads images by itself, so an address made up by a deceived model could leak the conversation
    text = text.replace('![', '[')
    result = ''
    position = 0
    for match in TAG_RE.finditer(text):
        if not ALLOWED_TAG_RE.match(text, match.start()):
            result += text[position:match.start()] + '&lt;'
            position = match.end()
    return result + text[position:]


def prepare_rich_markdown(text: str) -> str:
    """Leave only markup which is safe and supported in rich messages, code is not changed"""
    return prepare_rich_message(text, lambda image_id: False)[0]


def prepare_rich_message(text: str, has_image: Callable[[str], bool]) -> tuple[str, list[str], list[str]]:
    """Also returns ids of the pictures to attach to the message, and of those which did not fit into it"""
    result: list[str] = []
    images: list[str] = []
    extra: list[str] = []
    delayed: list[str] = []  # pictures from the middle of a paragraph or a table, they are shown right after it
    fence: str | None = None

    def take_image(match: re.Match) -> list[str]:
        """Telegram accepts pictures only as separate blocks"""
        image_id = match.group(2)
        if image_id in images or image_id in extra or not has_image(image_id):
            return []
        if len(images) >= MAX_INLINE_IMAGES:
            extra.append(image_id)
            return []
        images.append(image_id)
        caption = ' '.join(re.sub(r'["\\<>]', ' ', match.group(1)).split())
        title = f' "{caption}"' if caption else ''
        return ['', f'![](tg://photo?id={image_id}{title})', '']

    for line in text.split('\n'):
        match = FENCE_RE.match(line)
        if fence is not None:
            if match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence) and not match.group(2).strip():
                fence = None
            result.append(line)
            continue
        if match or not line.strip():
            result.extend(delayed)
            delayed.clear()
        if match:
            fence = match.group(1)
            result.append(line)
            continue

        source = INLINE_CODE_RE.sub('`', line)
        found = [(x, take_image(x)) for x in IMAGE_RE.finditer(source)]
        if any(block for _, block in found):
            if not re.search(r'[\w|`]', IMAGE_RE.sub('', source)):
                # Nothing but pictures
                for image, block in found:
                    result.extend(block or [_sanitize_inline(image.group(1))])
                continue
            for _, block in found:
                delayed.extend(block)

        line = strip_images(line)
        prepared = ''
        position = 0
        for code in INLINE_CODE_RE.finditer(line):
            prepared += _sanitize_inline(line[position:code.start()]) + code.group(0)
            position = code.end()
        result.append(prepared + _sanitize_inline(line[position:]))
    result.extend(delayed)
    markdown = '\n'.join(result)
    return markdown.strip('\n') if images else markdown, images, extra
