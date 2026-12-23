"""Preparing markdown written by LLM for Telegram"""
import re


FENCE_RE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')
INLINE_CODE_RE = re.compile(r'(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)')
TAG_RE = re.compile(r'<(?=[a-zA-Z/!?])(?!(?:https?|mailto|tel):)')
ALLOWED_TAG_RE = re.compile(r'</?(?:u|sub|sup|details|summary)>|<details open>')
MAX_FENCE_LENGTH = 40

RICH_OUTPUT_HINT = (
    'Your answer is shown in Telegram, which supports GitHub Flavored Markdown: headings, tables (up to 20 columns), '
    'task lists, code blocks with a language, quotes, footnotes, ==marked text==, formulas as $x^2$ or $$x^2$$ '
    '(not \\( \\) or \\[ \\]), and collapsible blocks: <details><summary>Title</summary>text</details>. '
    'Use this formatting only where it makes the answer clearer, short answers should stay plain. '
    'Images and other HTML tags are not supported.'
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
    result: list[str] = []
    fence: str | None = None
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
            prepared += _sanitize_inline(line[position:code.start()]) + code.group(0)
            position = code.end()
        result.append(prepared + _sanitize_inline(line[position:]))
    return '\n'.join(result)
