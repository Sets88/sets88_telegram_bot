"""
Data which single page applications keep in HTML for their scripts.

Nothing is executed: only JSON is read, so a state written as JavaScript code (like in Nuxt 2) is skipped.
"""
import json
import re
from typing import Any, Iterator

from bs4 import Tag


MAX_DEPTH = 80
MAX_NODES = 50_000  # one value of Nuxt may be mentioned many times
MAX_FAILURES = 100  # in one script, every failure of the decoder reads the script from its beginning

# window.__INITIAL_STATE__ = {...}, window["__APOLLO_STATE__"] = JSON.parse("...")
STATE_RE = re.compile(
    r'(?:window|self|globalThis)\s*(?:\.\s*|\[\s*["\'])(?:__\w+|\w*(?:state|data|props))(?:["\']\s*\])?\s*=\s*'
    r'(JSON\.parse\(\s*)?(?=["\'{\[])', re.IGNORECASE
)
SINGLE_QUOTED_RE = re.compile(r"'((?:[^'\\]|\\.)*)'", re.DOTALL)
JS_ESCAPE_RE = re.compile(r'\\x([0-9a-fA-F]{2})|\\(.)|"', re.DOTALL)
FLIGHT_PUSH_RE = re.compile(r'self\.__next_f\.push\(\s*(?=\[)')
FLIGHT_ROW_RE = re.compile(rb'([0-9a-f]*):(?:T([0-9a-f]+),)?')
ASSET_RE = re.compile(r'\.(?:m?js|css|woff2?|map)(?:\?|\Z)')
SPACE_RE = re.compile(r'\s')
# Only the look of the page
STYLE_PROPS = {'className', 'class', 'style', 'key', 'ref', 'parallelRouterKey', 'segmentPath', 'buildId', 'assetPrefix'}

_decoder = json.JSONDecoder()
Budget = list[int]  # how many values may be still visited


def _decode(text: str, position: int = 0) -> Any:
    """JSON at this place, the rest is ignored. None if it is something else"""
    try:
        return _decoder.raw_decode(text, position)[0]
    except (ValueError, RecursionError):
        return None


def _read_js_string(text: str, position: int) -> str | None:
    if text[position] == '"':
        value = _decode(text, position)
        return value if isinstance(value, str) else None
    match = SINGLE_QUOTED_RE.match(text, position)
    if not match:
        return None

    def convert(escape: re.Match) -> str:
        if escape.group(1):
            return f'\\u00{escape.group(1)}'
        if escape.group(2):
            return "'" if escape.group(2) == "'" else escape.group(0)
        return '\\"'

    value = _decode('"' + JS_ESCAPE_RE.sub(convert, match.group(1)) + '"')
    return value if isinstance(value, str) else None


def _find_states(script: str) -> Iterator[Any]:
    failures = 0
    for match in STATE_RE.finditer(script):
        position = match.end()
        if script[position] in '"\'':
            # Without JSON.parse it may be a JSON too, the page parses it later
            text = _read_js_string(script, position)
            value = _decode(text) if text else None
        else:
            value = _decode(script, position)
        if isinstance(value, (dict, list)):
            yield value
        else:
            failures += 1
            if failures >= MAX_FAILURES:
                return


def _clean_flight(value: Any, depth: int = 0) -> Any:
    """React elements become their properties, references to other rows are dropped"""
    if depth > MAX_DEPTH:
        return None
    if isinstance(value, str):
        if value.startswith('$$'):
            return value[1:]
        if value.startswith('$D'):
            return value[2:]
        return None if value.startswith('$') else value
    if isinstance(value, list):
        if len(value) >= 4 and value[0] == '$' and isinstance(value[3], dict):
            props = {key: x for key, x in value[3].items() if key not in STYLE_PROPS}
            if set(props) == {'children'}:
                return _clean_flight(props['children'], depth + 1)
            return _clean_flight(props, depth + 1)
        return [_clean_flight(x, depth + 1) for x in value]
    if isinstance(value, dict):
        return {key: _clean_flight(x, depth + 1) for key, x in value.items()}
    return value


def _read_flight(chunks: list[str]) -> Iterator[Any]:
    """Next.js with App Router: rows "id:JSON", or "id:T<length in bytes>,text" which may have line breaks"""
    data = ''.join(chunks).encode('utf-8', 'replace')
    position = 0
    while position < len(data):
        match = FLIGHT_ROW_RE.match(data, position)
        if match and match.group(2):
            end = match.end() + int(match.group(2), 16)
            yield data[match.end():end].decode('utf-8', 'replace')
            position = end
            continue
        end = data.find(b'\n', position)
        end = len(data) if end < 0 else end
        # Others are names of scripts (I), styles (HL) and errors (E)
        if match and data[match.end():match.end() + 1] in (b'[', b'{', b'"'):
            yield _clean_flight(_decode(data[match.end():end].decode('utf-8', 'replace')))
        position = end + 1


def _read_nuxt(values: Any) -> Any:
    """Nuxt 3 keeps a flat list: objects and lists have indexes of their values instead of the values"""
    if not isinstance(values, list) or not values:
        return values
    budget = [MAX_NODES]

    def read(index: Any, parents: tuple[int, ...]) -> Any:
        budget[0] -= 1
        if (
            not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(values)
            or index in parents or len(parents) > MAX_DEPTH or budget[0] < 0
        ):
            return None
        value = values[index]
        parents += (index,)
        if isinstance(value, dict):
            return {key: read(x, parents) for key, x in value.items()}
        if not isinstance(value, list):
            return value
        if not value or not isinstance(value[0], str):
            return [read(x, parents) for x in value]
        kind, *arguments = value
        if kind == 'Set':
            return [read(x, parents) for x in arguments]
        if kind == 'Map':
            return [[read(x, parents) for x in arguments[i:i + 2]] for i in range(0, len(arguments), 2)]
        if kind == 'null':  # an object without a prototype
            return {str(key): read(x, parents) for key, x in zip(arguments[::2], arguments[1::2])}
        if arguments and isinstance(arguments[0], int):
            return read(arguments[0], parents)  # Reactive, Ref and others
        return arguments[0] if arguments else None

    return read(0, ())


def _is_asset(value: str) -> bool:
    """
    An address of a script, a style or a font. One expression for all of it takes quadratic time on a string made on
    purpose, and nothing else in the bot works meanwhile
    """
    return ASSET_RE.search(value, 1) is not None and not SPACE_RE.search(value)


def _compact(value: Any, budget: Budget, depth: int = 0) -> Any:
    """Without empty values, embedded files and addresses of scripts: the place is limited"""
    budget[0] -= 1
    if depth > MAX_DEPTH or budget[0] < 0:
        return None
    if isinstance(value, str):
        value = value.strip()
        is_file = _is_asset(value) or value.startswith('data:') and ';base64,' in value[:100]
        return None if is_file else value
    if isinstance(value, (dict, list)):
        pairs = value.items() if isinstance(value, dict) else enumerate(value)
        kept = {}
        for key, item in pairs:
            item = _compact(item, budget, depth + 1)
            if item is not None and item not in ('', [], {}):
                kept[key] = item
        if isinstance(value, dict):
            return kept
        # Wrappers of React
        return next(iter(kept.values())) if len(kept) == 1 and len(value) > 1 else list(kept.values())
    return value


def get_embedded_data(scripts: list[Tag], limit: int) -> str:
    """The most useful data is the first, every line is a separate JSON"""
    linked: list[Any] = []  # made for search engines, so it is about the content
    states: list[Any] = []
    flight: list[str] = []
    for script in scripts:
        text = script.string or ''
        kind = str(script.get('type') or '').lower()
        if kind == 'application/ld+json':
            linked.append(_decode(text.strip()))
        elif kind == 'application/json':
            value = _decode(text.strip())
            is_nuxt = script.get('id') == '__NUXT_DATA__' or script.has_attr('data-nuxt-data')
            states.append(_read_nuxt(value) if is_nuxt else value)
        elif not kind or 'javascript' in kind or kind == 'module':
            failures = 0
            for match in FLIGHT_PUSH_RE.finditer(text):
                chunk = _decode(text, match.end())
                if isinstance(chunk, list) and len(chunk) == 2 and chunk[0] == 1 and isinstance(chunk[1], str):
                    flight.append(chunk[1])
                elif chunk is None:
                    failures += 1
                    if failures >= MAX_FAILURES:
                        break
            states.extend(_find_states(text))

    lines: dict[str, None] = {}  # without repetitions
    budget = [MAX_NODES * 4]
    for value in [*linked, *states, *_read_flight(flight)]:
        value = _compact(value, budget)
        if value is not None and value not in ('', [], {}):
            lines[json.dumps(value, ensure_ascii=False, separators=(',', ':'))] = None
    result = '\n'.join(lines)
    return result if len(result) <= limit else result[:limit] + '\n[There is more data, only its beginning is here]'
