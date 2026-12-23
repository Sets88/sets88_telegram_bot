"""HTML widgets of Telegram (Bot API 10.4): https://core.telegram.org/bots/widgets"""
import json
import math
import os
import time
import zlib
from typing import Any

from lib.structs import ToolError


MAX_HTML_SIZE = 32768
MAX_COMPRESSED_SIZE = 4096
MAX_CAPTION = 1024

CHART_TYPES = ('line', 'bar', 'horizontal_bar', 'stacked_bar', 'pie')
MAX_SERIES = 8
MAX_PIE_PARTS = 6
MAX_POINTS = {'line': 120, 'bar': 40, 'stacked_bar': 40, 'horizontal_bar': 15, 'pie': 50}
MAX_BARS = 40  # bars of all series of a horizontal chart, the height of a widget is limited
MAX_LABEL = 40

with open(os.path.join(os.path.dirname(__file__), 'chart_widget.html'), encoding='utf-8') as _fh:
    CHART_TEMPLATE = _fh.read()

# Light and dark steps, neighbours are distinguishable for color blind people, so the order matters
CHART_COLORS = (
    ('#257de0', '#338ced'), ('#f47230', '#e76624'), ('#00b894', '#00a888'), ('#f2a600', '#d28e05'),
    ('#ee7fac', '#e24d8b'), ('#008a17', '#0aac23'), ('#6a4ce2', '#9887ef'), ('#ec4647', '#eb6263'),
)


def _get_template(chart_type: str) -> str:
    """
    The size of a widget is limited, so the code of other chart types is removed:
    lines from /*@type,type*/ to /*@*/ are only for the listed types, blocks can be nested
    """
    lines: list[str] = []
    blocks: list[bool] = []
    for line in CHART_TEMPLATE.splitlines():
        if line == '/*@*/':
            blocks.pop()
        elif line.startswith('/*@'):
            blocks.append(chart_type in line[3:-2].split(','))
        elif all(blocks) and not line.startswith('//'):
            lines.append(line)
    return '\n'.join(lines)


# Since 2026-11-13 Telegram refuses widgets of all ordinary bots, although the documentation says otherwise:
# https://github.com/tdlib/telegram-bot-api/issues/947
# It may change at any moment, so they are tried again from time to time
BLOCK_CHECK_INTERVAL = 6 * 3600
_blocked_until = 0.0


def are_widgets_blocked() -> bool:
    return time.time() < _blocked_until


def mark_widgets_blocked() -> None:
    global _blocked_until
    _blocked_until = time.time() + BLOCK_CHECK_INTERVAL


def check_widget_html(html: str) -> None:
    if not html or not html.strip():
        raise ToolError('html is empty')
    if '\0' in html:
        raise ToolError('html must not contain NUL characters')

    data = html.encode('utf-8')
    if len(data) > MAX_HTML_SIZE:
        raise ToolError(f'html is too large: {len(data)} bytes, the limit is {MAX_HTML_SIZE}. Make it simpler')
    compressed = len(zlib.compress(data, 9))
    if compressed > MAX_COMPRESSED_SIZE:
        raise ToolError(
            f'html is too large: {compressed} bytes after zlib compression, the limit is {MAX_COMPRESSED_SIZE}. '
            'Remove secondary details or use less data'
        )


def _parse_value(value: Any, name: str) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ToolError(f'series "{name}": {value!r} is not a number, use plain numbers or null')
    return value if isinstance(value, int) else float(f'{value:.6g}')


def _parse_series(raw: Any, points: int) -> list[dict[str, Any]]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as exc:
            raise ToolError(f'series is not a valid JSON: {exc}')
    if isinstance(raw, list):
        raw = {'': raw}
    if not isinstance(raw, dict) or not raw:
        raise ToolError('series must be a JSON object like {"Sales": [1, 2, 3]}')
    if len(raw) > MAX_SERIES:
        raise ToolError(f'too many series: {len(raw)}, the limit is {MAX_SERIES}. Combine the smallest ones')

    result = []
    for name, values in raw.items():
        if not isinstance(values, list) or len(values) != points:
            count = len(values) if isinstance(values, list) else 'no'
            raise ToolError(f'series "{name}" has {count} values, but there are {points} labels')
        result.append({'name': str(name)[:MAX_LABEL], 'values': [_parse_value(x, name) for x in values]})

    if all(x is None for series in result for x in series['values']):
        raise ToolError('series have no values')
    return result


def prepare_chart(chart_type: str, labels: Any, series: Any, title: str = '', unit: str = '') -> dict[str, Any]:
    """Check data which came from the model, raise ToolError if the chart can't be built from it"""
    if chart_type not in CHART_TYPES:
        raise ToolError(f'unknown chart_type, use one of: {", ".join(CHART_TYPES)}')
    if not isinstance(labels, list) or not labels:
        raise ToolError('labels must be a non-empty list of strings')
    if len(labels) > MAX_POINTS[chart_type]:
        raise ToolError(f'too many labels for {chart_type}: {len(labels)}, the limit is {MAX_POINTS[chart_type]}')

    labels = [str(x)[:MAX_LABEL] for x in labels]
    data = _parse_series(series, len(labels))

    if chart_type == 'horizontal_bar' and len(labels) * len(data) > MAX_BARS:
        raise ToolError(f'too many bars: {len(labels) * len(data)}, the limit is {MAX_BARS}')

    if chart_type == 'pie':
        if len(data) != 1:
            raise ToolError('pie needs exactly one series')
        parts = [(x, y or 0) for x, y in zip(labels, data[0]['values'])]
        if any(y < 0 for _, y in parts) or not sum(y for _, y in parts):
            raise ToolError('pie needs non-negative values with a positive sum')
        if len(parts) > MAX_PIE_PARTS:
            parts.sort(key=lambda x: x[1], reverse=True)
            rest = sum(y for _, y in parts[MAX_PIE_PARTS - 1:])
            parts = parts[:MAX_PIE_PARTS - 1] + [('Other', float(f'{rest:.6g}'))]
        labels = [x for x, _ in parts]
        data[0]['values'] = [y for _, y in parts]

    return {
        'type': chart_type, 'title': str(title or '')[:100], 'unit': str(unit or '')[:8], 'labels': labels, 'series': data
    }


def build_chart_html(chart: dict[str, Any]) -> str:
    payload = json.dumps(chart, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    colors = CHART_COLORS[:len(chart['labels']) if chart['type'] == 'pie' else len(chart['series'])]
    html = _get_template(chart['type']).replace(
        '__COLORS__', ''.join(f'--s{i}:light-dark({light},{dark});' for i, (light, dark) in enumerate(colors))
    ).replace('__DATA__', payload)
    check_widget_html(html)
    return html
