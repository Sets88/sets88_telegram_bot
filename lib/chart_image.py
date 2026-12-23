"""Chart as a picture, for the time while Telegram doesn't let bots send widgets"""
from io import BytesIO
from typing import Any

from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from lib.widgets import CHART_COLORS


TEXT = '#191919'
MUTED = '#666666'
GRID = '#ebebeb'
SURFACE = '#ffffff'
MAX_TICKS = 12
MAX_TICK_LABEL = 14


def format_value(value: float, unit: str = '') -> str:
    text = ''
    for size, suffix in ((1e12, 'T'), (1e9, 'B'), (1e6, 'M'), (1e4, 'K')):
        if abs(value) >= size:
            divider = 1e3 if suffix == 'K' else size
            text = f'{value / divider:.1f}'.rstrip('0').rstrip('.') + suffix
            break
    if not text:
        text = f'{value:,.2f}'.rstrip('0').rstrip('.') if abs(value) >= 1 or not value else f'{value:.4g}'
    separator = ' ' if len(unit) > 2 else ''
    return f'{text}{separator}{unit}'


def _plain(text: str) -> str:
    # $ starts a formula in matplotlib
    return text.replace('$', r'\$')


def _short(text: str, limit: int) -> str:
    return _plain(text if len(text) <= limit else text[:limit - 1] + '…')


def _draw_pie(ax, chart: dict[str, Any], colors: list[str]) -> None:
    values = chart['series'][0]['values']
    total = sum(values)
    wedges, _ = ax.pie(
        values, colors=colors, startangle=90, counterclock=False,
        wedgeprops={'width': 0.42, 'edgecolor': SURFACE, 'linewidth': 2}
    )
    ax.legend(
        wedges,
        [
            f'{_plain(label)} - {_plain(format_value(value, chart["unit"]))}'
            + ('' if chart['unit'] == '%' else f' ({value / total * 100:.1f}%)')
            for label, value in zip(chart['labels'], values)
        ],
        loc='center left', bbox_to_anchor=(1, 0.5), frameon=False, labelcolor=TEXT, fontsize=11
    )


def _draw_horizontal(ax, chart: dict[str, Any], colors: list[str]) -> None:
    series, labels = chart['series'], chart['labels']
    height = (0.7 if len(series) > 1 else 0.5) / len(series)
    for number, item in enumerate(series):
        positions = [x + height * (number + 0.5 - len(series) / 2) for x in range(len(labels))]
        bars = ax.barh(positions, [x or 0 for x in item['values']], height * 0.9, color=colors[number], zorder=2)
        if len(series) == 1:
            ax.bar_label(
                bars, [_plain(format_value(x, chart['unit'])) if x is not None else '' for x in item['values']],
                padding=4, color=TEXT, fontsize=10
            )
    ax.set_yticks(range(len(labels)), [_short(x, 28) for x in labels])
    ax.invert_yaxis()
    ax.margins(x=0.14)


def _draw_vertical(ax, chart: dict[str, Any], colors: list[str]) -> None:
    series, labels = chart['series'], chart['labels']
    points = range(len(labels))

    if chart['type'] == 'line':
        for item, color in zip(series, colors):
            values = [float('nan') if x is None else x for x in item['values']]
            ax.plot(points, values, color=color, linewidth=2.2, solid_capstyle='round', solid_joinstyle='round', zorder=2)
            last = max(i for i, x in enumerate(item['values']) if x is not None) if any(
                x is not None for x in item['values']
            ) else None
            if last is not None:
                ax.plot([last], [values[last]], 'o', color=color, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
    elif chart['type'] == 'stacked_bar':
        positive, negative = [0.0] * len(labels), [0.0] * len(labels)
        for item, color in zip(series, colors):
            values = [x or 0 for x in item['values']]
            bottom = [positive[i] if x >= 0 else negative[i] for i, x in enumerate(values)]
            ax.bar(points, values, 0.6, bottom=bottom, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=2)
            for i, x in enumerate(values):
                if x >= 0:
                    positive[i] += x
                else:
                    negative[i] += x
    else:
        width = min(0.75 / len(series), len(labels) / 14)
        for number, item in enumerate(series):
            positions = [x + width * (number + 0.5 - len(series) / 2) for x in points]
            ax.bar(positions, [x or 0 for x in item['values']], width * 0.9, color=colors[number], zorder=2)

    step = max(1, -(-len(labels) // MAX_TICKS))
    ticks = list(points)[::step]
    texts = [_short(labels[x], MAX_TICK_LABEL) for x in ticks]
    is_crowded = sum(len(x) + 2 for x in texts) > 85
    ax.set_xticks(ticks, texts, rotation=30 if is_crowded else 0, ha='right' if is_crowded else 'center')


def render_chart(chart: dict[str, Any]) -> bytes:
    """Get prepared data (see widgets.prepare_chart), return PNG"""
    is_pie = chart['type'] == 'pie'
    is_horizontal = chart['type'] == 'horizontal_bar'
    series = chart['series']
    colors = [x for x, _ in CHART_COLORS]

    height = 4.6
    if is_horizontal:
        height = max(3.0, 1.6 + len(chart['labels']) * max(0.45, 0.22 * len(series)))
    figure = Figure(figsize=(8, height), dpi=160, facecolor=SURFACE, layout='constrained')
    figure.get_layout_engine().set(w_pad=0.2, h_pad=0.15)
    ax = figure.add_subplot()
    ax.set_facecolor(SURFACE)

    if is_pie:
        _draw_pie(ax, chart, colors)
    else:
        (_draw_horizontal if is_horizontal else _draw_vertical)(ax, chart, colors)
        axis = ax.xaxis if is_horizontal else ax.yaxis
        axis.set_major_locator(MaxNLocator(5))
        axis.set_major_formatter(FuncFormatter(lambda value, _: _plain(format_value(value, chart['unit']))))
        ax.grid(axis='x' if is_horizontal else 'y', color=GRID, linewidth=1, zorder=0)
        ax.tick_params(length=0, colors=MUTED, labelsize=10)
        for name, spine in ax.spines.items():
            spine.set_visible(name == ('left' if is_horizontal else 'bottom'))
            spine.set_color(GRID)
        low = ax.get_xlim()[0] if is_horizontal else ax.get_ylim()[0]
        if low < 0:
            (ax.axvline if is_horizontal else ax.axhline)(0, color=MUTED, linewidth=1, zorder=1)
        if len(series) > 1:
            figure.legend(
                handles=[Patch(color=color, label=_plain(item['name'])) for item, color in zip(series, colors)],
                loc='outside lower center', ncols=min(4, len(series)), frameon=False, labelcolor=TEXT, fontsize=11
            )

    if chart['title']:
        figure.suptitle(_plain(chart['title']), color=TEXT, fontsize=15, fontweight='bold', wrap=True)

    buffer = BytesIO()
    figure.savefig(buffer, format='png')
    return buffer.getvalue()
