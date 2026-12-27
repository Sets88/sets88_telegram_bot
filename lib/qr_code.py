"""QR codes which phones understand: links, contacts, Wi-Fi and so on. Made here, the content is not sent anywhere"""
import json
import re
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from typing import Any, Callable
from urllib.parse import quote

import segno

from lib.structs import ToolError


IMAGE_SIZE = 1000  # pixels, about
BORDER = 4  # modules, scanners need it
MAX_CAPTION = 200
WIFI_SYMBOLS = '\\;,:"'  # must be escaped


def _escape(text: str, symbols: str) -> str:
    return re.sub(f'([{re.escape(symbols)}])', r'\\\1', text)


def _escape_card(text: str) -> str:
    """For vCard and iCalendar"""
    return re.sub(r'\r?\n', r'\\n', _escape(text, '\\;,'))


def _make_query(**params: str | None) -> str:
    query = '&'.join(f'{key}={quote(value, safe="")}' for key, value in params.items() if value)
    return f'?{query}' if query else ''


def _clean_phone(phone: str) -> str:
    """Anything unusual is an error: without the letters of "ext. 12" its digits would become a part of the number"""
    # Separators, and invisible marks which come with copied numbers
    result = re.sub(r'[\s().\-\u2010-\u2015\u200b-\u200f\u202a-\u202e\u2060-\u2069]', '', phone)
    if not re.fullmatch(r'\+?[\d*#]+', result) or not re.search(r'\d', result):
        raise ToolError(
            f'{phone} is not a phone number: give one number of digits, without letters and an extension. '
            'Tell the user if something had to be left out'
        )
    return result


def _clean_email(email: str) -> str:
    result = email.strip()
    if not re.fullmatch(r'[^\s@?]+@[^\s@?]+', result):
        raise ToolError(f'{email} is not an email')
    return result


def _make_text(text: str) -> tuple[str, str]:
    return text, text


def _make_link(link: str) -> tuple[str, str]:
    url = link.strip()
    # site.com:8080 has no scheme, but tel:112 has
    if not re.match(r'(tel|sms|smsto):|[a-z][a-z\d+.-]*:(?!\d+([/?#]|$))', url, re.I):
        url = f'https://{url}'
    if re.search(r'\s', url):
        raise ToolError('spaces are not allowed in links, encode them')
    return url, url


def _make_wifi(ssid: str, password: str = '', security: str = '', hidden: str = '') -> tuple[str, str]:
    security = security.upper() or ('WPA' if password else 'NOPASS')
    if security.startswith('WPA'):
        security = 'WPA'  # the same for all its versions
    if security not in ('WPA', 'WEP', 'NOPASS'):
        raise ToolError('security must be WPA, WEP or nopass')
    if (security == 'NOPASS') == bool(password):
        raise ToolError('password is required for WPA and WEP, and a network with nopass has none')
    parts = [f'T:{"nopass" if security == "NOPASS" else security}', f'S:{_escape(ssid, WIFI_SYMBOLS)}']
    if password:
        parts.append(f'P:{_escape(password, WIFI_SYMBOLS)}')
    if hidden.lower() == 'true':
        parts.append('H:true')
    return f'WIFI:{";".join(parts)};;', f'Wi-Fi: {ssid}'


def _make_contact(
    first_name: str = '', last_name: str = '', phone: str = '', work_phone: str = '', email: str = '', company: str = '',
    job_title: str = '', url: str = '', address: str = '', birthday: str = '', note: str = ''
) -> tuple[str, str]:
    name = f'{first_name} {last_name}'.strip() or company
    if not name:
        raise ToolError('first_name, last_name or company is required')
    if birthday:
        birthday = _parse_time('birthday', birthday, to_utc=False)[0].strftime('%Y-%m-%d')
    fields = {
        'ORG': _escape_card(company),
        'TITLE': _escape_card(job_title),
        'TEL;TYPE=CELL': phone and _clean_phone(phone),
        'TEL;TYPE=WORK': work_phone and _clean_phone(work_phone),
        'EMAIL': email and _escape_card(_clean_email(email)),
        'URL': url and _make_link(url)[0],
        'ADR': address and f';;{_escape_card(address)};;;;',
        'BDAY': birthday,
        'NOTE': _escape_card(note)
    }
    lines = [
        'BEGIN:VCARD', 'VERSION:3.0', f'N:{_escape_card(last_name)};{_escape_card(first_name)};;;', f'FN:{_escape_card(name)}',
        *(f'{key}:{value}' for key, value in fields.items() if value), 'END:VCARD'
    ]
    return '\r\n'.join(lines), name


def _make_phone(phone: str) -> tuple[str, str]:
    # In a link # would start a fragment, and phones would lose it
    return f'tel:{_clean_phone(phone).replace("#", "%23")}', phone


def _make_sms(phone: str, text: str = '') -> tuple[str, str]:
    return f'SMSTO:{_clean_phone(phone)}:{text}', f'SMS: {phone}'


def _make_email(email: str, subject: str = '', body: str = '') -> tuple[str, str]:
    email = _clean_email(email)
    return f'mailto:{quote(email, safe="@+")}{_make_query(subject=subject, body=body)}', email


def _make_location(latitude: str, longitude: str) -> tuple[str, str]:
    try:
        lat, lng = float(latitude), float(longitude)
    except ValueError:
        raise ToolError('latitude and longitude must be numbers')
    if not (abs(lat) <= 90 and abs(lng) <= 180):
        raise ToolError('latitude must be from -90 to 90, longitude from -180 to 180')
    point = f'{lat:.6f},{lng:.6f}'
    # iPhones do not open geo: links
    return f'https://maps.google.com/?q={point}', point


def _parse_time(name: str, value: str, to_utc: bool = True) -> tuple[date, bool]:
    """The time and whether it is only a date. A time with a timezone becomes UTC, its date may change then"""
    try:
        if re.fullmatch(r'\d{4}-\d\d-\d\d', value):
            return date.fromisoformat(value), True
        time = datetime.fromisoformat(value)
        return time.astimezone(timezone.utc) if to_utc and time.tzinfo else time, False
    except (ValueError, OverflowError):
        raise ToolError(f'{name} must look like 2026-05-31 or 2026-05-31T18:30')


def _make_event(title: str, start: str, end: str = '', location: str = '', description: str = '') -> tuple[str, str]:
    lines = ['BEGIN:VCALENDAR', 'VERSION:2.0', 'BEGIN:VEVENT', f'SUMMARY:{_escape_card(title)}']
    start_time, is_date = _parse_time('start', start)
    times = {'DTSTART': start_time}
    if end:
        end_time, is_end_date = _parse_time('end', end)
        if is_date != is_end_date:
            raise ToolError('start and end must be both dates or both have a time')
        if not is_date and bool(start_time.tzinfo) != bool(end_time.tzinfo):
            raise ToolError('start and end must be both with a timezone or both without it')
        if end_time < start_time or end_time == start_time and not is_date:
            raise ToolError('end must be later than start')
        # Calendars don't include this day in the event
        times['DTEND'] = end_time + timedelta(days=1) if is_date else end_time
    for name, time in times.items():
        if is_date:
            lines.append(f'{name};VALUE=DATE:{time:%Y%m%d}')
        else:
            lines.append(f'{name}:{time:%Y%m%dT%H%M%S}{"Z" if time.tzinfo else ""}')
    lines += [f'{key}:{_escape_card(value)}' for key, value in (('LOCATION', location), ('DESCRIPTION', description)) if value]
    return '\r\n'.join([*lines, 'END:VEVENT', 'END:VCALENDAR']), title


# Kind -> function and its fields for the model, the ones with ? may be omitted
QR_KINDS: dict[str, tuple[Callable[..., tuple[str, str]], str]] = {
    'text': (_make_text, 'text - any text, also a ready payload of another format'),
    'link': (_make_link, 'link - a site, t.me, wa.me and so on'),
    'wifi': (_make_wifi, 'ssid, password?, security? (WPA by default, WEP, nopass), hidden? (true)'),
    'contact': (
        _make_contact,
        'first_name?, last_name?, phone?, work_phone?, email?, company?, job_title?, url?, address?, birthday? (YYYY-MM-DD), note?'
    ),
    'phone': (_make_phone, 'phone'),
    'sms': (_make_sms, 'phone, text?'),
    'email': (_make_email, 'email, subject?, body?'),
    'location': (_make_location, 'latitude, longitude'),
    'event': (_make_event, 'title, start, end?, location?, description?. Times are local, like 2026-05-31T18:30, add an offset like +03:00 only for '
        'another timezone. An all-day event has dates like 2026-05-31, its end is the last day of the event')
}


def make_content(kind: str, fields: Any) -> tuple[str, str]:
    """Text inside the code and its short description for the user"""
    if kind not in QR_KINDS:
        raise ToolError(f'kind must be one of: {", ".join(QR_KINDS)}')
    if isinstance(fields, str):
        try:
            fields = json.loads(fields, strict=False)
        except ValueError:
            raise ToolError('fields must be a valid JSON object')
    if not isinstance(fields, dict):
        raise ToolError('fields must be a JSON object')

    make, description = QR_KINDS[kind]
    data = {}
    for name, value in fields.items():
        if isinstance(value, (dict, list)):
            raise ToolError(f'{name} must be a string')
        if value is not None and str(value).strip():
            data[name] = str(value)
    names = make.__code__.co_varnames[:make.__code__.co_argcount]
    required = names[:len(names) - len(make.__defaults__ or ())]
    unknown, missing = [x for x in data if x not in names], [x for x in required if x not in data]
    if unknown or missing:
        problem = f'unknown fields: {", ".join(unknown)}' if unknown else f'missing fields: {", ".join(missing)}'
        raise ToolError(f'{problem}. Fields of {kind}: {description}')
    content, caption = make(**data)
    return content, caption if len(caption) <= MAX_CAPTION else caption[:MAX_CAPTION - 1] + '…'


def render_qr_code(content: str) -> bytes:
    """PNG. Phones expect UTF-8, and error correction is raised while the size of the code stays the same"""
    # segno may take UTF-8 for Japanese kanji, then phones show other characters
    mode = None if content.isascii() else 'byte'
    try:
        code = segno.make_qr(content, error='m' if len(content.encode()) < 300 else 'l', encoding='utf-8', mode=mode)
    except segno.DataOverflowError:
        raise ToolError(
            f'it is too long for a QR code: {len(content.encode())} bytes of about 2900, make it shorter or give a link instead'
        )
    image = BytesIO()
    code.save(image, kind='png', scale=max(IMAGE_SIZE // code.symbol_size(border=BORDER)[0], 1), border=BORDER)
    return image.getvalue()
