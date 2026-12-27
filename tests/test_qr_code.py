import asyncio
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from lib import agent_loop, qr_code
from lib.agents import CreateQrCodeAgentTool
from lib.llm import ConversationManager
from lib.qr_code import QR_KINDS, make_content, render_qr_code
from lib.structs import ToolError
from lib.tool_context import ToolContext


@pytest.mark.parametrize('kind,fields,content', [
    ('text', {'text': 'Привет;, мир'}, 'Привет;, мир'),
    ('link', {'link': 'site.com/a?b=1'}, 'https://site.com/a?b=1'),
    ('link', {'link': 'site.com:8080/a'}, 'https://site.com:8080/a'),
    ('link', {'link': 'site.com:8080?id=1'}, 'https://site.com:8080?id=1'),
    ('link', {'link': 'site.com:8080#a'}, 'https://site.com:8080#a'),
    ('link', {'link': 'tel:12345'}, 'tel:12345'),
    ('link', {'link': 'SMS:12345'}, 'SMS:12345'),
    ('link', {'link': 'smsto:12345'}, 'smsto:12345'),
    ('link', {'link': 'tg://resolve?domain=a'}, 'tg://resolve?domain=a'),
    ('wifi', {'ssid': 'My;Home', 'password': r'a\b:c,"d'}, r'WIFI:T:WPA;S:My\;Home;P:a\\b\:c\,\"d;;'),
    ('wifi', {'ssid': 'Home', 'password': 12345678, 'security': 'wpa2', 'hidden': True}, 'WIFI:T:WPA;S:Home;P:12345678;H:true;;'),
    ('wifi', {'ssid': 'Cafe', 'password': '', 'hidden': False}, 'WIFI:T:nopass;S:Cafe;;'),
    ('phone', {'phone': '+30 (210) 123-45'}, 'tel:+3021012345'),
    ('phone', {'phone': '\u202a+30\u00a0210\u2013123.45\u202c'}, 'tel:+3021012345'),
    ('phone', {'phone': '*100#'}, 'tel:*100%23'),
    ('sms', {'phone': '+30 210', 'text': 'Hi: there'}, 'SMSTO:+30210:Hi: there'),
    ('email', {'email': 'a+b@site.com', 'subject': 'Да & нет'}, 'mailto:a+b@site.com?subject=%D0%94%D0%B0%20%26%20%D0%BD%D0%B5%D1%82'),
    ('location', {'latitude': 37.9715, 'longitude': '23.7257'}, 'https://maps.google.com/?q=37.971500,23.725700'),
])
def test_content(kind, fields, content):
    assert make_content(kind, fields)[0] == content
    assert make_content(kind, json.dumps(fields))[0] == content


def test_contact_and_event():
    content, caption = make_content('contact', {
        'first_name': 'Анна', 'last_name': 'Ли; мл', 'phone': '+30 210', 'company': 'A, B', 'note': 'one\ntwo', 'url': 'site.com',
        'birthday': '1990-05-31', 'email': ' a@b.c\n'
    })
    assert caption == 'Анна Ли; мл'
    assert content.split('\r\n') == [
        'BEGIN:VCARD', 'VERSION:3.0', r'N:Ли\; мл;Анна;;;', r'FN:Анна Ли\; мл', r'ORG:A\, B', 'TEL;TYPE=CELL:+30210',
        'EMAIL:a@b.c', 'URL:https://site.com', 'BDAY:1990-05-31', r'NOTE:one\ntwo', 'END:VCARD'
    ]


@pytest.mark.parametrize('birthday', ['1990-05-31', '1990-05-31T00:00', '1990-05-31T00:00+03:00', '1990-05-31T23:00-05:00'])
def test_birthday_keeps_its_day(birthday):
    assert 'BDAY:1990-05-31' in make_content('contact', {'first_name': 'Anna', 'birthday': birthday})[0].split('\r\n')


@pytest.mark.parametrize('start,end,lines', [
    ('2026-05-31T18:30', '2026-06-01T01:00', ['DTSTART:20260531T183000', 'DTEND:20260601T010000']),
    ('2026-05-31T18:30+03:00', '2026-05-31T16:30Z', ['DTSTART:20260531T153000Z', 'DTEND:20260531T163000Z']),
    # The end is not included by calendars
    ('2026-05-31', '2026-06-02', ['DTSTART;VALUE=DATE:20260531', 'DTEND;VALUE=DATE:20260603']),
    ('2026-05-31', '2026-05-31', ['DTSTART;VALUE=DATE:20260531', 'DTEND;VALUE=DATE:20260601']),
    ('2026-05-31', '', ['DTSTART;VALUE=DATE:20260531']),
])
def test_time_of_event(start, end, lines):
    content = make_content('event', {'title': 'Party', 'start': start, 'end': end})[0]
    assert [x for x in content.split('\r\n') if x.startswith('DT')] == lines


@pytest.mark.parametrize('start,end,error', [
    ('2026-05-31T18:30', '2026-06-01', 'both dates'), ('2026-05-31', '2026-05-31T18:30', 'both dates'),
    ('2026-05-31T18:30', '2026-05-31T18:30', 'later'), ('2026-05-31', '2026-05-30', 'later'),
    ('2026-05-31T18:30Z', '2026-05-31T19:30', 'timezone'),
])
def test_wrong_time_of_event(start, end, error):
    with pytest.raises(ToolError, match=error):
        make_content('event', {'title': 'Party', 'start': start, 'end': end})


@pytest.mark.parametrize('text,mode', [('王明', 'byte'), ('გამა', 'byte'), ('Привет', 'byte'), ('12345', 'numeric')])
def test_utf8_is_not_taken_for_kanji(monkeypatch, text, mode):
    codes, make = [], qr_code.segno.make_qr
    monkeypatch.setattr(qr_code.segno, 'make_qr', lambda *args, **kwargs: codes.append(make(*args, **kwargs)) or codes[-1])
    render_qr_code(text)
    assert codes[0].mode == mode


@pytest.mark.parametrize('kind,fields,error', [
    ('coin', {}, 'kind'), ('text', '{', 'valid JSON'), ('text', '[]', 'JSON object'), ('text', {'text': ' '}, 'missing fields: text'),
    ('wifi', {'ssid': 'a', 'pass': 'b'}, 'unknown fields: pass'), ('wifi', {'ssid': 'a', 'security': 'WPA'}, 'password'),
    ('wifi', {'ssid': 'a', 'password': 'b', 'security': 'x'}, 'security'), ('contact', {'phone': '1'}, 'first_name'),
    ('contact', {'first_name': 'a', 'phone': ['1']}, 'string'), ('phone', {'phone': 'abc'}, 'phone number'),
    ('contact', {'first_name': 'a', 'email': 'a@b.c\nX'}, 'not an email'), ('contact', {'first_name': 'a', 'email': 'abc'}, 'not an email'),
    ('email', {'email': 'abc'}, 'email'), ('location', {'latitude': 'x', 'longitude': 1}, 'numbers'),
    ('location', {'latitude': 'nan', 'longitude': 1}, 'from -90'), ('event', {'title': 'a', 'start': 'soon'}, 'must look like'),
    ('link', {'link': 'a b'}, 'spaces'),
    ('phone', {'phone': '+30 210 1234567 ext. 12'}, 'extension'), ('phone', {'phone': '1-800-FLOWERS'}, 'letters'),
    ('sms', {'phone': '210 1234567, 12'}, 'phone number'), ('contact', {'first_name': 'a', 'work_phone': '+30 210 +30 211'}, 'one number'),
])
def test_errors_explain_the_problem(kind, fields, error):
    with pytest.raises(ToolError, match=error):
        make_content(kind, fields)


def test_picture():
    for text in ('a', 'я' * 1400):
        image = Image.open(BytesIO(render_qr_code(text)))
        assert image.format == 'PNG' and 800 < image.width <= 1000 and image.convert('L').getpixel((0, 0)) == 255
    with pytest.raises(ToolError, match='too long'):
        render_qr_code('я' * 1500)


def test_tool():
    sent, conversation, tool = [], ConversationManager(), CreateQrCodeAgentTool()

    async def send_photo(user_id, photo, caption=None):
        sent.append((user_id, photo, caption))

    def use(images=None, **params):
        botnav = SimpleNamespace(bot=SimpleNamespace(send_photo=send_photo))
        return json.loads(asyncio.run(tool.execute(conversation, {
            'kind': 'wifi', 'fields': '{"ssid": "Home", "password": "secret"}', **params
        }, ToolContext(user_id=1, botnav=botnav, inline_images=images))))

    [image_id] = use()['image_ids']
    # The password is seen only by those who scan the code
    assert sent == [(1, conversation.get_cached_data(image_id), 'Wi-Fi: Home')]
    images = {}
    assert use(images, in_text=True)['image_ids'] == list(images) and len(sent) == 1
    assert 'in_text' in tool.for_request(conversation, ToolContext(inline_images={})).schema and 'in_text' not in tool.schema
    assert all(x in tool.schema['fields'].description for x in QR_KINDS)


def test_password_is_not_logged(monkeypatch):
    lines = []
    monkeypatch.setattr(agent_loop.logger, 'info', lines.append)
    fields = {'ssid': 'Home', 'password': 'secret'}

    async def send_photo(*args, **kwargs):
        pass
    conversation = SimpleNamespace(get_tool=lambda name: CreateQrCodeAgentTool(), cache_data=lambda data: 'id')
    call = agent_loop.ToolCall('1', 'create_qr_code', {'kind': 'wifi', 'fields': fields})
    result = asyncio.run(agent_loop.ToolGuard().run(conversation, call, ToolContext(
        user_id=1, botnav=SimpleNamespace(bot=SimpleNamespace(send_photo=send_photo))
    )))
    assert 'is sent' in result.content and any('create_qr_code' in x for x in lines)
    assert not any('secret' in x for x in lines)
