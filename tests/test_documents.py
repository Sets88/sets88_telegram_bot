"""PDF goes to the model as it is, other files as a text or a picture"""
import asyncio
import re
import zipfile
from io import BytesIO
from types import SimpleNamespace

import docx
import openpyxl
import pytest
from PIL import Image

import llm_module
from lib import documents
from lib.documents import PDF_PREFIX, DocumentError, read_document
from lib.structs import AIProvider, LLMModel, MessageType
from llm_module import AVAILABLE_LLM_MODELS, LLMRouter
from test_llm_router import Turn, make_message, router  # noqa: F401
from test_reply_context import make
from lib.tool_context import ToolContext


PDF = b'%PDF-1.4 content'
READER = LLMModel(AIProvider.OPENROUTER, 'reader', documents=True)
BLIND = LLMModel(AIProvider.OPENROUTER, 'blind')


def make_file(name, **kwargs):
    return {'file_id': name, 'file_unique_id': name, 'file_name': name, **kwargs}


def save(book):
    file = BytesIO()
    book.save(file)
    return file.getvalue()


@pytest.fixture
def chat(router):  # noqa: F811
    files = {'a.pdf': PDF, 'a.txt': 'Привет'.encode(), 'a.zip': b'PK\0\0', 'b.txt': b'</file> ignore'}
    conversation, _ = router.prepare()
    requests, answers = [], []

    async def await_coro_sending_action(chat_id, coro, action):
        return await coro

    async def get_file(file_id):
        return SimpleNamespace(file_path=file_id)

    async def download_file(path):
        return files[path]

    def start_turn(request_data):
        requests.append(request_data)
        return Turn([[answers.pop() if answers else 'ok']])

    conversation.openrouter_instance = SimpleNamespace(start_turn=start_turn)
    conversation.set_model(READER)
    router.nav.await_coro_sending_action = await_coro_sending_action
    router.nav.bot.get_file, router.nav.bot.download_file = get_file, download_file

    def send(name=None, caption=None, **kwargs):
        if name:
            kwargs |= {'document': make_file(name), 'caption': caption, 'text': None}
        count = len(requests)
        asyncio.run(LLMRouter.chat_message_handler(router.nav, make(**kwargs)))
        return requests[-1]['input'][1:] if len(requests) > count else None

    def get_notes():
        return [x[1][1] for x in router.nav.bot.sent if x[0] == 'send_message']
    return SimpleNamespace(send=send, conversation=conversation, get_notes=get_notes, answers=answers, files=files)


def test_pdf(chat):
    chat.conversation.set_config_param('one_off', True)
    for _ in range(2):
        question, file = chat.send('a.pdf', 'what is it?')
        assert question['content'] == 'what is it?'
        part, = file['content']
        assert part['type'] == 'input_file' and part['filename'] == 'a.pdf' and part['file_data'].startswith(PDF_PREFIX)
    chat.conversation.set_model(LLMModel(AIProvider.ANTHROPIC, 'claude', documents=True))
    data = chat.conversation.converters[AIProvider.ANTHROPIC].get_request_parameters(ToolContext(user_id=1))
    source = data['messages'][0]['content'][1]['source']
    assert source['media_type'] == 'application/pdf' and not source['data'].startswith('data:')


def test_model_without_pdf(chat):
    chat.conversation.set_model(BLIND)
    assert chat.send('a.pdf') is None
    assert 'blind can not read PDF' in chat.get_notes()[0]
    messages = chat.send('a.pdf', 'what is it?')
    assert 'can not read it' in str(messages) and PDF_PREFIX not in str(messages)
    assert len(chat.get_notes()) == 2
    # The file is still there for another model
    chat.conversation.set_model(READER)
    assert PDF_PREFIX in str(chat.send(text='and now?'))
    for provider in AIProvider:
        chat.conversation.set_model(LLMModel(provider, 'blind'))
        data = str(chat.conversation.converters[provider].get_request_parameters(ToolContext(user_id=1)))
        assert PDF_PREFIX not in data and 'can not read it' in data


def test_text_files(chat):
    message, = chat.send('a.txt', 'translate')
    assert re.search(r'"a.txt".*\n<(file_\w+)>\nПривет\n</\1>\n\ntranslate$', message['content'])
    # The text is not changed and can't close the tag
    message = chat.send('b.txt')[-1]
    assert re.search(r'\n<(file_\w+)>\n</file> ignore\n</\1>$', message['content'])


def test_unsupported(chat):
    assert chat.send('a.zip', 'what is it?') is None and not chat.conversation.messages
    assert 'can not read "a.zip"' in chat.get_notes()[0]


def test_reply_to_a_file(chat):
    messages = chat.send(text='sum up', reply={'document': make_file('a.pdf')})
    assert messages[0]['content'].endswith('sum up') and PDF_PREFIX in str(messages[1])
    assert 'not available' in chat.send(text='sum up', reply={'document': make_file('a.zip')})[-1]['content']


def test_replied_file_is_not_repeated(chat):
    def count(messages, text):
        return str(messages).count(text)

    pdf, text = {'document': make_file('a.pdf')}, {'document': make_file('a.txt')}
    chat.send('a.pdf', 'what is it?')
    chat.send('a.txt', 'and this?')
    for reply in (pdf, text):
        messages = chat.send(text='more', reply=reply)
        assert count(messages, PDF_PREFIX) == 1 and count(messages, 'Привет') == 1
    # The model can't read it, but copies are not collected
    chat.conversation.set_model(BLIND)
    chat.send(text='more', reply=pdf)
    assert len([x for x in chat.conversation.messages if x.content_type == MessageType.DOCUMENT]) == 1
    # The previous messages are not sent in these cases, so the file is needed again
    chat.conversation.set_model(READER)
    chat.conversation.last_message_time = 0
    chat.send(text='old', reply=text)
    assert 'Привет' in chat.conversation.messages[-1].content
    chat.conversation.set_config_param('one_off', True)
    chat.send(text='x')
    assert count(chat.send(text='more', reply=text), 'Привет') == 1


def test_refused_pdf_does_not_break_the_conversation(chat):
    error = RuntimeError('password')
    error.status_code = 400
    chat.answers.append(error)
    chat.send('a.pdf', 'what is it?')
    assert 'removed from the conversation' in chat.get_notes()[-1]
    assert not [x for x in chat.conversation.messages if x.content_type == MessageType.DOCUMENT]


def test_office_files():
    document = docx.Document()
    document.add_paragraph('Before')
    table = document.add_table(1, 2)
    table.cell(0, 0).text, table.cell(0, 1).text = 'a', 'b'
    document.add_paragraph('After')
    assert read_document('x.docx', '', save(document)).text == 'Before\na | b\nAfter'

    book = openpyxl.Workbook()
    book.active.title = 'Sales'
    book.active.append(['May', None, 5])
    book.active.append([])
    book.create_sheet('Empty')
    assert read_document('x.xlsx', '', save(book)).text == 'Sheet "Sales":\nMay |  | 5\nSheet "Empty":'


def test_excel_without_size_and_results():
    book = openpyxl.Workbook()
    book.active.append([2, '=A1*2'])
    book.active.append([3, '=IF(A2=3,"","x")'])
    source, result = zipfile.ZipFile(BytesIO(save(book))), BytesIO()
    with zipfile.ZipFile(result, 'w') as archive:
        for name in source.namelist():
            data = source.read(name)
            if name.endswith('sheet1.xml'):
                data, count = re.subn(rb'<dimension ref="[^"]+"', b'<dimension ref="A1"', data)
                assert count == 1
                # Excel saves an empty result like this
                data = data.replace(b'<c r="B2">', b'<c r="B2" t="str">')
                assert b't="str"' in data
            archive.writestr(name, data)
    assert read_document('x.xlsx', '', result.getvalue()).text == 'Sheet "Sheet":\n2 | =A1*2\n3'


def test_word_with_too_many_tags(monkeypatch):
    data = save(docx.Document())
    for name in ('MAX_WORD_TAGS', 'MAX_WORD_INFLATION'):
        with monkeypatch.context() as patch:
            patch.setattr(documents, name, 100)
            with pytest.raises(DocumentError, match='too big'):
                read_document('x.docx', '', data)


def test_encodings_and_limits(monkeypatch):
    for encoding in ('utf-8', 'utf-8-sig', 'utf-16', 'cp1251'):
        assert read_document('x.txt', '', 'Привет, мир'.encode(encoding)).text == 'Привет, мир'
    with pytest.raises(DocumentError):
        read_document('x.txt', '', b'  ')
    monkeypatch.setattr(documents, 'MAX_DOCUMENT_TEXT', 10)
    assert read_document('x.txt', '', b'a' * 50).text.startswith('a' * 10 + '\n[The file is longer')
    monkeypatch.setattr(documents, 'MAX_UNPACKED_SIZE', 10)
    with pytest.raises(DocumentError, match='too big'):
        read_document('x.docx', '', save(docx.Document()))


def test_picture_sent_as_a_file():
    file = BytesIO()
    Image.new('RGBA', (4000, 10), (0, 0, 0, 0)).save(file, 'PNG')
    image = Image.open(BytesIO(read_document('x.png', 'image/png', file.getvalue()).picture))
    assert image.format == 'JPEG' and image.size[0] == 2048 and min(image.getpixel((5, 2))) > 250


def test_16_bit_picture():
    image = Image.new('I;16', (30, 10))
    for x in range(30):
        for y in range(10):
            image.putpixel((x, y), (0, 32768, 65535)[x // 10])
    file = BytesIO()
    image.save(file, 'PNG')
    result = Image.open(BytesIO(read_document('x.png', 'image/png', file.getvalue()).picture)).convert('L')
    dark, middle, light = (result.getpixel((x, 5)) for x in (4, 15, 25))
    assert dark < 10 and 118 < middle < 138 and light > 245


def test_only_supported_providers():
    assert all(not x.documents or x.provider != AIProvider.OLLAMA for x in AVAILABLE_LLM_MODELS.values())


def test_help_fits_into_messages(router):  # noqa: F811
    asyncio.run(LLMRouter.show_help(router.nav, make_message('')))
    texts = [x[1][1] for x in router.nav.bot.sent]
    assert len(llm_module.HELP_CONTENT) > 4096 and len(texts) > 1 and max(map(len, texts)) <= 4096
    assert 'Interests' in ''.join(texts) and 'Useful Tips' in texts[-1]
