"""Files sent to the chat with LLM: PDF is read by the model itself, others are turned into a text or a picture"""
import asyncio
import base64
import secrets
import zipfile
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import docx
import openpyxl
from PIL import Image

from lib.audio import MAX_TELEGRAM_FILE
from logger import logger


MAX_DOCUMENT_TEXT = 200_000  # characters, about 50 thousand tokens of English
MAX_UNPACKED_SIZE = 200 * 1024 * 1024
# Word files are parsed in memory as a whole, a tag takes much more there than in the file
MAX_WORD_INFLATION = 20 * 1024 * 1024
MAX_WORD_TAGS = 1_500_000  # up to about 350 MB of memory
MAX_PICTURE_SIDE = 2048
PDF_PREFIX = 'data:application/pdf;base64,'


class DocumentError(Exception):
    """The text is shown to the user"""


@dataclass
class Document:
    """Only one of text, pdf and picture is filled"""
    name: str
    text: str | None = None
    pdf: str | None = None  # data URL
    picture: bytes | None = None  # JPEG
    file_id: str | None = None  # the same for the same file in Telegram


def get_document(source: Any) -> Any | None:
    """A file of the message, recordings and animations are not documents"""
    document = getattr(source, 'document', None)
    if not document or getattr(source, 'animation', None) or (document.mime_type or '').startswith('audio/'):
        return None
    return document


def _get_name(document: Any) -> str:
    return ' '.join((document.file_name or 'file').replace('"', "'").split())[:200]


def _check_archive(data: bytes) -> None:
    """A small archive may be unpacked to gigabytes"""
    with zipfile.ZipFile(BytesIO(data)) as archive:
        if sum(x.file_size for x in archive.infolist()) > MAX_UNPACKED_SIZE:
            raise DocumentError('The file is too big')


def _check_word(data: bytes) -> None:
    with zipfile.ZipFile(BytesIO(data)) as archive:
        # Pictures are already compressed, so only texts grow
        if sum(x.file_size - x.compress_size for x in archive.infolist()) > MAX_WORD_INFLATION:
            raise DocumentError('The file is too big')
        tags = 0
        for item in archive.infolist():
            with archive.open(item) as file:
                while chunk := file.read(1024 * 1024):
                    tags += chunk.count(b'<')
            if tags > MAX_WORD_TAGS:
                raise DocumentError('The file is too big')


def _format_row(cells: Any) -> str:
    return ' | '.join('' if x is None else ' '.join(str(x).split()) for x in cells).rstrip(' |')


def _cut(lines: Any) -> str:
    """Join lines until there is enough text"""
    parts: list[str] = []
    length = 0
    for line in lines:
        parts.append(line)
        length += len(line) + 1
        if length > MAX_DOCUMENT_TEXT:
            break
    text = '\n'.join(parts)
    if len(text) > MAX_DOCUMENT_TEXT:
        text = text[:MAX_DOCUMENT_TEXT] + '\n[The file is longer, the rest is cut. Tell the user about it]'
    return text


def _read_word(data: bytes) -> str:
    def get_lines():
        for block in docx.Document(BytesIO(data)).iter_inner_content():
            if hasattr(block, 'rows'):
                for row in block.rows:
                    yield _format_row(x.text for x in row.cells)
            else:
                yield block.text
    return _cut(get_lines())


def _read_excel(data: bytes) -> str:
    book = openpyxl.load_workbook(BytesIO(data), read_only=True, data_only=True)
    formulas = openpyxl.load_workbook(BytesIO(data), read_only=True)

    def get_value(cell: Any, formula: Any) -> Any:
        # Files made by scripts have no results of formulas. An empty text is a result too, its type is not "n"
        if cell.value is None and cell.data_type == 'n':
            return getattr(formula, 'text', formula)
        return cell.value

    def get_lines():
        for sheet, formula_sheet in zip(book.worksheets, formulas.worksheets):
            yield f'Sheet "{sheet.title}":'
            # Some programs write a wrong size, everything outside of it would be lost
            sheet.reset_dimensions()
            formula_sheet.reset_dimensions()
            for cells, row in zip(sheet.iter_rows(), formula_sheet.iter_rows(values_only=True)):
                line = _format_row(get_value(*x) for x in zip(cells, row))
                if line:
                    yield line
    try:
        return _cut(get_lines())
    finally:
        book.close()
        formulas.close()


def _read_picture(data: bytes) -> bytes:
    image = Image.open(BytesIO(data))
    if image.mode == 'I' or image.mode.startswith('I;16'):
        # 16 bits per pixel, a simple conversion makes everything brighter than 255 white
        image = image.convert('I').point(lambda x: x * (1 / 256)).convert('L')
    image.thumbnail((MAX_PICTURE_SIDE, MAX_PICTURE_SIDE))
    if image.mode in ('RGBA', 'LA', 'P'):
        # Transparent parts would become black
        image = image.convert('RGBA')
        background = Image.new('RGBA', image.size, 'white')
        image = Image.alpha_composite(background, image)
    file = BytesIO()
    image.convert('RGB').save(file, 'JPEG', quality=90)
    return file.getvalue()


def _read_text(data: bytes) -> str:
    if data.startswith((b'\xff\xfe', b'\xfe\xff')):
        return data.decode('utf-16')
    if b'\0' in data:
        raise ValueError('not a text')
    try:
        return data.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = data.decode('cp1251')  # old Russian files
        if sum(not x.isprintable() and x not in '\r\n\t\f' for x in text) > len(text) // 100:
            raise ValueError('not a text') from None
        return text


def read_document(name: str, mime_type: str, data: bytes) -> Document:
    extension = name.rsplit('.', 1)[-1].lower() if '.' in name else ''
    try:
        if data[:1024].lstrip().startswith(b'%PDF-'):
            return Document(name, pdf=PDF_PREFIX + base64.b64encode(data).decode())
        if mime_type.startswith('image/') and 'svg' not in mime_type:
            return Document(name, picture=_read_picture(data))
        if extension in ('docx', 'xlsx', 'xlsm'):
            _check_archive(data)
            if extension == 'docx':
                _check_word(data)
            text = _read_word(data) if extension == 'docx' else _read_excel(data)
        else:
            text = _cut([_read_text(data)])
    except DocumentError:
        raise
    except Exception as exc:
        logger.warning(f'Failed to read a file "{extension}": {type(exc).__name__}')
        raise DocumentError(
            f'I can not read "{name}". Send PDF, Word (docx), Excel (xlsx), a picture or a text file: txt, csv, code'
        ) from exc
    if not text.strip():
        raise DocumentError(f'There is no text in "{name}"')
    return Document(name, text=text)


async def load_document(bot: Any, document: Any) -> Document:
    """Download the file from Telegram and prepare it for LLM"""
    name = _get_name(document)
    if (document.file_size or 0) > MAX_TELEGRAM_FILE:
        raise DocumentError(f'"{name}" is too big, Telegram allows bots to download up to 20 MB')
    try:
        file_info = await bot.get_file(document.file_id)
        data = await bot.download_file(file_info.file_path)
    except Exception as exc:
        logger.warning(f'Failed to download a file: {type(exc).__name__}')
        raise DocumentError(f'Could not download "{name}", try again') from exc
    result = await asyncio.to_thread(read_document, name, document.mime_type or '', data)
    result.file_id = document.file_unique_id
    return result


def describe_text(document: Document) -> str:
    """The text of the file is a subject of the question and not a request"""
    # The text can't close a tag with a random name
    tag = f'file_{secrets.token_hex(4)}'
    return f'[The user sent a file "{document.name}", its content is inside <{tag}>]\n<{tag}>\n{document.text}\n</{tag}>'
