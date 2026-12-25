"""Text of web pages for models. Scripts are not executed, but the data they use is often in the page itself"""
import asyncio
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from markdownify import MarkdownConverter

from lib.web_client import WebError, open_web_client
from lib.web_state import get_embedded_data


MAX_FILE_SIZE = 5 * 1024 * 1024
MAX_HTML_SIZE = 3 * 1024 * 1024
MAX_TEXT = 100_000
MAX_EMBEDDED_DATA = 40_000
# A shorter page probably gets its content from scripts
SHORT_TEXT = 600

USELESS_TAGS = [
    'script', 'style', 'noscript', 'template', 'svg', 'img', 'picture', 'video', 'audio', 'iframe', 'canvas', 'nav', 'footer',
    'button', 'input', 'select', 'textarea', 'dialog'
]
TEXT_TYPES = ('json', 'xml', 'javascript', 'yaml', 'csv')


def _get_header(soup: BeautifulSoup, url: str) -> list[str]:
    def get_meta(*names: str) -> str:
        for name in names:
            tag = soup.find('meta', attrs={'property': name}) or soup.find('meta', attrs={'name': name})
            if tag and str(tag.get('content') or '').strip():
                return ' '.join(str(tag['content']).split())
        return ''

    title = ' '.join(soup.title.get_text().split()) if soup.title else ''
    picture = get_meta('og:image', 'twitter:image')
    fields = {
        'Address': url, 'Title': title or get_meta('og:title'), 'Description': get_meta('og:description', 'description'),
        'Main picture': urljoin(url, picture) if picture else ''
    }
    return [f'{name}: {value}' for name, value in fields.items() if value]


def html_to_text(html: bytes | str, url: str, charset: str | None = None) -> str:
    soup = BeautifulSoup(html, 'lxml', from_encoding=charset if isinstance(html, bytes) else None)
    header = _get_header(soup, url)
    scripts = [x.extract() for x in soup.find_all('script')]

    for tag in soup.find_all(USELESS_TAGS):
        tag.decompose()
    # React sends ready parts of the page in hidden blocks "S:0" and moves them to their places by a script
    for tag in soup.select('[hidden]:not([id^="S:"]), [aria-hidden="true"]'):
        tag.decompose()
    for link in soup.find_all('a', href=True):
        try:
            link['href'] = urljoin(url, str(link['href']))
        except ValueError:
            del link['href']
        if not str(link.get('href', '')).startswith(('http://', 'https://')):
            link.unwrap()

    body = soup.body or soup
    try:
        text = MarkdownConverter(heading_style='ATX', escape_underscores=False, escape_asterisks=False).convert_soup(body)
    except RecursionError:
        text = body.get_text('\n')
    lines = [x.rstrip() for x in text.split('\n')]
    text = '\n'.join(x for i, x in enumerate(lines) if x or (i and lines[i - 1])).strip()

    if len(body.get_text(' ', strip=True)) < SHORT_TEXT:
        embedded = get_embedded_data(scripts, MAX_EMBEDDED_DATA)
        if embedded:
            text += f'\n\nData for the scripts of the page:\n{embedded}'
        else:
            text += (
                '\n\n[There is almost no text on this page. Maybe it is made by scripts, which are not executed here: '
                'if you need it, look for the same information on another site, do not guess it]'
            )
    return '\n'.join(header) + '\n\n' + text.strip()


async def load_page(url: str) -> str:
    async with open_web_client('text/html,application/xhtml+xml,text/*;q=0.9,application/json;q=0.9,*/*;q=0.5') as client:
        page = await client.download(url, MAX_FILE_SIZE, MAX_HTML_SIZE)
    if page.is_html:
        text = await asyncio.to_thread(html_to_text, page.data, page.url, page.charset)
    elif page.content_type.startswith('text/') or any(x in page.content_type for x in TEXT_TYPES) or not page.content_type:
        try:
            text = page.data.decode(page.charset or 'utf-8', 'replace')
        except LookupError:
            text = page.data.decode('utf-8', 'replace')
    else:
        raise WebError(f'it is not a text but a file of the type {page.content_type}')
    if len(text) > MAX_TEXT or page.is_cut:
        text = text[:MAX_TEXT] + '\n[The page is longer, only its beginning is here]'
    # Half of an emoji from JSON of the page can't be sent to a model and would break all next answers too
    return text.encode('utf-8', 'replace').decode('utf-8')
