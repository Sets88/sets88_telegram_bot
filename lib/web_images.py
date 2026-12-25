"""Pictures from the internet for the answers of the bot"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.parse import urljoin

from bs4 import BeautifulSoup, SoupStrainer
from PIL import Image, ImageOps

from lib.web_client import WebError, open_web_client


MAX_IMAGE_SIZE = 15 * 1024 * 1024
MAX_PAGE_SIZE = 1024 * 1024
MAX_PIXELS = 50_000_000
MAX_SIDE = 1280  # there may be many of them in one message

PICTURE_FIELDS = {'og:image', 'og:image:url', 'og:image:secure_url', 'twitter:image'}

# A decoded picture may take 200 MB, so only a few of them are in memory at once, for all users
_decoders = ThreadPoolExecutor(max_workers=2, thread_name_prefix='pictures')


def find_page_image(page: str, url: str) -> str | None:
    """The main picture of a page, like a poster on the page of a movie"""
    for tag in BeautifulSoup(page, 'lxml', parse_only=SoupStrainer('meta')).find_all('meta'):
        names = {str(tag.get(x) or '').strip().lower() for x in ('property', 'name')}
        content = str(tag.get('content') or '').strip()
        if content and names & PICTURE_FIELDS:
            return urljoin(url, content)
    return None


def _reduce_depth(image: Image.Image) -> Image.Image:
    """Pillow cuts 16-bit shades of gray at 255 instead of scaling them, so the picture becomes white"""
    if image.mode == 'I' or image.mode.startswith('I;16'):
        return image.convert('I').point(lambda x: x * (1 / 256)).convert('L')
    return image


def prepare_image(data: bytes) -> bytes:
    """Telegram gets a small JPEG whatever the format was"""
    try:
        image = Image.open(BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise WebError('the picture is too big')
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        # The result has no EXIF. It is done after resizing, a big picture would take twice as much memory
        image = _reduce_depth(ImageOps.exif_transpose(image))
        if image.mode != 'RGB':
            image = image.convert('RGBA')
            background = Image.new('RGB', image.size, 'white')
            background.paste(image, mask=image.getchannel('A'))
            image = background
        result = BytesIO()
        image.save(result, 'JPEG', quality=88)
        return result.getvalue()
    except WebError:
        raise
    except Exception as exc:
        raise WebError('it is not a picture or its format is not supported') from exc


async def load_image(url: str) -> bytes:
    """The address may lead to a picture or to a page with it"""
    async with open_web_client('image/*,text/html;q=0.9,*/*;q=0.5') as client:
        result = await client.download(url, MAX_IMAGE_SIZE, MAX_PAGE_SIZE)
        if result.is_html:
            image_url = await asyncio.to_thread(find_page_image, result.data.decode('utf-8', 'replace'), result.url)
            if not image_url:
                raise WebError('it is a page without a main picture, find an address of the picture itself')
            result = await client.download(image_url, MAX_IMAGE_SIZE, MAX_PAGE_SIZE)
            if result.is_html:
                raise WebError('the picture of this page is not available')
    return await asyncio.get_running_loop().run_in_executor(_decoders, prepare_image, result.data)
