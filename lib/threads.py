"""Threads for long blocking work

The default pool of asyncio is small and also resolves names of hosts, so a few long videos in it would stop the whole bot.
"""
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Callable


MEDIA_THREADS = ThreadPoolExecutor(16, 'media')
# Calls have their own ones: the user is waiting for every phrase
CALL_THREADS = ThreadPoolExecutor(16, 'call-media')
DOWNLOAD_THREADS = ThreadPoolExecutor(4, 'download')


async def run_stoppable(pool: ThreadPoolExecutor, timeout: float, function: Callable[..., Any], *args: Any) -> Any:
    """
    A thread can't be cancelled, so on a timeout or a cancellation it is told to stop: `function` gets an event `stop`
    and has to finish soon after it is set
    """
    stop = threading.Event()
    try:
        async with asyncio.timeout(timeout):
            return await asyncio.get_running_loop().run_in_executor(pool, lambda: function(*args, stop=stop))
    finally:
        stop.set()


class QueueFull(Exception):
    pass


class UserSlots:
    """How many jobs of one user are executed at once, the others wait"""
    def __init__(self, running: int, waiting: int) -> None:
        self.running = running
        self.waiting = waiting
        self._users: dict[int, tuple[asyncio.Semaphore, list[int]]] = {}

    @asynccontextmanager
    async def take(self, user_id: int) -> AsyncGenerator[None, None]:
        semaphore, count = self._users.setdefault(user_id, (asyncio.Semaphore(self.running), [0]))
        if count[0] >= self.running + self.waiting:
            raise QueueFull
        count[0] += 1
        try:
            async with semaphore:
                yield
        finally:
            count[0] -= 1
            if not count[0]:
                self._users.pop(user_id, None)
