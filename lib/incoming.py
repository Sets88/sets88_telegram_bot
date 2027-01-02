"""Messages which are on their way to a conversation.

Telegram sends forwarded messages separately from the comment to them, and the comment comes first. So the answer has to wait
until everything that was sent together is downloaded and added to the conversation.
Live calls don't use it: messages sent during a call get to its model at once
"""
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import monotonic
from typing import Iterator


MESSAGE_PAUSE = 1.0  # seconds without new messages before the answer
ALBUM_PAUSE = 3.0
MAX_WAIT = 60.0
SENT_TOGETHER = 2  # seconds between the dates of a comment and of what was forwarded with it
CHECK_INTERVAL = 0.05


@dataclass(eq=False)
class Arrival:
    date: int = 0  # when it was sent, by the clock of Telegram
    is_missed: bool = False  # the answer has not waited for it, so it needs its own one
    is_late: bool = False  # the question which it belongs to doesn't wait anymore, but the next ones have to wait for it
    # Added to the conversation and not answered yet, the list is common for everything sent together
    message_ids: list[str] = field(default_factory=list)


class IncomingMessages:
    def __init__(self) -> None:
        self.loading: set[Arrival] = set()
        self.asking: set[Arrival] = set()  # they are in the conversation and wait for the answer
        self.quiet_time = 0.0  # when everything sent together should have come
        self.message_ids: list[str] = []  # of what is being sent together now
        self.asked_date: int | None = None  # of the last question which doesn't wait for anything else
        self.is_answering = False

    @contextmanager
    def receive(self, pause: float, date: int = 0, is_album: bool = False, is_silent: bool = False) -> Iterator[Arrival]:
        """Wraps the work from the arrival of a message until it is in the conversation, `pause` is for the next ones.

        A silent message doesn't request the answer by itself. If its comment is already being answered, nobody else would do it
        """
        if not self.loading and not self.asking and monotonic() >= self.quiet_time:
            self.message_ids = []
        # Updates can be late, so the date is compared. An album sent later on its own waits for the question of the user
        is_sent_with_question = self.asked_date is not None and date <= self.asked_date + SENT_TOGETHER
        arrival = Arrival(
            date, is_late=is_album and is_sent_with_question or is_silent and self.is_answering, message_ids=self.message_ids
        )
        self.loading.add(arrival)
        self.quiet_time = max(self.quiet_time, monotonic() + pause)
        try:
            yield arrival
        finally:
            self.loading.discard(arrival)

    @contextmanager
    def ask(self, arrival: Arrival) -> Iterator[None]:
        """Wraps the time from the end of `receive` to the answer"""
        self.asking.add(arrival)
        try:
            yield
        finally:
            self.asking.discard(arrival)

    @contextmanager
    def answer(self) -> Iterator[None]:
        """Everything that is in the conversation gets the answer now, even if it fails nobody waits for it anymore"""
        for arrival in self.loading | self.asking:
            arrival.message_ids.clear()
        self.is_answering = True
        try:
            yield
        finally:
            self.is_answering = False

    def get_waiting_ids(self) -> set[str]:
        """Messages which will be answered without any action of the user"""
        return {x for arrival in self.loading | self.asking for x in arrival.message_ids}

    def has_missed(self) -> bool:
        return any(x.is_missed for x in self.loading)

    async def wait_for_all(self, arrival: Arrival) -> None:
        """What is not loaded in time becomes missed. Next questions don't wait for it, only the other missed messages do"""
        try:
            await self._wait(arrival)
        finally:
            self.asked_date = max(self.asked_date or 0, arrival.date)

    async def _wait(self, arrival: Arrival) -> None:
        deadline = monotonic() + MAX_WAIT
        while True:
            pending = [x for x in self.loading if arrival.is_missed or not x.is_missed]
            if not pending and monotonic() >= self.quiet_time:
                return
            if monotonic() >= deadline:
                for item in pending:
                    item.is_missed = True
                return
            await asyncio.sleep(CHECK_INTERVAL)
