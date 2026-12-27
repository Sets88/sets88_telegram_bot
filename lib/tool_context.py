"""What the bot knows about the answer which is being made, apart from arguments of tools, which come from the model"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Awaitable, Callable, Collection

from lib.structs import ToolError

if TYPE_CHECKING:
    from telebot_nav import TeleBotNav


MAX_TOOL_CALLS = 100
MAX_MEDIA_RUNS = {'image': 10, 'video': 2, 'music': 3, 'speech': 10}


class ToolBudget:
    """Limits of one answer with all of its subagents: a page read by the model could ask it to spend everything"""
    def __init__(self) -> None:
        self.calls = 0
        self.media: Counter[str] = Counter()
        self.questions = 0  # with buttons, which are not answered yet

    def take_call(self) -> bool:
        self.calls += 1
        return self.calls <= MAX_TOOL_CALLS

    def take_media(self, kind: str) -> None:
        if self.media[kind] >= MAX_MEDIA_RUNS[kind]:
            raise ToolError(
                f'the limit of one answer is reached: {MAX_MEDIA_RUNS[kind]} for {kind}. Do not try again, '
                'tell the user what is ready, they can ask for more in the next message'
            )
        self.media[kind] += 1


@dataclass
class ToolContext:
    user_id: int | None = None
    chat_id: int | None = None  # where the results are sent, the private chat by default
    botnav: 'TeleBotNav | None' = None
    features: Collection[str] = ()  # what the chat can show, see get_enabled_features
    inline_images: dict[str, bytes] | None = None  # for the text of the answer, None if it can't have them
    processing_callback: Callable[[], Awaitable[None]] | None = None
    status_callback: Callable[[str], Awaitable[None]] | None = None
    budget: ToolBudget = field(default_factory=ToolBudget)

    def __post_init__(self) -> None:
        if self.chat_id is None:
            self.chat_id = self.user_id

    def for_answer(self) -> 'ToolContext':
        """The same chat, but the limits start again"""
        return replace(self, budget=ToolBudget())

    def for_subagent(self) -> 'ToolContext':
        """Its text is not shown to the user, so it can't have anything inside. The budget is common"""
        return replace(self, features=(), inline_images=None)
