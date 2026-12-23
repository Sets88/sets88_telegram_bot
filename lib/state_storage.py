from typing import Any

from telebot.asyncio_storage import StateMemoryStorage


class SharedStateContext:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    async def __aenter__(self) -> dict[str, Any]:
        return self.data

    async def __aexit__(self, *args: Any) -> None:
        pass


class SharedStateStorage(StateMemoryStorage):
    """
    All handlers of a user work with the same state.

    The original storage gives every handler a copy and saves it when the handler is done, so everything
    changed during a long answer was overwritten by the older copy when the answer was finished.
    """

    def get_interactive_data(self, chat_id: int, user_id: int, *args: Any, **kwargs: Any) -> SharedStateContext:
        key = self._get_key(chat_id, user_id, self.prefix, self.separator, *args, **kwargs)
        return SharedStateContext(self.data.setdefault(key, {'state': '', 'data': {}})['data'])
