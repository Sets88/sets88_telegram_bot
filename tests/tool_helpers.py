from dataclasses import fields
from typing import Any

from lib.tool_context import ToolContext


def split(params: dict[str, Any]) -> tuple[dict[str, Any], ToolContext]:
    """Arguments of the model and everything else, which tools get apart from them"""
    names = {x.name for x in fields(ToolContext)}
    return (
        {key: value for key, value in params.items() if key not in names},
        ToolContext(**{key: value for key, value in params.items() if key in names})
    )
