"""
Rarely used tools don't take place in every request: the model sees one line about each of them (AgentTool.summary),
asks for the details when it needs a tool, and runs it with run_tool. The details stay in the conversation.

It works with all providers, and the set of tools doesn't change during a conversation, so it can be cached.
"""
from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, Any, Literal, get_args

from lib.agents import AgentTool
from lib.structs import AIProvider, ToolError, ToolParameter
from lib.tool_context import ToolContext

if TYPE_CHECKING:
    from lib.llm.conversation import ConversationManager


def get_type_data(ptype: type) -> tuple[str, tuple[str] | None]:
    if ptype == str:
        return "string", None
    elif ptype == int:
        return "integer", None
    elif ptype == float:
        return "number", None
    elif ptype == bool:
        return "boolean", None
    elif ptype == list[str]:
        return "array", None
    elif ptype == dict:
        return "object", None
    elif hasattr(ptype, '__origin__') and ptype.__origin__ == Literal:
        return 'string', list(get_args(ptype))


def get_tool_parameters(tool: AgentTool, describe_enum: bool = False) -> dict[str, Any]:
    """JSON schema of the tool's arguments"""
    properties: dict[str, Any] = {}

    for key, value in (tool.schema or {}).items():
        ptype, enum_list = get_type_data(value.ptype)
        properties[key] = {'type': ptype, 'description': value.description}
        if ptype == 'array':
            properties[key]['items'] = {'type': 'string'}
        if ptype == 'object':
            properties[key]['additionalProperties'] = True
        if enum_list:
            properties[key]['enum'] = enum_list
            if describe_enum:
                properties[key]['description'] = f"{value.description} Possible values: {', '.join(enum_list)}"

    return {
        'type': 'object',
        'properties': properties,
        'required': [key for key, value in (tool.schema or {}).items() if value.required]
    }


def describe_tool(tool: AgentTool, conversation: 'ConversationManager', context: ToolContext) -> str:
    tool = tool.for_request(conversation, context)
    schema = json.dumps(get_tool_parameters(tool), ensure_ascii=False)
    return f'{tool.name}: {tool.description}\nJSON schema of its arguments: {schema}'


def get_rare_tools(conversation: 'ConversationManager', context: ToolContext) -> list[AgentTool]:
    return [x for x in conversation.config.tools or [] if x.summary and x.is_enabled(conversation, context)]


class ToolDetailsAgentTool(AgentTool):
    type = 'function'
    providers = list(AIProvider)
    name = 'get_tool_details'
    description = (
        'You also have the tools listed below, they are as real as the others, only their arguments are not shown here. '
        'Never say that you can not do something if one of them can. When you need one, get its details with this function, '
        'then run it with run_tool. If the details are already in this conversation, run it at once. '
        'Do not tell the user about these steps. Tools:'
    )
    schema = {
        'names': ToolParameter(name='names', description='Names from the list', ptype=list[str], required=True)
    }
    parallel = True

    async def execute(self, conversation: 'ConversationManager', params: dict[str, Any], context: ToolContext) -> str:
        names = params.get('names')
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not names:
            raise ToolError('names must be a list of names')
        tools = {x.name: x for x in get_rare_tools(conversation, context)}
        details = []
        for name in names:
            if name in tools:
                details.append(describe_tool(tools[name], conversation, context))
                continue
            part = next(filter(None, (x.describe_part(str(name), context) for x in tools.values())), None)
            if not part:
                raise ToolError(f'there is no {name}, available: {", ".join(tools)}')
            details.append(part)
        return '\n\n'.join(details)


class RunToolAgentTool(AgentTool):
    """Only for the model: the agent loop runs the tool itself instead of it, see `unwrap_call`"""
    type = 'function'
    providers = list(AIProvider)
    name = 'run_tool'
    description = 'Runs a tool from the list of get_tool_details, get its details first'

    async def execute(self, conversation: 'ConversationManager', params: dict[str, Any], context: ToolContext) -> str:
        raise ToolError('name of a tool from the list of get_tool_details is required')


CATALOG_TOOLS: dict[str, AgentTool] = {x.name: x for x in (ToolDetailsAgentTool(), RunToolAgentTool())}


def add_catalog(tools: list[AgentTool], conversation: 'ConversationManager', context: ToolContext) -> list[AgentTool]:
    """Tools of a request: the rare ones are replaced with their list"""
    rare = [x for x in tools if x.summary]
    if not rare:
        return tools
    details, run = (copy.copy(x) for x in CATALOG_TOOLS.values())
    details.description = '\n'.join([
        details.description, *(f'- {x.name}: {x.get_summary(conversation, context)}' for x in rare)
    ])
    run.schema = {
        'name': ToolParameter(name='name', description='Name of the tool', ptype=Literal[tuple(x.name for x in rare)], required=True),
        'arguments': ToolParameter(name='arguments', description='Its arguments', ptype=dict, required=True)
    }
    return [*(x for x in tools if not x.summary), details, run]


def parse_arguments(raw: str | None) -> tuple[dict[str, Any], str | None]:
    try:
        arguments = json.loads(raw) if raw else {}
    except ValueError as exc:
        return {}, f'arguments are not a valid JSON: {exc}'
    if not isinstance(arguments, dict):
        return {}, 'arguments must be a JSON object'
    return arguments, None


def unwrap_call(name: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any], str | None]:
    """What is really called by run_tool, and what is wrong with the arguments"""
    if name != RunToolAgentTool.name or not isinstance(arguments.get('name'), str):
        return name, arguments, None
    # Some models forget to put the arguments inside
    inner = arguments.get('arguments', {x: y for x, y in arguments.items() if x != 'name'})
    if inner is not None and not isinstance(inner, str):
        inner = json.dumps(inner)
    return arguments['name'], *parse_arguments(inner)


def check_arguments(
    tool: AgentTool, arguments: dict[str, Any], conversation: 'ConversationManager', context: ToolContext
) -> str | None:
    """Providers don't check arguments of run_tool. An error has the details, so the next attempt is right"""
    schema = get_tool_parameters(tool.for_request(conversation, context))
    problems = [f'{x} is required' for x in schema['required'] if arguments.get(x) is None]
    problems += [
        f'{key} has to be one of: {", ".join(x["enum"])}' for key, x in schema['properties'].items()
        if 'enum' in x and arguments.get(key) is not None and arguments[key] not in x['enum']
    ]
    if not problems:
        return None
    return f'ERROR: wrong arguments: {"; ".join(problems)}.\n{describe_tool(tool, conversation, context)}'
