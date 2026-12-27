"""Real SDK clients talk to a local server which streams answers like the providers do"""
import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Literal

import anthropic
import ollama
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from openai import AsyncOpenAI

from lib import agent_loop, llm
from lib.agents import AgentTool, AntropicWebSearchAgentTool, OpenAiWebSearchAgentTool, SubAgentTool
from lib.llm.anthropic_provider import AnthropicConverter
from lib.llm.openai_provider import OpenRouterConverter
from lib.structs import AIProvider, LLMModel, MessageRole, MessageType, ToolError, ToolParameter, ToolTargetError
from lib.tool_context import ToolContext


PROVIDERS = [AIProvider.ANTHROPIC, AIProvider.OPENAI, AIProvider.OLLAMA]


class EchoTool(AgentTool):
    type = 'function'
    providers = list(AIProvider)
    name = 'echo'
    description = 'echo'
    schema = {'text': ToolParameter(name='text', description='text', ptype=str, required=True)}

    def __init__(self, failing=False):
        self.failing = failing
        self.calls = []
        self.users = []

    async def execute(self, conversation, params, context):
        self.calls.append(params)
        self.users.append(context.user_id)
        if self.failing:
            raise ToolError('service is down')
        return f'echo {params["text"]}'


def call(text, name='echo'):
    return {'name': name, 'input': {'text': text}}


def anthropic_events(step, number):
    yield {'type': 'message_start', 'message': {
        'id': f'msg_{number}', 'type': 'message', 'role': 'assistant', 'model': 'm', 'content': [],
        'stop_reason': None, 'stop_sequence': None, 'usage': {'input_tokens': 1, 'output_tokens': 1}
    }}
    blocks = [({'type': 'thinking', 'thinking': '', 'signature': ''}, [
        {'type': 'signature_delta', 'signature': f'sig{number}'}
    ])]
    if step.get('found'):
        blocks.append(({'type': 'web_search_tool_result', 'tool_use_id': 'srv', 'content': [
            {'type': 'web_search_result', 'url': step['found'], 'title': 'x', 'encrypted_content': 'x'}
        ]}, []))
    if step.get('text'):
        blocks.append(({'type': 'text', 'text': ''}, [{'type': 'text_delta', 'text': x} for x in step['text']]))
    for index, item in enumerate(step.get('calls', [])):
        blocks.append((
            {'type': 'tool_use', 'id': f'toolu_{number}_{index}', 'name': item['name'], 'input': {}},
            [{'type': 'input_json_delta', 'partial_json': json.dumps(item['input'])}]
        ))
    for index, (block, deltas) in enumerate(blocks):
        yield {'type': 'content_block_start', 'index': index, 'content_block': block}
        for delta in deltas:
            yield {'type': 'content_block_delta', 'index': index, 'delta': delta}
        yield {'type': 'content_block_stop', 'index': index}
    reason = step.get('stop_reason') or ('tool_use' if step.get('calls') else 'end_turn')
    yield {'type': 'message_delta', 'delta': {'stop_reason': reason, 'stop_sequence': None}, 'usage': {'output_tokens': 1}}
    yield {'type': 'message_stop'}


def openai_events(step, number):
    items = [{'type': 'reasoning', 'id': f'rs_{number}', 'summary': [], 'encrypted_content': f'sig{number}'}]
    if step.get('found'):
        items.append({'type': 'web_search_call', 'id': 'ws', 'status': 'completed', 'action': {
            'type': 'search', 'query': 'movie', 'sources': [{'type': 'url', 'url': step['found']}]
        }})
    if step.get('text'):
        for text in step['text']:
            yield {
                'type': 'response.output_text.delta', 'item_id': 'x', 'output_index': 0, 'content_index': 0,
                'delta': text, 'logprobs': [], 'sequence_number': 0
            }
        items.append({
            'type': 'message', 'id': f'm_{number}', 'role': 'assistant', 'status': 'completed',
            'content': [{'type': 'output_text', 'text': ''.join(step['text']), 'annotations': []}]
        })
    for index, item in enumerate(step.get('calls', [])):
        items.append({
            'type': 'function_call', 'id': f'fc_{number}_{index}', 'call_id': f'call_{number}_{index}',
            'name': item['name'], 'arguments': item.get('raw') or json.dumps(item['input']), 'status': 'completed'
        })
    for index, item in enumerate(items):
        yield {'type': 'response.output_item.done', 'output_index': index, 'item': item, 'sequence_number': 0}
    yield {'type': 'response.completed', 'sequence_number': 0, 'response': {
        'id': 'r', 'object': 'response', 'created_at': 0, 'model': 'm', 'output': [], 'status': 'completed',
        'parallel_tool_calls': True, 'tool_choice': 'auto', 'tools': []
    }}


def ollama_events(step, number):
    for text in step.get('text') or []:
        yield {'model': 'm', 'message': {'role': 'assistant', 'content': text}, 'done': False}
    calls = [{'function': {'name': x['name'], 'arguments': x['input']}} for x in step.get('calls', [])]
    yield {'model': 'm', 'message': {'role': 'assistant', 'content': '', 'tool_calls': calls}, 'done': True}


class Server:
    """script: a list of steps, or a function which makes a step from the number of the request"""
    def __init__(self, script):
        self.script = script
        self.requests = []

    async def handle(self, request):
        body = await request.json()
        self.requests.append(body)
        number = len(self.requests) - 1
        step = self.script(number, body) if callable(self.script) else self.script[number]
        response = web.StreamResponse()
        is_ollama = request.path.endswith('/chat')
        response.content_type = 'application/x-ndjson' if is_ollama else 'text/event-stream'
        await response.prepare(request)
        events = ollama_events if is_ollama else openai_events if request.path.endswith('/responses') else anthropic_events
        for event in events(step, number):
            data = json.dumps(event)
            await response.write((f'{data}\n' if is_ollama else f'event: {event["type"]}\ndata: {data}\n\n').encode())
            if step.get('hang') and 'delta' in event.get('type', ''):
                await asyncio.sleep(30)
        return response


def make_conversation(provider, tools):
    conversation = llm.ConversationManager()
    conversation.set_model(LLMModel(provider, 'm'))
    conversation.set_config_param('tools', tools)
    conversation.set_config_param('max_tokens', 1000)
    conversation.add_message(MessageRole.USER, 'question')
    return conversation


def run(provider, script, tools=(), conversation=None, scenario=None):
    async def main():
        server = Server(script)
        app = web.Application()
        app.router.add_post('/{tail:.*}', server.handle)
        async with TestServer(app) as test_server:
            url = str(test_server.make_url('/')).rstrip('/')
            conv = conversation or make_conversation(provider, list(tools))
            conv.claude_instance = llm.ClaudeInstance()
            conv.claude_instance.client = anthropic.AsyncAnthropic(api_key='x', base_url=url, max_retries=0)
            conv.openai_instance = llm.OpenAIInstance()
            conv.openai_instance.client = AsyncOpenAI(api_key='x', base_url=url, max_retries=0)
            conv.ollama_instance = llm.OllamaInstance()
            conv.ollama_instance.client = ollama.AsyncClient(host=url)
            if scenario:
                return await scenario(conv), conv, server
            chunks = [x async for x in conv.make_request(ToolContext(user_id=1))]
            return chunks, conv, server
    return asyncio.run(main())


class RareTool(EchoTool):
    name = 'rare'
    description = 'the long description'
    summary = 'one line'
    schema = {
        **EchoTool.schema,
        'kind': ToolParameter(name='kind', description='kind', ptype=Literal['a', 'b'], required=False)
    }


def use(**kwargs):
    return {'name': 'run_tool', 'input': kwargs}


@pytest.mark.parametrize('provider', PROVIDERS)
def test_rare_tool(provider):
    tool = RareTool()
    statuses = []

    async def scenario(conversation):
        async def status(name):
            statuses.append(name)
        return [x async for x in conversation.make_request(ToolContext(user_id=1, status_callback=status))]
    chunks, conversation, server = run(provider, [
        {'calls': [{'name': 'get_tool_details', 'input': {'names': ['rare']}}]},
        {'calls': [use(name='rare', arguments={'text': 'a', 'user_id': 2})]},
        {'text': ['done']}
    ], [EchoTool(), tool], scenario=scenario)
    assert chunks[-1] == 'done' and statuses == ['get_tool_details', 'rare']
    # The model can't replace the user
    assert [x['text'] for x in tool.calls] == ['a'] and tool.users == [1]
    first = json.dumps(server.requests[0]['tools'])
    assert 'one line' in first and 'the long description' not in first and first == json.dumps(server.requests[2]['tools'])
    results = [x.content for x in conversation.messages if x.content_type == MessageType.TOOL_RESULT]
    assert 'the long description' in results[0] and '"text"' in results[0] and results[1] == 'echo a'
    # The conversation has the calls as they were made, the provider doesn't know the others
    assert [x.tool_name for x in conversation.messages if x.content_type == MessageType.TOOL_USE] == ['get_tool_details', 'run_tool']


@pytest.mark.parametrize('one_off', [False, True])
def test_claude_is_asked_to_cache(one_off):
    conversation = make_conversation(AIProvider.ANTHROPIC, [EchoTool()])
    conversation.set_config_param('one_off', one_off)
    assert ('cache_control' in AnthropicConverter(conversation).get_request_parameters(ToolContext(user_id=1))) != one_off
    for name, is_claude in (('~anthropic/claude-haiku-latest', True), ('anthropic/claude', True), ('~google/gemini', False)):
        conversation.set_model(LLMModel(AIProvider.OPENROUTER, name))
        data = OpenRouterConverter(conversation).get_request_parameters(ToolContext(user_id=1))
        assert ('extra_body' in data) == (is_claude and not one_off)


def test_wrong_calls_of_rare_tools():
    tool = RareTool()
    conversation = make_conversation(AIProvider.ANTHROPIC, [EchoTool(), tool])

    def execute(tool_name='run_tool', /, **arguments):
        call = agent_loop.ToolCall('1', tool_name, arguments)
        return asyncio.run(agent_loop.ToolGuard().run(conversation, call, ToolContext(user_id=1)))

    for arguments, error in (({}, 'text is required'), ({'text': 'a', 'kind': 'c'}, 'kind has to be one of: a, b')):
        result = execute(name='rare', arguments=arguments)
        assert result.is_error and error in result.content and 'the long description' in result.content
    assert not tool.calls
    for arguments in ({'arguments': '{"text": "a"}'}, {'text': 'a'}, {'arguments': {'text': 'a', 'kind': 'b'}}):
        assert execute(name='rare', **arguments).content == 'echo a'
    assert 'Unknown tool absent' in execute(name='absent', arguments={}).content
    assert execute(arguments={}).is_error and execute(name='run_tool', arguments={}).is_error
    assert 'available: rare' in execute('get_tool_details', names=['absent']).content

    # The model has to know that the arguments were broken, not missing
    guard = agent_loop.ToolGuard()
    for broken in ('{"text": "a "b""}', '{"text": "a', '["a"]'):
        call = agent_loop.ToolCall('1', 'run_tool', {'name': 'rare', 'arguments': broken})
        result = asyncio.run(guard.run(conversation, call, ToolContext(user_id=1)))
        assert result.is_error and 'JSON' in result.content and 'required' not in result.content
    assert not guard.refused

    guard = agent_loop.ToolGuard()
    call = agent_loop.ToolCall('1', 'run_tool', {'name': 'rare', 'arguments': {'text': 'x'}})
    results = [asyncio.run(guard.run(conversation, call, ToolContext(user_id=1))) for _ in range(2)]
    assert 'already executed' in results[1].content


@pytest.mark.parametrize('provider', PROVIDERS)
def test_parallel_tools_and_history(provider):
    tool = EchoTool()
    chunks, conv, server = run(
        provider, [{'text': ['Let me ', 'check'], 'calls': [call('a'), call('b')]}, {'text': ['Done']}], [tool]
    )
    assert chunks == ['Let me ', 'check', None, 'Done']
    assert [x['text'] for x in tool.calls] == ['a', 'b'] and tool.users[0] == 1
    assert [x.content_type.value for x in conv.messages] == [
        'text', 'text', 'tool_use', 'tool_use', 'tool_result', 'tool_result', 'text'
    ]

    second = json.dumps(server.requests[1])
    assert 'echo a' in second and 'echo b' in second
    if provider == AIProvider.OLLAMA:
        messages = server.requests[1]['messages']
        assert len(messages[-3]['tool_calls']) == 2 and messages[-1]['tool_name'] == 'echo'
    else:
        # Without its reasoning the model starts from scratch after every call
        assert 'sig0' in second
        assert server.requests[0]['tools'] == server.requests[1]['tools']

    # The next question is built from the neutral history
    conv.add_message(MessageRole.USER, 'next')
    request = conv.converters[provider].get_request_parameters(ToolContext())
    if provider == AIProvider.ANTHROPIC:
        assert [x['role'] for x in request['messages']] == ['user', 'assistant', 'user', 'assistant', 'user']
        assert [x['type'] for x in request['messages'][1]['content']] == ['text', 'tool_use', 'tool_use']
        assert [x['type'] for x in request['messages'][2]['content']] == ['tool_result', 'tool_result']
    if provider == AIProvider.OLLAMA:
        assert sum('tool_calls' in x for x in request['messages']) == 2


def test_only_reading_tools_run_at_once():
    log = []

    class SlowTool(EchoTool):
        async def execute(self, conversation, params, context):
            log.append(f'+{params["text"]}')
            await asyncio.sleep(0.05 if params['text'] == 'a' else 0.01)
            log.append(f'-{params["text"]}')
            return params['text']

    class ReadTool(SlowTool):
        name = 'read'
        parallel = True

    calls = [call('a', 'read'), call('b', 'read'), call('c'), call('d'), call('e', 'read')]
    _, conv, _ = run(AIProvider.ANTHROPIC, [{'calls': calls}, {'text': ['Done']}], [SlowTool(), ReadTool()])
    assert log == ['+a', '+b', '-b', '-a', '+c', '-c', '+d', '-d', '+e', '-e']
    # The results stay in the order of the calls
    assert [x.content for x in conv.messages if x.content_type == MessageType.TOOL_RESULT] == list('abcde')


@pytest.mark.parametrize('provider', PROVIDERS)
def test_model_which_repeats_the_same_call_is_stopped(provider):
    tool = EchoTool()

    def script(number, body):
        can_call = body.get('tool_choice') in (None, 'auto') and body.get('tools')
        return {'calls': [call('a')]} if can_call else {'text': ['Here is the answer']}

    chunks, _, server = run(provider, script, [tool])
    assert len(tool.calls) == 1
    assert chunks[-1] == 'Here is the answer'
    assert len(server.requests) == 4  # the call, two refused repeats, the answer without tools


@pytest.mark.parametrize('provider', PROVIDERS)
def test_failing_tool_is_not_called_until_the_limit(provider):
    tool = EchoTool(failing=True)

    def script(number, body):
        can_call = body.get('tool_choice') in (None, 'auto') and body.get('tools')
        return {'calls': [call(f'attempt {number}')]} if can_call else {'text': ['Sorry']}

    chunks, conv, server = run(provider, script, [tool])
    assert len(tool.calls) == agent_loop.MAX_TOOL_FAILURES
    assert chunks[-1] == 'Sorry'
    assert 'service is down' in json.dumps(server.requests[1])
    assert conv.messages[-1].content == 'Sorry'


def test_unavailable_sites_do_not_disable_the_tool():
    class SiteTool(EchoTool):
        parallel = True

        async def execute(self, conversation, params, context):
            self.calls.append(params)
            if params['text'].startswith('bad'):
                raise ToolTargetError('404')
            return 'page'

    tool = SiteTool()
    _, conv, _ = run(AIProvider.ANTHROPIC, [
        {'calls': [call(f'bad {x}') for x in range(5)]}, {'calls': [call('good')]}, {'text': ['Done']}
    ], [tool])
    assert len(tool.calls) == 6
    assert [x.content for x in conv.messages if x.content_type == MessageType.TOOL_RESULT] == ['ERROR: 404'] * 5 + ['page']


@pytest.mark.parametrize('provider,search', [
    (AIProvider.ANTHROPIC, AntropicWebSearchAgentTool), (AIProvider.OPENAI, OpenAiWebSearchAgentTool)
])
def test_addresses_found_by_search_are_known(provider, search):
    url = 'https://found.test/movie'
    known = []

    class CheckTool(EchoTool):
        async def execute(self, conversation, params, context):
            known.append(conversation.get_unknown_urls([url, 'https://other.test']))
            return 'ok'

    _, _, server = run(provider, [{'found': url, 'calls': [call('a')]}, {'text': ['Done']}], [CheckTool(), search()])
    assert known == [{'https://other.test'}]
    if provider == AIProvider.OPENAI:
        assert 'web_search_call.action.sources' in server.requests[0]['include']
        assert 'web_search_call' in json.dumps(server.requests[1]['input']) and 'sources' not in json.dumps(server.requests[1]['input'])


def test_user_always_gets_an_answer_when_the_limit_is_reached():
    tool = EchoTool()
    chunks, conv, _ = run(AIProvider.ANTHROPIC, lambda number, body: {'calls': [call(str(number))]}, [tool])
    assert len(tool.calls) == agent_loop.MAX_TOOL_ROUNDS
    assert chunks == [agent_loop.LIMIT_REACHED_TEXT] and conv.messages[-1].role == MessageRole.ASSISTANT


def test_unknown_tool_and_broken_arguments():
    tool = EchoTool()
    chunks, _, server = run(AIProvider.OPENAI, [
        {'calls': [call('a', name='missing'), {'name': 'echo', 'raw': '{"text": '}]}, {'text': ['ok']}
    ], [tool])
    assert chunks == ['ok'] and not tool.calls
    outputs = [x['output'] for x in server.requests[1]['input'] if x.get('type') == 'function_call_output']
    assert 'Unknown tool missing' in outputs[0] and 'not a valid JSON' in outputs[1]


def test_pause_turn_is_continued():
    chunks, _, server = run(AIProvider.ANTHROPIC, [
        {'text': ['Searching. '], 'stop_reason': 'pause_turn'}, {'text': ['Found']}
    ])
    assert chunks == ['Searching. ', 'Found']
    assert server.requests[1]['messages'][-1]['role'] == 'assistant'


def test_cut_answer_does_not_run_tools():
    tool = EchoTool()
    chunks, _, _ = run(AIProvider.ANTHROPIC, [
        {'text': ['Long'], 'calls': [call('a')], 'stop_reason': 'max_tokens'}
    ], [tool])
    assert not tool.calls and 'max_tokens' in chunks[-1]


class Sub(SubAgentTool):
    name = 'sub'
    agent_tools_classes = [EchoTool]


@pytest.mark.parametrize('inner,expected', [
    # It used to be "ERROR", so the model called the subagent again and again
    ([{'text': ['Which color do you want?']}], 'Which color do you want?'),
    ([{'calls': [call('a')]}, {'text': ['Made it']}], 'echo a'),
])
def test_subagent_returns_its_report(inner, expected):
    script = [{'calls': [{'name': 'sub', 'input': {'prompt': 'do it'}}]}, *inner, {'text': ['Final']}]
    conv = make_conversation(AIProvider.OLLAMA, [Sub()])
    conv.set_config_param('one_off', True)

    async def scenario(conv):
        original = conv.invoke_subagent

        def invoke():
            sub = original()
            sub.ollama_instance = conv.ollama_instance
            return sub
        conv.invoke_subagent = invoke
        return [x async for x in conv.make_request(ToolContext(user_id=1))]

    chunks, conv, server = run(AIProvider.OLLAMA, script, conversation=conv, scenario=scenario)
    assert chunks == ['Final']
    result = next(x for x in conv.messages if x.content_type == MessageType.TOOL_RESULT)
    assert expected in result.content
    # One off mode doesn't lose the question while tools are running
    assert 'question' in json.dumps(server.requests[-1])


def test_stopped_answer_is_kept_in_history():
    async def scenario(conv):
        async def consume():
            async for _ in conv.make_request(ToolContext()):
                received.set()
        received = asyncio.Event()
        task = asyncio.create_task(consume())
        await asyncio.wait_for(received.wait(), 5)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    _, conv, _ = run(AIProvider.OPENAI, [{'text': ['Partial', ' never'], 'hang': True}], scenario=scenario)
    assert conv.messages[-1].content == 'Partial'


def test_one_off_keeps_caption_with_photo():
    conv = llm.ConversationManager()
    conv.set_config_param('one_off', True)
    conv.add_message(MessageRole.USER, 'old')
    conv.add_message(MessageRole.ASSISTANT, 'answer')
    conv.add_message(MessageRole.USER, 'caption')
    conv.add_message(MessageRole.USER, 'data:,x', MessageType.IMAGE, image_id='1')
    assert [x.content for x in conv.messages] == ['caption', 'data:,x']


def test_orphaned_tool_messages_are_not_sent():
    conv = make_conversation(AIProvider.ANTHROPIC, [])
    conv.add_message(MessageRole.USER, 'x', MessageType.TOOL_RESULT, tool_call_id='lost', tool_name='echo')
    assert [x.content for x in conv.get_valid_messages()] == ['question']


def test_cached_images_survive_and_are_shared():
    conv = llm.ConversationManager()
    ids = [conv.cache_data(bytes([x])) for x in range(10)]
    sub = conv.invoke_subagent()
    assert conv.get_cached_data(ids[0]) == conv.get_cached_data(ids[0]) == b'\0'
    assert conv.get_cached_data(sub.cache_data(b'new')) == b'new'


def test_one_question():
    schema = {'type': 'object', 'properties': {}, 'additionalProperties': False}

    async def scenario(conv):
        results = []
        for params in ({}, {'schema': schema}, {}, {}, {}):
            try:
                results.append(await conv.claude_instance.ask('m', 'question', **params))
            except ValueError as exc:
                results.append(str(exc))
        return results

    results, _, server = run(AIProvider.ANTHROPIC, [
        {'text': ['{"a"', ': 1}']}, {'text': ['{}']}, {'text': ['{"a'], 'stop_reason': 'max_tokens'},
        {'text': ['{"a'], 'stop_reason': 'refusal'}, {'text': ['{"a'], 'stop_reason': 'schema_enforcement_failed'}
    ], scenario=scenario)
    assert results == [
        '{"a": 1}', '{}', '{"a', 'm gave no answer: refusal', 'm gave no answer: schema_enforcement_failed'
    ]
    assert server.requests[0]['output_config'] == {'effort': 'low'}
    assert server.requests[1]['output_config']['format'] == {'type': 'json_schema', 'schema': schema}
    assert server.requests[0]['fallbacks'] == 'default' and 'thinking' not in server.requests[0]


@pytest.mark.parametrize('text,private,is_logged', [
    ('Wi-Fi password is 12345678', False, False), ('12345678', True, False), ('12345678', False, True)
])
@pytest.mark.parametrize('failing', [False, True])
def test_secrets_of_tools_are_not_logged(caplog, text, private, is_logged, failing):
    class Tool(EchoTool):
        async def execute(self, conversation, params, context):
            if failing:
                raise ToolError('bad value 12345678')
            return 'saved 12345678'

        def is_enabled(self, conversation, context):
            return True

    tool = Tool()
    tool.private = private
    conversation = SimpleNamespace(get_tool=lambda name: tool, get_tool_names=lambda: ['echo'])
    guard = agent_loop.ToolGuard()

    async def scenario():
        for _ in range(3):  # the repeated call is refused with the previous result
            result = await guard.run(conversation, agent_loop.ToolCall('1', 'echo', {'text': text}), ToolContext())
            assert '12345678' in result.content
    with caplog.at_level(logging.INFO, logger='bot'):
        asyncio.run(scenario())
    assert guard.refused and ('12345678' in caplog.text) == is_logged
