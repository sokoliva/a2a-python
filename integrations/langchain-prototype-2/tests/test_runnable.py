"""to_a2a with plain LangChain Runnables (LCEL chains, chat models, lambdas).

These go through the real a2a-sdk server and client like the graph tests.
"""

from __future__ import annotations

import uuid
import warnings

from typing import Any

import pytest

from a2a_langchain import (
    RESPONSE_ARTIFACT_NAME,
    A2AServerConfig,
    A2ATool,
    RunnableNotSupportedError,
    infer_input_mapper,
    last_text_input,
    messages_input,
    runnable_as_graph,
    to_a2a,
)
from a2a_langchain.runnable import as_graph
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel,
)
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langgraph.checkpoint.memory import InMemorySaver

from a2a.client import ClientConfig, create_client
from a2a.types import (
    Message,
    Part,
    Role,
    SendMessageRequest,
    TaskState,
)
from tests.conftest import AGENT_URL, build_booking_graph, client_config
from tests.test_server import reply_text, send, text


def recall_chain() -> Any:
    """An LCEL chain whose reply lists every user message it was given.

    It proves the server passes the earlier turns back in, since the chain
    itself remembers nothing between calls.
    """

    def recall(messages: list[BaseMessage]) -> str:
        users = [m.text for m in messages if isinstance(m, HumanMessage)]
        return f'You said: {" | ".join(users)}'

    prompt = ChatPromptTemplate.from_messages(
        [('system', 'Be brief.'), MessagesPlaceholder('messages')]
    )
    return prompt | RunnableLambda(lambda p: recall(p.to_messages()))


async def test_lcel_chain_gets_conversation_memory(make_client: Any) -> None:
    http = make_client(recall_chain())

    first, _ = await send(http, text('Which city?'))
    second, _ = await send(http, text('Paris'), context_id=first.context_id)
    other, _ = await send(http, text('Rome'))

    assert first.status.state == TaskState.TASK_STATE_COMPLETED
    assert reply_text(first) == 'You said: Which city?'
    assert reply_text(second) == 'You said: Which city? | Paris'
    assert reply_text(other) == 'You said: Rome'


async def test_chain_that_takes_a_string(make_client: Any) -> None:
    summarize = RunnableLambda(lambda t: f'Summary: {t[:12]}...')
    http = make_client(summarize, input_mapper=last_text_input)

    task, _ = await send(http, text('A very long article about A2A.'))

    assert reply_text(task) == 'Summary: A very long ...'


@pytest.mark.parametrize(
    ('output', 'expected'),
    [
        ('plain string', 'plain string'),
        (AIMessage('a message'), 'a message'),
        ({'output': 'agent executor style'}, 'agent executor style'),
        ({'messages': [AIMessage('a messages dict')]}, 'a messages dict'),
    ],
)
async def test_common_output_types(
    make_client: Any, output: Any, expected: str
) -> None:
    http = make_client(RunnableLambda(lambda _: output))

    task, _ = await send(http, text('hi'))

    assert reply_text(task) == expected


async def test_custom_output_mapper(make_client: Any) -> None:
    http = make_client(
        RunnableLambda(lambda _: {'answer': 'from a custom key'}),
        output_mapper=lambda out: AIMessage(out['answer']),
    )

    task, _ = await send(http, text('hi'))

    assert reply_text(task) == 'from a custom key'


async def test_chat_model_tokens_stream_from_a_chain(make_client: Any) -> None:
    chain = (
        ChatPromptTemplate.from_messages([MessagesPlaceholder('messages')])
        | GenericFakeChatModel(messages=iter([AIMessage('one two three')]))
        | StrOutputParser()
    )
    http = make_client(chain, A2AServerConfig(stream_tokens=True))
    client = await create_client(
        AGENT_URL, client_config=ClientConfig(httpx_client=http)
    )
    request = SendMessageRequest(
        message=Message(
            role=Role.ROLE_USER,
            message_id=str(uuid.uuid4()),
            parts=[Part(text='hi')],
        )
    )

    chunks = [
        event.artifact_update
        async for event in client.send_message(request)
        if event.HasField('artifact_update')
    ]

    assert len(chunks) > 2
    assert chunks[-1].last_chunk
    assert chunks[0].artifact.name == RESPONSE_ARTIFACT_NAME


async def test_a2a_tool_can_call_a_chain(make_client: Any) -> None:
    tool = await A2ATool.from_card_url(
        AGENT_URL, client_config(make_client(recall_chain()))
    )

    first = await tool.ainvoke({'message': 'Which city?'})
    second = await tool.ainvoke({'message': 'Paris'})

    assert first == 'You said: Which city?'
    # A2ATool reuses the remote contextId, so the chain sees both turns.
    assert second == 'You said: Which city? | Paris'


def test_graphs_pass_through_unchanged() -> None:
    graph = build_booking_graph()

    assert as_graph(graph) is graph


def test_mappers_are_rejected_for_graphs() -> None:
    with pytest.raises(ValueError, match='only to plain Runnables'):
        as_graph(build_booking_graph(), input_mapper=last_text_input)


def test_card_name_comes_from_the_runnable() -> None:
    chain = RunnableLambda(lambda _: 'x').with_config(run_name='summarizer')

    app = to_a2a(chain, url=AGENT_URL, description='Summarizes text')
    graph = runnable_as_graph(chain)

    assert graph.name == 'summarizer'
    assert app is not None


# --- Fixes for the caveats found in review ---------------------------------


def agent_returning_full_history(inp: dict[str, Any]) -> dict[str, Any]:
    """Like a legacy agent: returns the conversation plus its internal steps."""
    tool_call = {'name': 'lookup', 'args': {}, 'id': 'call-1'}
    return {
        'messages': [
            *inp['messages'],
            AIMessage('', tool_calls=[tool_call]),
            ToolMessage('internal result', tool_call_id='call-1'),
            AIMessage('final answer'),
        ]
    }


async def test_only_the_final_reply_is_stored_by_default() -> None:
    graph = runnable_as_graph(
        RunnableLambda(agent_returning_full_history),
        input_mapper=messages_input,
    ).copy(update={'checkpointer': InMemorySaver()})
    thread = RunnableConfig(configurable={'thread_id': 't'})

    await graph.ainvoke({'messages': [HumanMessage('q1')]}, thread)
    out = await graph.ainvoke({'messages': [HumanMessage('q2')]}, thread)

    assert [(m.type, m.text) for m in out['messages']] == [
        ('human', 'q1'),
        ('ai', 'final answer'),
        ('human', 'q2'),
        ('ai', 'final answer'),
    ]


async def test_keep_all_messages_stores_internal_steps() -> None:
    graph = runnable_as_graph(
        RunnableLambda(agent_returning_full_history),
        input_mapper=messages_input,
        keep_all_messages=True,
    ).copy(update={'checkpointer': InMemorySaver()})
    thread = RunnableConfig(configurable={'thread_id': 't'})

    out = await graph.ainvoke({'messages': [HumanMessage('q1')]}, thread)

    assert any(isinstance(m, ToolMessage) for m in out['messages'])


def test_runnable_with_its_own_history_is_rejected() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        wrapped = RunnableWithMessageHistory(
            RunnableLambda(lambda _: 'hi'),
            lambda _: InMemoryChatMessageHistory(),
            input_messages_key='messages',
        )

    with pytest.raises(RunnableNotSupportedError, match='own history'):
        to_a2a(wrapped, url=AGENT_URL, name='t', description='d')


async def test_max_history_messages_limits_what_the_runnable_sees() -> None:
    seen: list[int] = []

    def count(inp: dict[str, Any]) -> str:
        seen.append(len(inp['messages']))
        return 'ok'

    graph = runnable_as_graph(
        RunnableLambda(count).with_types(input_type=dict[str, Any]),
        input_mapper=messages_input,
        max_history_messages=3,
    ).copy(update={'checkpointer': InMemorySaver()})
    thread = RunnableConfig(configurable={'thread_id': 't'})

    for i in range(4):
        out = await graph.ainvoke({'messages': [HumanMessage(f'm{i}')]}, thread)

    assert seen == [1, 3, 3, 3]
    # The full conversation is still stored.
    assert len(out['messages']) == 8


def test_max_history_messages_must_be_positive() -> None:
    with pytest.raises(ValueError, match='at least 1'):
        runnable_as_graph(RunnableLambda(lambda _: 'x'), max_history_messages=0)


@pytest.mark.parametrize(
    ('runnable', 'expected_input'),
    [
        (
            ChatPromptTemplate.from_messages([MessagesPlaceholder('messages')]),
            {'messages': [HumanMessage('hi')]},
        ),
        (ChatPromptTemplate.from_template('Summarize: {text}'), {'text': 'hi'}),
        (RunnableLambda(lambda x: x), [HumanMessage('hi')]),
        (
            RunnableLambda(lambda x: x).with_types(input_type=str),
            'hi',
        ),
    ],
)
def test_input_is_inferred_from_the_schema(
    runnable: Any, expected_input: Any
) -> None:
    mapper = infer_input_mapper(runnable)

    assert mapper([HumanMessage('hi')]) == expected_input


def test_several_prompt_variables_fail_at_setup_with_a_hint() -> None:
    prompt = ChatPromptTemplate.from_template('{question} about {topic}')

    with pytest.raises(RunnableNotSupportedError, match='input_mapper') as e:
        to_a2a(prompt, url=AGENT_URL, name='t', description='d')

    assert "['question', 'topic']" in str(e.value)


async def test_prompt_with_one_variable_works_end_to_end(
    make_client: Any,
) -> None:
    chain = ChatPromptTemplate.from_template(
        'Summarize: {text}'
    ) | RunnableLambda(lambda p: f'Got: {p.to_string()}')
    http = make_client(chain)

    task, _ = await send(http, text('A2A article'))

    assert reply_text(task) == 'Got: Human: Summarize: A2A article'
