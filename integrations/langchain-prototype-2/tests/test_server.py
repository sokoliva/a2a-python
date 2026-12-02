"""End-to-end tests for `to_a2a` through the real a2a-sdk client and server."""

from __future__ import annotations

import asyncio
import uuid

from typing import Any

import pytest

from a2a_langchain import RESPONSE_ARTIFACT_NAME, A2AServerConfig
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel,
)
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from a2a.client import ClientConfig, create_client
from a2a.helpers import get_artifact_text, get_message_text, new_data_part
from a2a.types import (
    CancelTaskRequest,
    GetTaskRequest,
    Message,
    Part,
    Role,
    SendMessageConfiguration,
    SendMessageRequest,
    Task,
    TaskState,
)
from tests.conftest import (
    AGENT_URL,
    STREAMED_REPLY,
    WordByWordModel,
    build_booking_graph,
    build_echo_graph,
    build_failing_graph,
    build_slow_graph,
)


async def send(  # noqa: PLR0913
    http: Any,
    parts: list[Part],
    *,
    context_id: str = '',
    task_id: str = '',
    streaming: bool = True,
    return_immediately: bool = False,
) -> tuple[Task, list[str]]:
    """Sends one message; returns the final task and WORKING status texts."""
    client = await create_client(
        AGENT_URL,
        client_config=ClientConfig(httpx_client=http, streaming=streaming),
    )
    request = SendMessageRequest(
        message=Message(
            role=Role.ROLE_USER,
            message_id=str(uuid.uuid4()),
            parts=parts,
            context_id=context_id,
            task_id=task_id,
        ),
        configuration=SendMessageConfiguration(
            return_immediately=return_immediately
        ),
    )
    task_ref: str | None = None
    progress: list[str] = []
    async for event in client.send_message(request):
        if event.HasField('task'):
            task_ref = event.task.id
        if event.HasField('status_update'):
            task_ref = task_ref or event.status_update.task_id
            status = event.status_update.status
            if status.state == TaskState.TASK_STATE_WORKING and status.HasField(
                'message'
            ):
                progress.append(get_message_text(status.message))
    assert task_ref is not None
    return await get_task(http, task_ref), progress


async def get_task(http: Any, task_id: str) -> Task:
    client = await create_client(
        AGENT_URL, client_config=ClientConfig(httpx_client=http)
    )
    return await client.get_task(GetTaskRequest(id=task_id))


def text(value: str) -> list[Part]:
    return [Part(text=value)]


def reply_text(task: Task) -> str:
    return '\n'.join(
        get_artifact_text(a)
        for a in task.artifacts
        if a.name == RESPONSE_ARTIFACT_NAME
    )


@pytest.mark.parametrize('streaming', [True, False])
async def test_reply_and_progress(make_client: Any, streaming: bool) -> None:
    http = make_client(build_echo_graph())

    task, progress = await send(http, text('hi'), streaming=streaming)
    task = await get_task(http, task.id)

    assert task.status.state == TaskState.TASK_STATE_COMPLETED
    assert reply_text(task) == 'echo: hi (turn 1)'
    if streaming:
        assert 'Thinking...' in progress


async def test_context_id_keeps_conversation_memory(make_client: Any) -> None:
    http = make_client(build_echo_graph())

    first, _ = await send(http, text('one'))
    second, _ = await send(http, text('two'), context_id=first.context_id)
    other, _ = await send(http, text('three'))

    second = await get_task(http, second.id)
    other = await get_task(http, other.id)
    assert reply_text(second) == 'echo: two (turn 2)'
    assert reply_text(other) == 'echo: three (turn 1)'


async def test_interrupt_round_trip_with_text_answer(make_client: Any) -> None:
    http = make_client(build_booking_graph())

    task, _ = await send(http, text('Paris'))
    task = await get_task(http, task.id)
    assert task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
    assert get_message_text(task.status.message) == 'Which dates?'
    interrupt_artifact = next(
        a for a in task.artifacts if a.name == 'Interrupt'
    )
    data = interrupt_artifact.parts[0].data.struct_value
    assert data.fields['value'].struct_value.fields[
        'question'
    ].string_value == ('Which dates?')
    assert data.fields['id'].string_value

    resumed, _ = await send(
        http, text('Dec 3-7'), context_id=task.context_id, task_id=task.id
    )
    resumed = await get_task(http, resumed.id)
    assert resumed.status.state == TaskState.TASK_STATE_COMPLETED
    assert reply_text(resumed) == 'Booked Paris for Dec 3-7'


async def test_interrupt_resume_with_data_part(make_client: Any) -> None:
    http = make_client(build_booking_graph())
    task, _ = await send(http, text('Rome'))

    resumed, _ = await send(
        http,
        [new_data_part({'resume': 'May 1-2'})],
        context_id=task.context_id,
        task_id=task.id,
    )
    resumed = await get_task(http, resumed.id)
    assert reply_text(resumed) == 'Booked Rome for May 1-2'


async def test_waiting_task_without_answer_stays_input_required(
    make_client: Any,
) -> None:
    http = make_client(build_booking_graph())
    task, _ = await send(http, text('Oslo'))

    again, _ = await send(
        http,
        [new_data_part({'unrelated': True})],
        context_id=task.context_id,
        task_id=task.id,
    )
    again = await get_task(http, again.id)
    assert again.status.state == TaskState.TASK_STATE_INPUT_REQUIRED


async def test_failure_hides_exception_details(make_client: Any) -> None:
    http = make_client(build_failing_graph())

    task, _ = await send(http, text('hi'))
    task = await get_task(http, task.id)

    assert task.status.state == TaskState.TASK_STATE_FAILED
    message = get_message_text(task.status.message)
    assert 'error id' in message
    assert 'secret internal detail' not in message


async def test_concurrent_request_on_same_context_is_rejected(
    make_client: Any,
) -> None:
    http = make_client(build_slow_graph(1.0))
    context_id = str(uuid.uuid4())

    first = asyncio.create_task(send(http, text('a'), context_id=context_id))
    await asyncio.sleep(0.3)
    second, _ = await send(http, text('b'), context_id=context_id)
    first_task, _ = await first

    second = await get_task(http, second.id)
    first_task = await get_task(http, first_task.id)
    assert second.status.state == TaskState.TASK_STATE_REJECTED
    assert first_task.status.state == TaskState.TASK_STATE_COMPLETED


async def test_cancel_stops_the_run(make_client: Any) -> None:
    http = make_client(build_slow_graph(5.0))
    client = await create_client(
        AGENT_URL, client_config=ClientConfig(httpx_client=http)
    )

    # Non-streaming: httpx's ASGITransport buffers a streamed response until
    # the run ends, so a streaming send would not return before completion.
    task, _ = await send(
        http, text('go'), streaming=False, return_immediately=True
    )
    assert task.status.state in (
        TaskState.TASK_STATE_SUBMITTED,
        TaskState.TASK_STATE_WORKING,
    )
    canceled = await client.cancel_task(CancelTaskRequest(id=task.id))

    assert canceled.status.state == TaskState.TASK_STATE_CANCELED


async def test_token_streaming_is_opt_in(make_client: Any) -> None:
    def answer(state: MessagesState) -> dict[str, Any]:
        model = GenericFakeChatModel(
            messages=iter([AIMessage(content='one two three')])
        )
        return {'messages': [model.invoke(state['messages'])]}

    graph = (
        StateGraph(MessagesState)
        .add_node('answer', answer)
        .add_edge(START, 'answer')
        .add_edge('answer', END)
        .compile()
    )
    http = make_client(graph, A2AServerConfig(stream_tokens=True))
    client = await create_client(
        AGENT_URL, client_config=ClientConfig(httpx_client=http)
    )
    request = SendMessageRequest(
        message=Message(
            role=Role.ROLE_USER,
            message_id=str(uuid.uuid4()),
            parts=text('hi'),
        )
    )
    chunks = [
        event.artifact_update
        async for event in client.send_message(request)
        if event.HasField('artifact_update')
    ]

    assert len(chunks) > 2
    assert chunks[-1].last_chunk
    assert len({c.artifact.artifact_id for c in chunks}) == 1


async def test_streams_tokens_from_models_that_stream_content_blocks(
    make_client: Any,
) -> None:
    # Some models (e.g. Anthropic) stream content as a list of blocks, not a
    # string; their tokens must stream too.
    model = WordByWordModel(blocks=True)

    async def answer(state: MessagesState) -> dict[str, Any]:
        return {'messages': [await model.ainvoke(state['messages'])]}

    graph = (
        StateGraph(MessagesState)
        .add_node('answer', answer)
        .add_edge(START, 'answer')
        .add_edge('answer', END)
        .compile()
    )
    http = make_client(graph, A2AServerConfig(stream_tokens=True))
    client = await create_client(
        AGENT_URL, client_config=ClientConfig(httpx_client=http)
    )
    request = SendMessageRequest(
        message=Message(
            role=Role.ROLE_USER,
            message_id=str(uuid.uuid4()),
            parts=text('hi'),
        )
    )
    chunks = [
        event.artifact_update
        async for event in client.send_message(request)
        if event.HasField('artifact_update')
    ]

    tokens = [get_artifact_text(c.artifact) for c in chunks if not c.last_chunk]
    assert tokens == STREAMED_REPLY
    assert len({c.artifact.artifact_id for c in chunks}) == 1
