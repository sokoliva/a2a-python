"""Shared fixtures: real graphs served in-process with `to_a2a`.

No mocks: requests go through the real a2a-sdk server and client over an
`httpx.ASGITransport`, so these tests exercise the full wire path.
"""

from __future__ import annotations

import asyncio
import socket

from typing import TYPE_CHECKING, Any

import httpx
import pytest
import uvicorn

from a2a_langchain import (
    STRUCTURED_INPUT_EXTENSION,
    A2AClientConfig,
    A2AServerConfig,
    to_a2a,
)
from google.protobuf import json_format, struct_pb2
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
)
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt
from starlette.applications import Starlette

from a2a.helpers import new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Message,
    Part,
    Task,
    TaskState,
    TaskStatus,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from langchain_core.runnables import Runnable
    from langgraph.graph.state import CompiledStateGraph

    from a2a.server.events import EventQueue


AGENT_URL = 'http://agent.test'


def build_echo_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    """Replies `echo: <text>`; remembers how many user turns it has seen."""

    def reply(state: MessagesState) -> dict[str, Any]:
        get_stream_writer()({'progress': 'Thinking...'})
        turns = sum(1 for m in state['messages'] if m.type == 'human')
        last = state['messages'][-1].text
        return {
            'messages': [
                {'role': 'assistant', 'content': f'echo: {last} (turn {turns})'}
            ]
        }

    return (
        StateGraph(MessagesState)
        .add_node('reply', reply)
        .add_edge(START, 'reply')
        .add_edge('reply', END)
        .compile(name='echo')
    )


def build_booking_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    """Asks for dates with `interrupt()` before booking."""

    def book(state: MessagesState) -> dict[str, Any]:
        dates = interrupt({'question': 'Which dates?'})
        city = state['messages'][-1].text
        return {
            'messages': [
                {'role': 'assistant', 'content': f'Booked {city} for {dates}'}
            ]
        }

    return (
        StateGraph(MessagesState)
        .add_node('book', book)
        .add_edge(START, 'book')
        .add_edge('book', END)
        .compile(name='booking')
    )


STREAMED_REPLY = ['Booked', ' your', ' flight']


class WordByWordModel(BaseChatModel):
    """A fake LLM that streams `STREAMED_REPLY` one word at a time.

    With `blocks`, each chunk's content is a list of text blocks, as some
    models (e.g. Anthropic) stream it, instead of a string.
    """

    blocks: bool = False

    @property
    def _llm_type(self) -> str:
        return 'word-by-word'

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        message = AIMessage(content=''.join(STREAMED_REPLY))
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _astream(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        for word in STREAMED_REPLY:
            content: Any = (
                [{'type': 'text', 'text': word, 'index': 0}]
                if self.blocks
                else word
            )
            yield ChatGenerationChunk(message=AIMessageChunk(content=content))


def build_streaming_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    """Writes one progress event, then streams its LLM reply."""
    model = WordByWordModel()

    async def book(state: MessagesState) -> dict[str, Any]:
        get_stream_writer()({'progress': 'Searching flights...'})
        return {'messages': [await model.ainvoke(state['messages'])]}

    return (
        StateGraph(MessagesState)
        .add_node('book', book)
        .add_edge(START, 'book')
        .add_edge('book', END)
        .compile(name='travel')
    )


def build_slow_graph(seconds: float) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Sleeps before replying, to exercise cancel and concurrency."""

    async def slow(state: MessagesState) -> dict[str, Any]:
        await asyncio.sleep(seconds)
        return {'messages': [{'role': 'assistant', 'content': 'done'}]}

    return (
        StateGraph(MessagesState)
        .add_node('slow', slow)
        .add_edge(START, 'slow')
        .add_edge('slow', END)
        .compile(name='slow')
    )


def build_failing_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    """Raises inside a node."""

    def boom(state: MessagesState) -> dict[str, Any]:
        raise RuntimeError('secret internal detail')

    return (
        StateGraph(MessagesState)
        .add_node('boom', boom)
        .add_edge(START, 'boom')
        .add_edge('boom', END)
        .compile(name='failing')
    )


@pytest.fixture
async def make_client() -> AsyncIterator[Any]:
    """Returns a factory for httpx clients bound to in-process agents."""
    clients: list[httpx.AsyncClient] = []

    def factory(
        agent: Runnable[Any, Any],
        config: A2AServerConfig | None = None,
        **to_a2a_kwargs: Any,
    ) -> httpx.AsyncClient:
        to_a2a_kwargs.setdefault('description', 'A test agent')
        if not _has_own_name(agent):
            to_a2a_kwargs.setdefault('name', 'test_agent')
        app = to_a2a(agent, url=AGENT_URL, config=config, **to_a2a_kwargs)
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=AGENT_URL
        )
        clients.append(client)
        return client

    yield factory
    for client in clients:
        await client.aclose()


def _has_own_name(agent: Any) -> bool:
    """Tests name their graphs; plain Runnables get a test name."""
    return bool(getattr(agent, 'name', None)) and agent.name != 'LangGraph'


def client_config(http: httpx.AsyncClient) -> A2AClientConfig:
    """Client settings that route all traffic to the in-process agent."""
    return A2AClientConfig(httpx_client=http, allow_insecure_card_url=True)


@pytest.fixture
async def serve_http() -> AsyncIterator[Any]:
    """Returns a factory that serves a graph over real HTTP on localhost.

    Needed where httpx's ASGITransport differs from a network: it buffers a
    whole response, so client timeouts never fire through it.
    """
    servers: list[tuple[uvicorn.Server, asyncio.Task[None]]] = []

    async def factory(graph: CompiledStateGraph[Any, Any, Any, Any]) -> str:
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        url = f'http://127.0.0.1:{port}'
        server = uvicorn.Server(
            uvicorn.Config(
                to_a2a(graph, url=url, description='A test agent'),
                port=port,
                log_level='warning',
            )
        )
        task = asyncio.create_task(server.serve())
        servers.append((server, task))
        # Readiness: connect until the port accepts, as a real client would.
        for _ in range(500):
            try:
                _, writer = await asyncio.open_connection('127.0.0.1', port)
            except OSError:
                await asyncio.sleep(0.01)
                continue
            writer.close()
            await writer.wait_closed()
            break
        return url

    yield factory
    for server, task in servers:
        server.should_exit = True
        await task


APPROVAL_SCHEMA = {
    'type': 'object',
    'properties': {'approved': {'type': 'boolean'}},
    'required': ['approved'],
}


class ApprovalAgent(AgentExecutor):
    """A plain a2a-sdk agent that asks for a structured approval.

    It pauses with an `input_schema` part (Structured Input extension), then
    completes with the approval it received. `received` records the parts
    of each answer.
    """

    def __init__(self) -> None:
        """Starts with no answers received."""
        self.received: list[list[Part]] = []

    async def execute(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """Asks for approval, or completes with the approval it got."""
        task_id, context_id = context.task_id or '', context.context_id or ''
        updater = TaskUpdater(event_queue, task_id, context_id)
        if context.current_task is None:
            assert context.message is not None  # noqa: S101
            await event_queue.enqueue_event(
                Task(
                    id=task_id,
                    context_id=context_id,
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                    history=[context.message],
                )
            )
            schema = Part(
                data=json_format.ParseDict(APPROVAL_SCHEMA, struct_pb2.Value()),
                media_type='application/schema+json',
            )
            schema.metadata.update(
                {
                    STRUCTURED_INPUT_EXTENSION: {
                        'type': 'input_schema',
                        'id': 'pay-1',
                    }
                }
            )
            await updater.requires_input(
                Message(
                    role='ROLE_AGENT',
                    message_id='q1',
                    parts=[Part(text='Approve the payment of $420?'), schema],
                )
            )
            return
        assert context.message is not None  # noqa: S101
        self.received.append(list(context.message.parts))
        data = next(
            (p for p in context.message.parts if p.HasField('data')), None
        )
        approved = data is not None and json_format.MessageToDict(
            data.data
        ).get('approved')
        await updater.complete(
            new_text_message('Paid $420.' if approved else 'Not paid.')
        )

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """Marks the task CANCELED."""
        await TaskUpdater(
            event_queue, context.task_id or '', context.context_id or ''
        ).cancel()


def approval_app(agent: ApprovalAgent, url: str = AGENT_URL) -> Starlette:
    """Serves `ApprovalAgent` with plain a2a-sdk."""
    card = AgentCard(
        name='Payments',
        description='Makes payments after approval.',
        version='1.0.0',
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=['text/plain'],
        default_output_modes=['text/plain'],
        skills=[
            AgentSkill(
                id='pay', name='Pay', description='Pays.', tags=['payments']
            )
        ],
        supported_interfaces=[
            AgentInterface(
                protocol_binding='JSONRPC', protocol_version='1.0', url=url
            )
        ],
    )
    handler = DefaultRequestHandler(
        agent_executor=agent, task_store=InMemoryTaskStore(), agent_card=card
    )
    return Starlette(
        routes=[
            *create_agent_card_routes(agent_card=card),
            *create_jsonrpc_routes(request_handler=handler, rpc_url='/'),
        ]
    )
