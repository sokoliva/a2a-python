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

from a2a_langchain import A2AClientConfig, A2AServerConfig, to_a2a
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from langgraph.graph.state import CompiledStateGraph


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
        graph: CompiledStateGraph[Any, Any, Any, Any],
        config: A2AServerConfig | None = None,
    ) -> httpx.AsyncClient:
        app = to_a2a(graph, url=AGENT_URL, config=config)
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=AGENT_URL
        )
        clients.append(client)
        return client

    yield factory
    for client in clients:
        await client.aclose()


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
                to_a2a(graph, url=url), port=port, log_level='warning'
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
