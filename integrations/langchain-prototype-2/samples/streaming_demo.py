"""What arrives when a remote agent streams progress and tokens.

    your app ──astream──► local graph ──A2ARemoteAgentNode──A2A──► travel agent
                                                                    (to_a2a,
                                                                     stream_tokens)

The travel agent writes progress with `get_stream_writer()` and its LLM
streams the reply token by token. The sample prints both ends:

1. A2A: the raw events a plain a2a-sdk client receives from the travel agent.
2. LangGraph: what your app receives from `graph.astream(...)` when the
   travel agent is a node in your graph.

Progress is a WORKING status update in A2A and a "custom" event in LangGraph;
tokens are artifact updates with `append` in A2A and "messages" chunks in
LangGraph; A2A ends with COMPLETED, while the LangGraph stream just ends.

No API key is needed: the travel agent's "LLM" is a fake model that streams
a fixed reply word by word.

Run:  uv run python samples/streaming_demo.py
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid

from typing import TYPE_CHECKING, Any, cast

import httpx
import uvicorn

from a2a_langchain import (
    A2AClientConfig,
    A2ARemoteAgentNode,
    A2AServerConfig,
    RemoteAgentState,
    to_a2a,
)
from google.protobuf import json_format
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph

from a2a.client import ClientConfig, create_client
from a2a.types import Message, Part, Role, SendMessageRequest


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from langchain_core.messages import BaseMessage
    from langgraph.graph.state import CompiledStateGraph


TRAVEL_URL = 'http://127.0.0.1:8111'
REPLY = ['Booked', ' your', ' flight', ' to', ' Paris.']


class WordByWordModel(BaseChatModel):
    """A fake LLM that streams a fixed reply one word at a time."""

    @property
    def _llm_type(self) -> str:
        return 'word-by-word'

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        message = AIMessage(content=''.join(REPLY))
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _astream(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        for word in REPLY:
            await asyncio.sleep(0.05)
            yield ChatGenerationChunk(message=AIMessageChunk(content=word))


def travel_agent() -> CompiledStateGraph[Any, Any, Any, Any]:
    """Reports progress, then lets its LLM write the reply."""
    model = WordByWordModel()

    async def book(state: MessagesState) -> dict[str, Any]:
        write = get_stream_writer()
        write({'progress': 'Searching flights...'})
        await asyncio.sleep(0.1)
        write({'progress': 'Checking prices...'})
        await asyncio.sleep(0.1)
        return {'messages': [await model.ainvoke(state['messages'])]}

    return (
        StateGraph(MessagesState)
        .add_node('book', book)
        .add_edge(START, 'book')
        .add_edge('book', END)
        .compile(name='travel')
    )


def local_graph(
    http: httpx.AsyncClient,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Your graph: the travel agent is one node in it."""

    class State(RemoteAgentState):
        """Your graph's state."""

    travel = A2ARemoteAgentNode(
        TRAVEL_URL,
        A2AClientConfig(httpx_client=http, allow_insecure_card_url=True),
        name='travel',
    )
    return (
        StateGraph(State)  # ty: ignore[invalid-argument-type]
        .add_node('travel', travel)
        .add_edge(START, 'travel')
        .add_edge('travel', END)
        .compile(checkpointer=InMemorySaver())
    )


async def show_a2a_events(http: httpx.AsyncClient) -> None:
    """1. What a plain a2a-sdk client receives over HTTP."""
    client = await create_client(
        TRAVEL_URL, client_config=ClientConfig(httpx_client=http)
    )
    request = SendMessageRequest(
        message=Message(
            role=Role.ROLE_USER,
            message_id=str(uuid.uuid4()),
            parts=[Part(text='Book me a flight to Paris')],
        )
    )
    async for event in client.send_message(request):
        print(' ', _short(json_format.MessageToDict(event)))


async def show_langgraph_events(http: httpx.AsyncClient) -> None:
    """2. What your app receives from graph.astream(...)."""
    graph = local_graph(http)
    config = RunnableConfig(configurable={'thread_id': 'demo'})
    async for mode, data in graph.astream(
        {'messages': [('user', 'Book me a flight to Paris')]},
        config,
        stream_mode=['custom', 'messages'],
    ):
        if mode == 'custom':
            print(f'  ("custom",   {data})')
        elif mode == 'messages':
            chunk, metadata = cast('tuple[BaseMessage, dict[str, Any]]', data)
            node = metadata.get('langgraph_node')
            print(
                f'  ("messages", {type(chunk).__name__}({chunk.content!r}),'
                f' node={node!r})'
            )
    final = (await graph.aget_state(config)).values['messages'][-1]
    print(f'  final state: {type(final).__name__}({final.content!r})')


def _short(event: dict[str, Any]) -> str:
    """One line per A2A event, without ids and timestamps."""
    kind, body = next(iter(event.items()))
    if kind == 'statusUpdate':
        status = body['status']
        texts = [
            p.get('text') for p in status.get('message', {}).get('parts', [])
        ]
        return f'statusUpdate   {status["state"]:<22} {" ".join(t for t in texts if t)}'
    if kind == 'artifactUpdate':
        text = ''.join(
            p.get('text', '') for p in body['artifact'].get('parts', [])
        )
        flags = f'append={body.get("append", False)!s:<5} lastChunk={body.get("lastChunk", False)!s:<5}'
        return f'artifactUpdate {flags} {text!r}'
    return f'{kind:<14} {body.get("status", {}).get("state", "")}'


@contextlib.asynccontextmanager
async def serve(app: Any, port: int) -> AsyncGenerator[None]:
    """Runs an ASGI app with uvicorn in the background."""
    server = uvicorn.Server(
        uvicorn.Config(app, host='127.0.0.1', port=port, log_level='warning')
    )
    task = asyncio.create_task(server.serve())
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
    try:
        yield
    finally:
        server.should_exit = True
        await task


async def main() -> None:
    """Serves the travel agent and prints both streams."""
    app = to_a2a(
        travel_agent(),
        url=TRAVEL_URL,
        description='Books flights.',
        config=A2AServerConfig(stream_tokens=True),
    )
    async with serve(app, 8111), httpx.AsyncClient() as http:
        print('== 1. A2A: events a client receives from the travel agent')
        await show_a2a_events(http)
        print('\n== 2. LangGraph: what your app receives from graph.astream()')
        await show_langgraph_events(http)


if __name__ == '__main__':
    asyncio.run(main())
