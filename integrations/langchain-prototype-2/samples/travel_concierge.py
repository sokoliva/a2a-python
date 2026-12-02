"""Two LangGraph agents talking over A2A, plus a plain A2A client.

    A2A client ──A2A──► concierge (LangGraph) ──A2A──► travel agent (LangGraph)
                         to_a2a + A2ARemoteAgentNode        to_a2a + interrupt()

What it shows:
1. `to_a2a` serves a graph over real HTTP (JSON-RPC + REST + agent card).
2. `A2ARemoteAgentNode` makes the travel agent a node inside the concierge graph.
3. The travel agent's `interrupt()` question travels back through BOTH hops
   as A2A `INPUT_REQUIRED`, and the answer travels back down to resume it.
4. `A2ATool` calls the same agent the way an LLM would.

No API key is needed: the agents are plain graphs, so the run is
deterministic. Swap a node for `create_agent(model, ...)` to use an LLM.

Run:  uv run python samples/travel_concierge.py
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid

from typing import TYPE_CHECKING, Any

import httpx
import uvicorn

from a2a_langchain import (
    RESPONSE_ARTIFACT_NAME,
    A2AClientConfig,
    A2ARemoteAgentNode,
    A2ATool,
    RemoteAgentState,
    to_a2a,
)
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt

from a2a.client import ClientConfig, create_client
from a2a.helpers import get_artifact_text, get_message_text
from a2a.types import Message, Part, Role, SendMessageRequest, TaskState


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from starlette.applications import Starlette


TRAVEL_URL = 'http://127.0.0.1:8101'
CONCIERGE_URL = 'http://127.0.0.1:8102'


# --- Agent 1: travel agent (LangGraph, served with to_a2a) -----------------


def book_trip(state: MessagesState) -> dict[str, Any]:
    """Asks for dates with interrupt(), then books."""
    city = state['messages'][-1].text
    get_stream_writer()({'progress': f'Checking flights to {city}...'})
    dates = interrupt({'question': f'Which dates do you want to visit {city}?'})
    return {
        'messages': [
            {
                'role': 'assistant',
                'content': f'Booked a trip to {city} for {dates}. Ref TRV-42.',
            }
        ]
    }


travel_graph = (
    StateGraph(MessagesState)
    .add_node('book_trip', book_trip)
    .add_edge(START, 'book_trip')
    .add_edge('book_trip', END)
    .compile(name='Travel Agent')
)


# --- Agent 2: concierge (LangGraph, calls the travel agent over A2A) ---------


class ConciergeState(RemoteAgentState):
    """Includes RemoteAgentState so the remote conversation ids persist."""


def greet(state: ConciergeState) -> dict[str, Any]:
    """Reports progress before handing off to the travel agent."""
    get_stream_writer()({'progress': 'Concierge: asking the travel agent'})
    return {}


def summarize(state: ConciergeState) -> dict[str, Any]:
    """Wraps the travel agent's reply."""
    reply = state['messages'][-1].text
    return {
        'messages': [
            {'role': 'assistant', 'content': f'Concierge: all set! {reply}'}
        ]
    }


def build_concierge(http: httpx.AsyncClient) -> Any:
    """Builds the concierge graph with the remote travel agent as a node."""
    travel = A2ARemoteAgentNode(
        TRAVEL_URL, A2AClientConfig(httpx_client=http), name='travel'
    )
    return (
        StateGraph(ConciergeState)
        .add_node('greet', greet)
        .add_node('travel', travel)
        .add_node('summarize', summarize)
        .add_edge(START, 'greet')
        .add_edge('greet', 'travel')
        .add_edge('travel', 'summarize')
        .add_edge('summarize', END)
        .compile(name='Concierge')
    )


# --- Plumbing ---------------------------------------------------------------


@contextlib.asynccontextmanager
async def serve(app: Starlette, url: str) -> AsyncGenerator[None]:
    """Runs an ASGI app with uvicorn in the background."""
    port = int(url.rsplit(':', 1)[1])
    server = uvicorn.Server(
        uvicorn.Config(app, host='127.0.0.1', port=port, log_level='warning')
    )
    task = asyncio.create_task(server.serve())
    # Poll until the agent card answers: this is a demo, so the simplest
    # readiness check that needs no uvicorn internals is fine.
    async with httpx.AsyncClient() as probe:
        for _ in range(100):
            with contextlib.suppress(httpx.TransportError):
                await probe.get(f'{url}/.well-known/agent-card.json')
                break
            await asyncio.sleep(0.05)
    try:
        yield
    finally:
        server.should_exit = True
        await task


async def send(
    http: httpx.AsyncClient,
    url: str,
    text: str,
    context_id: str = '',
    task_id: str = '',
) -> tuple[str, str, str]:
    """Sends one A2A message, printing the stream; returns state and ids."""
    client = await create_client(
        url, client_config=ClientConfig(httpx_client=http)
    )
    request = SendMessageRequest(
        message=Message(
            role=Role.ROLE_USER,
            message_id=str(uuid.uuid4()),
            parts=[Part(text=text)],
            context_id=context_id,
            task_id=task_id,
        )
    )
    print(f'\n  you -> {text!r}')
    state = ''
    async for event in client.send_message(request):
        if event.HasField('task'):
            task_id, context_id = event.task.id, event.task.context_id
        elif event.HasField('status_update'):
            status = event.status_update.status
            task_id = task_id or event.status_update.task_id
            context_id = context_id or event.status_update.context_id
            state = TaskState.Name(status.state)
            detail = (
                f' | {get_message_text(status.message)}'
                if status.HasField('message')
                else ''
            )
            print(f'  status   {state}{detail}')
        elif event.HasField('artifact_update'):
            artifact = event.artifact_update.artifact
            if artifact.name == RESPONSE_ARTIFACT_NAME:
                print(f'  artifact {get_artifact_text(artifact)}')
    return state, context_id, task_id


def expect(actual: str, expected: str) -> None:
    """Stops the demo if a step did not end in the expected state."""
    if actual != expected:
        raise SystemExit(f'Expected {expected}, got {actual}')


async def main() -> None:
    """Runs the three flows."""
    async with httpx.AsyncClient(timeout=30) as http:
        concierge = build_concierge(http)
        async with (
            serve(
                to_a2a(
                    travel_graph,
                    url=TRAVEL_URL,
                    description='Books trips; asks for travel dates.',
                ),
                TRAVEL_URL,
            ),
            serve(
                to_a2a(
                    concierge,
                    url=CONCIERGE_URL,
                    description='Plans trips with the travel agent.',
                ),
                CONCIERGE_URL,
            ),
        ):
            card = (
                await http.get(f'{CONCIERGE_URL}/.well-known/agent-card.json')
            ).json()
            print(f'Concierge agent card: name={card["name"]!r}')

            print('\n== 1. Plain A2A client -> concierge -> travel agent')
            state, ctx, task = await send(http, CONCIERGE_URL, 'Lisbon')
            expect(state, 'TASK_STATE_INPUT_REQUIRED')

            print('\n== 2. Answer the travel agent through the concierge')
            state, _, _ = await send(
                http, CONCIERGE_URL, 'June 3-7', context_id=ctx, task_id=task
            )
            expect(state, 'TASK_STATE_COMPLETED')

            print('\n== 3. A2ATool: the same travel agent as an LLM tool')
            tool = await A2ATool.from_card_url(
                TRAVEL_URL, A2AClientConfig(httpx_client=http)
            )
            print(f'  tool name={tool.name!r}')
            config = RunnableConfig(configurable={'thread_id': 'demo'})
            print(
                '  tool ->',
                await tool.ainvoke({'message': 'Kyoto'}, config),
            )
            print(
                '  tool ->',
                await tool.ainvoke({'message': 'Oct 10-14'}, config),
            )
    print('\nOK: all three flows worked.')


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(main())
