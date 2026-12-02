"""What your app sees when a remote A2A agent fails.

    your app ──runs──► LangGraph graph ──A2ARemoteAgentNode──► A2A server
                        (A2A client)                          (always fails)

The A2A server here is plain a2a-sdk with no LangChain at all, standing in
for any A2A server (ADK, CrewAI, ...). It fails every task.

When the remote agent fails, the graph does not crash and nothing is added
to the conversation. Instead:

1. the reason is in the `a2a_error` key of the graph's state, so the graph
   decides what to tell the user (here: a `handle_failure` step replies in
   the app's own words);
2. a WARNING is logged for the developer. Python prints it on stderr by
   default; silence it with logging.getLogger('a2a_langchain').

No API key is needed.

Run:  uv run python samples/remote_failure_demo.py
"""

from __future__ import annotations

import asyncio
import contextlib

from typing import TYPE_CHECKING, Any

import httpx
import uvicorn

from a2a_langchain import A2AClientConfig, A2ARemoteAgentNode, RemoteAgentState
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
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
    Task,
    TaskState,
    TaskStatus,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from a2a.server.events import EventQueue


URL = 'http://127.0.0.1:8401'


# --- The A2A server: plain a2a-sdk, fails every task ------------------------


class AlwaysFailingAgent(AgentExecutor):
    """Accepts each task, then fails it, like a remote agent that breaks."""

    async def execute(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """Fails the task."""
        task_id, context_id = context.task_id or '', context.context_id or ''
        if context.current_task is None and context.message is not None:
            await event_queue.enqueue_event(
                Task(
                    id=task_id,
                    context_id=context_id,
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                    history=[context.message],
                )
            )
        updater = TaskUpdater(event_queue, task_id, context_id)
        await updater.failed(
            new_text_message('The booking system is down for maintenance.')
        )

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """Nothing to cancel."""


def failing_server() -> Starlette:
    """An A2A server built directly with a2a-sdk."""
    card = AgentCard(
        name='Travel Agent',
        description='Books trips (currently broken).',
        version='1.0.0',
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=['text/plain'],
        default_output_modes=['text/plain'],
        skills=[
            AgentSkill(
                id='book-trips',
                name='Book trips',
                description='Books trips.',
                tags=['travel'],
            )
        ],
        supported_interfaces=[
            AgentInterface(
                protocol_binding='JSONRPC', protocol_version='1.0', url=URL
            )
        ],
    )
    handler = DefaultRequestHandler(
        agent_executor=AlwaysFailingAgent(),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    return Starlette(
        routes=[
            *create_agent_card_routes(agent_card=card),
            *create_jsonrpc_routes(request_handler=handler, rpc_url='/'),
        ]
    )


# --- Your app: a LangGraph graph that calls the remote agent -----------------


class AppState(RemoteAgentState):
    """Your graph's state; includes the keys A2ARemoteAgentNode needs."""


def handle_failure(state: AppState) -> dict[str, Any]:
    """Your own step: tells the user, in your words, that booking failed."""
    return {
        'messages': [
            AIMessage('Sorry, booking is unavailable right now. Try later.')
        ]
    }


def after_travel(state: AppState) -> str:
    """Your routing: go to handle_failure if the remote agent failed."""
    return 'handle_failure' if state.get('a2a_error') else END


def build_app_graph(http: httpx.AsyncClient) -> Any:
    """Your graph: the remote travel agent, then your failure handling."""
    travel = A2ARemoteAgentNode(
        URL, A2AClientConfig(httpx_client=http), name='travel'
    )
    return (
        StateGraph(AppState)
        .add_node('travel', travel)
        .add_node('handle_failure', handle_failure)
        .add_edge(START, 'travel')
        .add_conditional_edges('travel', after_travel)
        .add_edge('handle_failure', END)
        .compile(checkpointer=InMemorySaver())
    )


# --- Plumbing ----------------------------------------------------------------


@contextlib.asynccontextmanager
async def serve(app: Starlette, url: str) -> AsyncGenerator[None]:
    """Runs an ASGI app with uvicorn in the background."""
    port = int(url.rsplit(':', 1)[1])
    server = uvicorn.Server(
        uvicorn.Config(app, host='127.0.0.1', port=port, log_level='error')
    )
    task = asyncio.create_task(server.serve())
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


async def main() -> None:
    """Runs your graph against the failing server and prints what you see."""
    print("You -> 'Book me a trip to Lisbon'\n")
    async with (
        httpx.AsyncClient(timeout=30) as http,
        serve(failing_server(), URL),
    ):
        graph = build_app_graph(http)
        thread = RunnableConfig(configurable={'thread_id': 'demo'})
        final = await graph.ainvoke(
            {'messages': [HumanMessage('Book me a trip to Lisbon')]}, thread
        )

    print(f'Your app shows the user:  {final["messages"][-1].text}\n')
    print('Final state of your graph:')
    print(f'  a2a_error = {final.get("a2a_error")!r}')
    print(f'  messages  = {[m.text for m in final["messages"]]}')


if __name__ == '__main__':
    asyncio.run(main())
