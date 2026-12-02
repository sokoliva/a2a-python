"""What an LLM agent sees when the remote agent behind A2ATool fails.

    your app ──► LangGraph agent ──LLM calls A2ATool──► A2A server
                 (LLM + tools loop)                      (always fails)

The A2A server is plain a2a-sdk, standing in for any A2A server (ADK,
CrewAI, ...). It fails every task.

The agent is the usual LLM-and-tools loop (what `create_agent` builds). Its
"LLM" is a small scripted stand-in, so no API key is needed: it always calls
the travel tool first, then answers based on what the tool returned. A real
model would read the same tool result.

When the remote agent fails, the agent run does not crash. The LLM gets an
error tool result (`status='error'`) with the reason, and decides what to
tell the user. A warning is also logged on stderr for the developer.

Run:  uv run python samples/tool_failure_demo.py
"""

from __future__ import annotations

import asyncio
import contextlib

from typing import TYPE_CHECKING, Any

import httpx
import uvicorn

from a2a_langchain import A2AClientConfig, A2ATool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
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

    from langchain_core.tools import BaseTool

    from a2a.server.events import EventQueue


URL = 'http://127.0.0.1:8402'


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
        description='Books trips.',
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


# --- Your app: an LLM agent with A2ATool --------------------------------------


def scripted_llm(tool_name: str) -> Any:
    """Stands in for a chat model: call the tool, then answer from its result."""

    def llm(state: MessagesState) -> dict[str, Any]:
        last = state['messages'][-1]
        if not isinstance(last, ToolMessage):
            # Turn 1: the "LLM" decides to call the travel tool.
            call = {
                'name': tool_name,
                'args': {'message': 'Book a trip to Lisbon'},
                'id': 'call-1',
                'type': 'tool_call',
            }
            return {'messages': [AIMessage(content='', tool_calls=[call])]}
        # Turn 2: the "LLM" reads the tool result and answers the user.
        if last.status == 'error':
            reply = "Sorry, I couldn't book that: the travel service is down."
        else:
            reply = f'Done: {last.text}'
        return {'messages': [AIMessage(content=reply)]}

    return llm


def build_agent(tool: BaseTool) -> Any:
    """The LLM-and-tools loop that create_agent builds."""
    return (
        StateGraph(MessagesState)
        .add_node('llm', scripted_llm(tool.name))
        .add_node('tools', ToolNode([tool]))
        .add_edge(START, 'llm')
        .add_conditional_edges('llm', tools_condition)
        .add_edge('tools', 'llm')
        .compile()
    )


# --- Plumbing ----------------------------------------------------------------


@contextlib.asynccontextmanager
async def serve(app: Starlette, url: str) -> AsyncGenerator[None]:
    """Runs an ASGI app with uvicorn in the background."""
    port = int(url.rsplit(':', 1)[1])
    server = uvicorn.Server(
        uvicorn.Config(app, host='127.0.0.1', port=port, log_level='warning')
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


def describe(message: Any) -> str:
    """One line per message in the conversation."""
    if isinstance(message, ToolMessage):
        return f'TOOL RESULT  status={message.status}: {message.text}'
    if isinstance(message, AIMessage) and message.tool_calls:
        call = message.tool_calls[0]
        return f'LLM          calls {call["name"]}({call["args"]})'
    if isinstance(message, AIMessage):
        return f'LLM          {message.text}'
    return f'USER         {message.text}'


async def main() -> None:
    """Runs the agent against the failing server and prints the conversation."""
    async with (
        httpx.AsyncClient(timeout=30) as http,
        serve(failing_server(), URL),
    ):
        tool = await A2ATool.from_card_url(
            URL, A2AClientConfig(httpx_client=http)
        )
        agent = build_agent(tool)
        result = await agent.ainvoke(
            {'messages': [HumanMessage('Book me a trip to Lisbon')]}
        )

    print('The agent run finished. The conversation:')
    for message in result['messages']:
        print(f'  {describe(message)}')


if __name__ == '__main__':
    asyncio.run(main())
