"""`to_a2a`: serve a compiled LangGraph graph as an A2A server app."""

from __future__ import annotations

from typing import TYPE_CHECKING

from starlette.applications import Starlette

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    create_agent_card_routes,
    create_jsonrpc_routes,
    create_rest_routes,
)
from a2a.server.tasks import InMemoryTaskStore, TaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from a2a_langchain.executor import A2AServerConfig, LangGraphAgentExecutor


if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.pregel import Pregel

JSONRPC_PATH = '/a2a/jsonrpc'
REST_PATH = '/a2a/rest'


def to_a2a(  # noqa: PLR0913
    graph: Pregel,
    *,
    url: str,
    name: str | None = None,
    description: str = '',
    agent_card: AgentCard | None = None,
    task_store: TaskStore | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    config: A2AServerConfig | None = None,
) -> Starlette:
    """Wraps a compiled LangGraph graph in an A2A server.

    Serves JSON-RPC at `{url}/a2a/jsonrpc`, HTTP+JSON at `{url}/a2a/rest` and
    the agent card at `{url}/.well-known/agent-card.json`. Run the returned
    app with any ASGI server, e.g. `uvicorn.run(app, port=8000)`.

    Args:
        graph: A compiled graph whose state has a `messages` key.
        url: The public base URL the agent is reached at.
        name: Agent name for the generated card; defaults to the graph name.
        description: Agent description for the generated card.
        agent_card: A complete card to serve instead of the generated one.
        task_store: Where A2A tasks are stored; in-memory by default.
        checkpointer: Where LangGraph conversations are stored, used when the
            graph has no checkpointer of its own; in-memory by default, with
            a warning.
        config: Hooks that customize the A2A <-> LangGraph mapping.

    Returns:
        A Starlette application.
    """
    card = agent_card or build_agent_card(
        graph, url=url, name=name, description=description
    )
    handler = DefaultRequestHandler(
        agent_executor=LangGraphAgentExecutor(graph, config, checkpointer),
        task_store=task_store or InMemoryTaskStore(),
        agent_card=card,
    )
    return Starlette(
        routes=[
            *create_agent_card_routes(agent_card=card),
            *create_jsonrpc_routes(
                request_handler=handler, rpc_url=JSONRPC_PATH
            ),
            *create_rest_routes(request_handler=handler, path_prefix=REST_PATH),
        ]
    )


def build_agent_card(
    graph: Pregel,
    *,
    url: str,
    name: str | None = None,
    description: str = '',
) -> AgentCard:
    """Generates a minimal agent card for a graph."""
    base = url.rstrip('/')
    agent_name = name or graph.name or 'LangGraph agent'
    return AgentCard(
        name=agent_name,
        description=description or f'{agent_name} (LangGraph)',
        version='1.0.0',
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=['text/plain'],
        default_output_modes=['text/plain'],
        skills=[
            AgentSkill(
                id=_slug(agent_name),
                name=agent_name,
                description=description or agent_name,
                tags=['langgraph'],
            )
        ],
        supported_interfaces=[
            AgentInterface(
                protocol_binding='JSONRPC',
                protocol_version='1.0',
                url=f'{base}{JSONRPC_PATH}',
            ),
            AgentInterface(
                protocol_binding='HTTP+JSON',
                protocol_version='1.0',
                url=f'{base}{REST_PATH}',
            ),
        ],
    )


def _slug(text: str) -> str:
    return ''.join(c if c.isalnum() else '-' for c in text.lower()).strip('-')
