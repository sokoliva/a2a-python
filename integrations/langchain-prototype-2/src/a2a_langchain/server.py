"""`to_a2a`: serve a LangGraph graph or any LangChain Runnable over A2A."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langgraph.pregel import Pregel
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
from a2a_langchain.runnable import as_graph


if TYPE_CHECKING:
    from langchain_core.runnables import Runnable
    from langgraph.checkpoint.base import BaseCheckpointSaver

    from a2a_langchain.runnable import InputMapper, OutputMapper

JSONRPC_PATH = '/a2a/jsonrpc'
REST_PATH = '/a2a/rest'


def to_a2a(  # noqa: PLR0913
    agent: Runnable[Any, Any],
    *,
    url: str,
    description: str | None = None,
    name: str | None = None,
    agent_card: AgentCard | None = None,
    task_store: TaskStore | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    config: A2AServerConfig | None = None,
    input_mapper: InputMapper | None = None,
    output_mapper: OutputMapper | None = None,
    max_history_messages: int | None = None,
    keep_all_messages: bool = False,
) -> Starlette:
    """Wraps a LangGraph graph or any LangChain Runnable in an A2A server.

    A compiled LangGraph graph (including a `create_agent()` agent) gets the
    full feature set, including INPUT_REQUIRED from `interrupt()`. Any other
    Runnable, such as an LCEL chain, is wrapped so the conversation is kept
    per contextId; it cannot pause, so it never reports INPUT_REQUIRED.

    Serves JSON-RPC at `{url}/a2a/jsonrpc`, HTTP+JSON at `{url}/a2a/rest` and
    the agent card at `{url}/.well-known/agent-card.json`. Run the returned
    app with any ASGI server, e.g. `uvicorn.run(app, port=8000)`.

    Args:
        agent: A compiled graph whose state has a `messages` key, or any
            Runnable.
        url: The public base URL the agent is reached at.
        description: What the agent does, for the generated card. Required
            unless `agent_card` is given: LangChain agents have no
            description field to take it from, and callers' LLMs read it to
            decide when to call the agent. Optional in the signature only so
            that callers with a full `agent_card` don't pass it twice.
        name: Agent name for the generated card. Required unless
            `agent_card` is given or the agent has its own name
            (`create_agent(name=...)`, `compile(name=...)` or
            `with_config(run_name=...)`).
        agent_card: A complete card to serve instead of the generated one.
            Use it for what the generated card leaves out: skills with
            examples, security schemes, input and output types other than
            text, provider and version. When given, `name` and
            `description` are not used.
        task_store: Where A2A tasks are stored; in-memory by default.
        checkpointer: Where LangGraph conversations are stored, used when the
            graph has no checkpointer of its own; in-memory by default, with
            a warning.
        config: Hooks that customize the A2A <-> LangGraph mapping.
        input_mapper: For a plain Runnable, builds its input from the
            conversation. Inferred from the Runnable's input schema when
            omitted: `{"messages": [...]}`, its only variable, or plain text.
            A Runnable with several variables needs one, and to_a2a says so.
        output_mapper: For a plain Runnable, turns its output into the reply;
            defaults to handling strings, messages, `{"messages": ...}` and
            `{"output": ...}`.
        max_history_messages: For a plain Runnable, pass at most this many
            of the latest messages to it, to bound prompt size.
        keep_all_messages: For a plain Runnable, also store intermediate
            messages it returns (an agent's tool calls). Off by default.

    Returns:
        A Starlette application.
    """
    if agent_card is None:
        name = _card_name(agent, name)
        if not description:
            raise ValueError(
                'to_a2a needs a description of what the agent does, e.g. '
                "to_a2a(agent, url=..., description='Books trips'). "
                "Callers' LLMs read it to decide when to call the agent. "
                'Or pass a complete agent_card.'
            )
    graph = as_graph(
        agent,
        input_mapper=input_mapper,
        output_mapper=output_mapper,
        max_history_messages=max_history_messages,
        keep_all_messages=keep_all_messages,
    )
    card = agent_card or build_agent_card(
        graph, url=url, name=name, description=description or ''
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
        description=description,
        version='1.0.0',
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=['text/plain'],
        default_output_modes=['text/plain'],
        skills=[
            AgentSkill(
                id=_slug(agent_name),
                name=agent_name,
                description=description or agent_name,
                tags=['langchain'],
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


_DEFAULT_NAMES = frozenset({'LangGraph'})
"""Names LangGraph gives a graph when none was set; not a real name."""


def _card_name(agent: Runnable[Any, Any], name: str | None) -> str:
    """The agent's name for the card: the argument, else the agent's own.

    Graphs take `compile(name=...)` / `create_agent(name=...)`, and other
    Runnables take `with_config(run_name=...)`. A class name such as
    `RunnableSequence` or LangGraph's default `LangGraph` is not a real name.
    """
    if name:
        return name
    own = _own_name(agent)
    if own:
        return own
    raise ValueError(
        'to_a2a needs a name for the agent, e.g. '
        "to_a2a(agent, url=..., name='trip_booker', description=...), or set "
        'one on the agent (create_agent(name=...), compile(name=...) or '
        '.with_config(run_name=...)). Or pass a complete agent_card.'
    )


def _own_name(agent: Runnable[Any, Any]) -> str | None:
    if isinstance(agent, Pregel):
        return agent.name if agent.name not in _DEFAULT_NAMES else None
    config = getattr(agent, 'config', None) or {}
    return config.get('run_name')


def _slug(text: str) -> str:
    return ''.join(c if c.isalnum() else '-' for c in text.lower()).strip('-')
