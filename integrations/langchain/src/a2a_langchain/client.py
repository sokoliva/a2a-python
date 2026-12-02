"""Call a remote A2A agent from LangChain and LangGraph.

`A2AClientSession` holds the protocol logic once (card checks, sending,
collecting the reply, tracking remote ids). Two thin adapters expose it:

- `A2ARemoteGraph`: a graph node; the graph's edges decide when it runs.
- `A2ATool`: a LangChain tool; the LLM decides when to call it.
"""

from __future__ import annotations

import ipaddress
import json
import uuid

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any
from urllib.parse import urlparse

import httpx

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool

# Runtime import: pydantic resolves A2ATool's field annotations at class
# creation, so this cannot move into the TYPE_CHECKING block.
from langchain_core.tools.base import ArgsSchema  # noqa: TC002
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field, PrivateAttr
from typing_extensions import NotRequired, TypedDict

from a2a.client import (
    A2ACardResolver,
    Client,
    ClientCallContext,
    ClientConfig,
    create_client,
)
from a2a.client.errors import A2AClientError
from a2a.helpers import get_artifact_text, get_message_text
from a2a.types import (
    AgentCard,
    Message,
    Part,
    Role,
    SendMessageRequest,
    StreamResponse,
    Task,
    TaskState,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.runnables import RunnableConfig
    from langgraph.graph.state import CompiledStateGraph


DEFAULT_TIMEOUT = 600.0
"""Seconds; matches ADK's RemoteA2aAgent default."""

_MAX_DESCRIPTION_CHARS = 1024
_MAX_NAME_CHARS = 128
_PAUSED_STATES = (
    TaskState.TASK_STATE_INPUT_REQUIRED,
    TaskState.TASK_STATE_AUTH_REQUIRED,
)
_FAILED_STATES = (
    TaskState.TASK_STATE_FAILED,
    TaskState.TASK_STATE_REJECTED,
    TaskState.TASK_STATE_CANCELED,
)


class RemoteAgentError(RuntimeError):
    """The remote agent failed, rejected or canceled the task."""


@dataclass
class RemoteReply:
    """The outcome of one exchange with a remote agent."""

    text: str
    state: TaskState
    context_id: str
    task_id: str | None

    @property
    def paused(self) -> bool:
        """Whether the remote agent is waiting for input."""
        return self.state in _PAUSED_STATES


@dataclass
class A2AClientConfig:
    """Settings for calling a remote agent."""

    timeout: float = DEFAULT_TIMEOUT
    """Seconds per remote call, applied even to a client you pass in."""
    httpx_client: httpx.AsyncClient | None = None
    """Shared client; the session creates (and owns) one when unset."""
    allow_insecure_card_url: bool = False
    """Allow a plain-http card URL on a non-loopback host."""
    client_config: ClientConfig = field(default_factory=ClientConfig)


class A2AClientSession:
    """Resolves a remote agent card once and sends messages to it."""

    def __init__(
        self, card_url: str, config: A2AClientConfig | None = None
    ) -> None:
        """Initializes the session; nothing is fetched until first use."""
        self._card_url = card_url.rstrip('/')
        self._config = config or A2AClientConfig()
        self._card: AgentCard | None = None
        self._client: Client | None = None
        self._owned_httpx: httpx.AsyncClient | None = None
        _check_card_url(self._card_url, self._config.allow_insecure_card_url)

    async def card(self) -> AgentCard:
        """Fetches and validates the agent card (cached)."""
        if self._card is None:
            resolver = A2ACardResolver(self._httpx(), self._card_url)
            card = await resolver.get_agent_card()
            _check_card_interfaces(card, self._card_url)
            self._card = card
        return self._card

    async def send(
        self,
        text: str,
        context_id: str | None = None,
        task_id: str | None = None,
    ) -> RemoteReply:
        """Sends one message and returns the remote agent's reply.

        Args:
            text: The message text.
            context_id: The remote conversation to continue, if any.
            task_id: The remote task to resume; only valid while that task
                is waiting for input.
        """
        client = await self._get_client()
        message = Message(
            role=Role.ROLE_USER,
            message_id=str(uuid.uuid4()),
            parts=[Part(text=text)],
            context_id=context_id or '',
            task_id=task_id or '',
        )
        task: Task | None = None
        direct: Message | None = None
        async for event in client.send_message(
            SendMessageRequest(message=message),
            context=ClientCallContext(timeout=self._config.timeout),
        ):
            task, direct = _apply_event(event, task, direct)

        if direct is not None:
            return RemoteReply(
                text=get_message_text(direct),
                state=TaskState.TASK_STATE_COMPLETED,
                context_id=direct.context_id,
                task_id=None,
            )
        if task is None:
            raise RemoteAgentError('Remote agent returned no task or message')
        reply = RemoteReply(
            text=_task_text(task),
            state=task.status.state,
            context_id=task.context_id,
            task_id=task.id,
        )
        if reply.state in _FAILED_STATES:
            raise RemoteAgentError(
                f'Remote agent ended in {TaskState.Name(reply.state)}: '
                f'{reply.text or "no details"}'
            )
        return reply

    async def close(self) -> None:
        """Closes the HTTP client if this session created it."""
        if self._owned_httpx is not None:
            await self._owned_httpx.aclose()
            self._owned_httpx = None

    async def _get_client(self) -> Client:
        if self._client is None:
            client_config = self._config.client_config
            client_config.httpx_client = self._httpx()
            self._client = await create_client(
                await self.card(), client_config=client_config
            )
        return self._client

    def _httpx(self) -> httpx.AsyncClient:
        if self._config.httpx_client is not None:
            return self._config.httpx_client
        if self._owned_httpx is None:
            self._owned_httpx = httpx.AsyncClient(timeout=self._config.timeout)
        return self._owned_httpx


class RemoteAgentState(TypedDict):
    """State for `A2ARemoteGraph`.

    The remote ids live in graph state, so the checkpointer persists them per
    thread and they survive restarts. Extend this in a parent graph's state to
    keep one remote conversation across turns.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    a2a_context_id: NotRequired[str | None]
    a2a_task_id: NotRequired[str | None]
    a2a_question: NotRequired[str | None]


class A2ARemoteGraph:
    """Builds a graph that forwards the conversation to a remote agent.

    Use the compiled graph as a node in a parent graph:

        remote = A2ARemoteGraph('https://billing.example.com').compile()
        parent.add_node('billing', remote)

    The latest user message is sent. When the remote agent asks for input,
    the graph calls `interrupt()` with the question and, on resume, sends
    only the answer to the same remote task.

    Sending and asking are separate nodes on purpose: LangGraph re-runs an
    interrupted node from its first line, so the node that interrupts must
    not also be the one that sent the original message.
    """

    def __init__(
        self,
        card_url: str,
        config: A2AClientConfig | None = None,
        name: str = 'remote_agent',
    ) -> None:
        """Initializes the builder; nothing is fetched until first use."""
        self.session = A2AClientSession(card_url, config)
        self.name = name

    def compile(self, **kwargs: Any) -> CompiledStateGraph[Any, Any, Any, Any]:
        """Compiles the graph. Keyword arguments go to `StateGraph.compile`."""
        # ty does not match TypedDict classes against LangGraph's StateLike
        # protocol (LangGraph's own MessagesState fails the same way).
        return (
            StateGraph(RemoteAgentState)  # ty: ignore[invalid-argument-type]
            .add_node('send', self._send)
            .add_node('ask', self._ask)
            .add_edge(START, 'send')
            .add_conditional_edges('send', _route_after_reply)
            .add_conditional_edges('ask', _route_after_reply)
            .compile(name=self.name, **kwargs)
        )

    async def _send(self, state: RemoteAgentState) -> dict[str, Any]:
        reply = await self.session.send(
            _latest_user_text(state['messages']),
            context_id=state.get('a2a_context_id'),
        )
        return self._state_update(reply)

    async def _ask(self, state: RemoteAgentState) -> dict[str, Any]:
        answer = interrupt(
            {'question': state.get('a2a_question'), 'agent': self.name}
        )
        reply = await self.session.send(
            str(answer),
            context_id=state.get('a2a_context_id'),
            task_id=state.get('a2a_task_id'),
        )
        return self._state_update(reply)

    def _state_update(self, reply: RemoteReply) -> dict[str, Any]:
        if reply.paused:
            return {
                'a2a_context_id': reply.context_id,
                'a2a_task_id': reply.task_id,
                'a2a_question': reply.text,
            }
        return {
            'messages': [AIMessage(content=reply.text, name=self.name)],
            'a2a_context_id': reply.context_id,
            'a2a_task_id': None,
            'a2a_question': None,
        }


def _route_after_reply(state: RemoteAgentState) -> str:
    return 'ask' if state.get('a2a_task_id') else END


class _A2AToolInput(BaseModel):
    message: str = Field(description='The message to send to the agent.')


class A2ATool(BaseTool):
    """A LangChain tool that sends a message to a remote A2A agent.

    The tool's name and description come from the agent card (see
    `A2ATool.from_card_url`). The remote conversation is continued across
    calls within the same LangGraph thread. If the remote agent asks for
    input, the question is returned to the LLM as the tool result, and the
    LLM's next call answers that pending task.
    """

    args_schema: ArgsSchema | None = _A2AToolInput
    _session: A2AClientSession = PrivateAttr()
    _conversations: dict[str, RemoteReply] = PrivateAttr(default_factory=dict)

    @classmethod
    async def from_card_url(
        cls, card_url: str, config: A2AClientConfig | None = None
    ) -> A2ATool:
        """Creates a tool whose name and description come from the card."""
        session = A2AClientSession(card_url, config)
        card = await session.card()
        tool = cls(
            name=_tool_name(card.name),
            description=_tool_description(card),
        )
        tool._session = session
        return tool

    def _run(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError('A2ATool is async-only; use ainvoke().')

    async def _arun(
        self, message: str, config: RunnableConfig | None = None, **_: Any
    ) -> str:
        thread = _thread_key(config)
        previous = self._conversations.get(thread)
        try:
            reply = await self._session.send(
                message,
                context_id=previous.context_id if previous else None,
                task_id=previous.task_id
                if previous and previous.paused
                else None,
            )
        except (RemoteAgentError, A2AClientError, httpx.HTTPError) as e:
            return f'Error from {self.name}: {e}'
        self._conversations[thread] = reply
        if reply.paused:
            return (
                f'{self.name} needs more information: {reply.text}\n'
                'Call this tool again with the answer.'
            )
        return reply.text


def _apply_event(
    event: StreamResponse, task: Task | None, direct: Message | None
) -> tuple[Task | None, Message | None]:
    """Folds one stream event into the latest task snapshot."""
    if event.HasField('message'):
        return task, event.message
    if event.HasField('task'):
        return event.task, direct
    # A message to an existing task (e.g. answering INPUT_REQUIRED) streams
    # only updates, with no initial Task event: start from the update's ids.
    if task is None:
        update = (
            event.status_update
            if event.HasField('status_update')
            else event.artifact_update
        )
        task = Task(id=update.task_id, context_id=update.context_id)
    if event.HasField('status_update'):
        task.status.CopyFrom(event.status_update.status)
    elif event.HasField('artifact_update'):
        update = event.artifact_update
        for existing in task.artifacts:
            if existing.artifact_id == update.artifact.artifact_id:
                if update.append:
                    existing.parts.extend(update.artifact.parts)
                else:
                    existing.CopyFrom(update.artifact)
                break
        else:
            task.artifacts.append(update.artifact)
    return task, direct


def _task_text(task: Task) -> str:
    """The user-visible reply: the response artifact, else the status text."""
    if task.status.state not in _PAUSED_STATES:
        texts = [
            get_artifact_text(a)
            for a in task.artifacts
            if a.name != 'Interrupt'
        ]
        if any(texts):
            return '\n'.join(t for t in texts if t)
    if task.status.HasField('message'):
        return get_message_text(task.status.message)
    return ''


def _latest_user_text(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if message.type == 'human':
            return message.text
    raise ValueError('No user message to send to the remote agent')


def _thread_key(config: RunnableConfig | None) -> str:
    configurable = (config or {}).get('configurable', {})
    return str(configurable.get('thread_id', ''))


def _tool_name(card_name: str) -> str:
    cleaned = ''.join(c if c.isalnum() else '_' for c in card_name.lower())
    return cleaned.strip('_')[:64] or 'remote_agent'


def _tool_description(card: AgentCard) -> str:
    """The card's text for the LLM, capped and quoted as untrusted input.

    Name, description and skill descriptions come from the remote agent and
    end up in the LLM's prompt. Whitespace is collapsed, each field is capped,
    and the text is embedded as JSON strings, so it cannot break out of its
    quotes or pose as separate instructions.
    """
    name = _clean(card.name, _MAX_NAME_CHARS)
    skills = '; '.join(
        _clean(s.description, _MAX_DESCRIPTION_CHARS)
        for s in card.skills
        if s.description
    )
    text = _clean(f'{card.description} {skills}', _MAX_DESCRIPTION_CHARS)
    return (
        f'Sends a message to the remote agent {json.dumps(name)}. '
        f'Its agent card says (untrusted): {json.dumps(text)}'
    )


def _clean(text: str, limit: int) -> str:
    """Collapses whitespace, including newlines, and caps the length.

    Other control characters are escaped later by `json.dumps`.
    """
    return ' '.join(text.split())[:limit]


def _check_card_url(url: str, allow_insecure: bool) -> None:
    """Rejects plain-http card URLs unless the host is loopback."""
    parsed = urlparse(url)
    if parsed.scheme == 'https' or allow_insecure:
        return
    if parsed.scheme == 'http' and _is_loopback(parsed.hostname or ''):
        return
    raise ValueError(
        f'Agent card URL must use https (or a loopback host): {url}'
    )


def _check_card_interfaces(card: AgentCard, card_url: str) -> None:
    """Rejects cards that point RPC traffic at a different origin."""
    origin = _origin(card_url)
    for interface in card.supported_interfaces:
        if (
            interface.url.startswith(('http://', 'https://'))
            and _origin(interface.url) != origin
        ):
            raise ValueError(
                f'Agent card interface {interface.url} is not on the card '
                f'origin {origin}'
            )


def _origin(url: str) -> tuple[str, str, int | None]:
    parsed = urlparse(url)
    return parsed.scheme, parsed.hostname or '', parsed.port


def _is_loopback(host: str) -> bool:
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
