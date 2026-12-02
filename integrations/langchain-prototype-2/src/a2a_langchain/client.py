"""Call a remote A2A agent from LangChain and LangGraph.

`_A2ARemoteAgentSession` holds the protocol logic once (card checks, sending,
collecting the reply, tracking remote ids). Two thin adapters expose it:

- `A2ARemoteAgentNode`: a graph node; the graph's edges decide when it runs.
- `A2ATool`: a LangChain tool; the LLM decides when to call it.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import uuid


# Runtime import: pydantic resolves A2ATool's field annotations.
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Annotated, Any
from urllib.parse import urlparse

import httpx

from google.protobuf import json_format, struct_pb2
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    LLMResult,
)
from langchain_core.runnables.config import (
    get_async_callback_manager_for_config,
)
from langchain_core.tools import BaseTool, ToolException

# Runtime import: pydantic resolves A2ATool's field annotations at class
# creation, so this cannot move into the TYPE_CHECKING block.
from langchain_core.tools.base import ArgsSchema  # noqa: TC002
from langgraph.config import get_config, get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import get_runtime
from langgraph.types import interrupt
from pydantic import BaseModel, Field, PrivateAttr
from typing_extensions import NotRequired, Self, TypedDict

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
    CancelTaskRequest,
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


logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 600.0
"""Seconds; matches ADK's RemoteA2aAgent default."""

CANCEL_TIMEOUT = 5.0
"""Seconds to wait for the remote agent to accept a cancel request."""

STRUCTURED_INPUT_EXTENSION = 'https://github.com/a2aproject/experimental-ext-structured-input/tree/main/v1'
"""URI of the A2A Structured Input extension (schema-based input requests)."""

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
class A2AInputRequest:
    """A question from a remote task that is waiting for input."""

    text: str
    schema: dict[str, Any] | None = None
    """JSON Schema of the expected answer (Structured Input extension)."""
    id: str | None = None
    """The request's id, copied into a structured answer."""


InputHandler = Callable[
    [A2AInputRequest, Any], Awaitable[str | dict[str, Any] | None]
]
"""Gets the question and the run's context; returns the answer, or None to
decline. The context is what the app passed as `ainvoke(..., context=...)`,
or None when the tool is called outside a graph."""


@dataclass
class RemoteReply:
    """The outcome of one exchange with a remote agent."""

    text: str
    state: TaskState
    context_id: str
    task_id: str | None
    input_request: A2AInputRequest | None = None
    """The question, while the remote task is waiting for input."""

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


class _A2ARemoteAgentSession:
    """Holds the connection to one remote A2A agent for repeated calls.

    It resolves and checks the agent card once, keeps the a2a-sdk client and
    HTTP connection, and sends messages. Conversation ids are passed per
    call, not stored here.
    """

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
        content: str | list[Part],
        context_id: str | None = None,
        task_id: str | None = None,
        on_event: Callable[[StreamResponse], Awaitable[None]] | None = None,
    ) -> RemoteReply:
        """Sends one message and returns the remote agent's reply.

        Args:
            content: The message text, or its parts.
            context_id: The remote conversation to continue, if any.
            task_id: The remote task to resume; only valid while that task
                is waiting for input.
            on_event: Called with each stream event as it arrives (used to
                forward progress and tokens).
        """
        client = await self._get_client()
        message = Message(
            role=Role.ROLE_USER,
            message_id=str(uuid.uuid4()),
            parts=[Part(text=content)] if isinstance(content, str) else content,
            context_id=context_id or '',
            task_id=task_id or '',
        )
        task: Task | None = None
        direct: Message | None = None
        try:
            async for event in client.send_message(
                SendMessageRequest(message=message),
                context=ClientCallContext(timeout=self._config.timeout),
            ):
                task, direct = _apply_event(event, task, direct)
                if on_event is not None:
                    await on_event(event)
        except asyncio.CancelledError:
            # The caller (e.g. a graph run) was cancelled while the remote
            # task was still open: ask the remote agent to stop it too.
            # shield: a second cancel must not abort this request.
            if task is not None and not _is_terminal(task.status.state):
                await asyncio.shield(self._cancel_remote(task.id))
            raise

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
            input_request=_input_request(task)
            if task.status.state in _PAUSED_STATES
            else None,
        )
        if reply.state in _FAILED_STATES:
            raise RemoteAgentError(
                f'Remote agent ended in {TaskState.Name(reply.state)}: '
                f'{reply.text or "no details"}'
            )
        return reply

    async def _cancel_remote(self, task_id: str) -> None:
        """Asks the remote agent to cancel a task. Never raises.

        Short timeout and errors only logged, so a slow or unreachable remote
        agent can't hold up the cancellation.
        """
        try:
            client = await self._get_client()
            await asyncio.wait_for(
                client.cancel_task(CancelTaskRequest(id=task_id)),
                timeout=CANCEL_TIMEOUT,
            )
        except Exception:  # noqa: BLE001 - best effort, never raise
            logger.warning('Could not cancel remote task %s', task_id)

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
    """State for `A2ARemoteAgentNode`.

    The remote ids live in graph state, so the checkpointer persists them per
    thread and they survive restarts. Extend this in a parent graph's state to
    keep one remote conversation across turns.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    a2a_context_id: NotRequired[str | None]
    a2a_task_id: NotRequired[str | None]
    a2a_question: NotRequired[str | None]
    a2a_error: NotRequired[str | None]
    """Why the last remote call failed, or None if it succeeded."""


class A2ARemoteAgentNode:
    """A graph node that forwards the conversation to a remote A2A agent.

    Add it to a graph directly:

        parent.add_node('billing', A2ARemoteAgentNode('https://billing.example.com'))

    The latest user message is sent. When the remote agent asks for input,
    the node calls `interrupt()` with the question and, on resume, sends only
    the answer to the same remote task. The parent graph's state must include
    the `RemoteAgentState` keys, and the parent needs a checkpointer.

    Internally the node is a small compiled graph with two steps, sending and
    asking. They are separate on purpose: LangGraph re-runs an interrupted
    step from its first line, so the step that interrupts must not also be
    the one that sent the original message.
    """

    def __init__(
        self,
        card_url: str,
        config: A2AClientConfig | None = None,
        name: str = 'remote_agent',
    ) -> None:
        """Initializes the node; nothing is fetched until first use."""
        self.session = _A2ARemoteAgentSession(card_url, config)
        self.name = name
        # ty does not match TypedDict classes against LangGraph's StateLike
        # protocol (LangGraph's own MessagesState fails the same way).
        self.graph: CompiledStateGraph[Any, Any, Any, Any] = (
            StateGraph(RemoteAgentState)  # ty: ignore[invalid-argument-type]
            .add_node('send', self._send)
            .add_node('ask', self._ask)
            .add_edge(START, 'send')
            .add_conditional_edges('send', _route_after_reply)
            .add_conditional_edges('ask', _route_after_reply)
            .compile(name=name)
        )

    async def __call__(
        self, state: RemoteAgentState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Runs as a step of the parent graph (called by LangGraph)."""
        # Events must be emitted from this (outer) node: events from the
        # internal graph reach the app's stream only with subgraphs=True.
        token = _OUTER_NODE.set((config, get_stream_writer()))
        try:
            return await self.graph.ainvoke(state, config)
        finally:
            _OUTER_NODE.reset(token)

    async def _send(self, state: RemoteAgentState) -> dict[str, Any]:
        try:
            async with _RemoteStream(self.name) as stream:
                reply = await self.session.send(
                    _latest_user_text(state['messages']),
                    context_id=state.get('a2a_context_id'),
                    on_event=stream.on_event,
                )
        except (RemoteAgentError, A2AClientError, httpx.HTTPError) as e:
            return self._failure(e)
        return self._state_update(reply, stream.message_id)

    async def _ask(self, state: RemoteAgentState) -> dict[str, Any]:
        answer = interrupt(
            {'question': state.get('a2a_question'), 'agent': self.name}
        )
        try:
            async with _RemoteStream(self.name) as stream:
                reply = await self.session.send(
                    str(answer),
                    context_id=state.get('a2a_context_id'),
                    task_id=state.get('a2a_task_id'),
                    on_event=stream.on_event,
                )
        except (RemoteAgentError, A2AClientError, httpx.HTTPError) as e:
            return self._failure(e)
        return self._state_update(reply, stream.message_id)

    def _failure(self, error: Exception) -> dict[str, Any]:
        """Records a failed remote call without adding to the conversation.

        The reason goes to the `a2a_error` state key, so the graph can decide
        what to do (and what, if anything, to tell the user), and to a
        warning log for operators.
        """
        reason = str(error) or type(error).__name__
        logger.warning('Remote agent %r call failed: %s', self.name, reason)
        # The remote conversation (contextId) is kept; only the failed task
        # is dropped, so the next turn starts a new remote task.
        return {'a2a_task_id': None, 'a2a_question': None, 'a2a_error': reason}

    def _state_update(
        self, reply: RemoteReply, message_id: str | None = None
    ) -> dict[str, Any]:
        if reply.paused:
            return {
                'a2a_context_id': reply.context_id,
                'a2a_task_id': reply.task_id,
                'a2a_question': reply.text,
                'a2a_error': None,
            }
        return {
            'messages': [
                # Same id as the streamed tokens, so the app can match them.
                AIMessage(content=reply.text, name=self.name, id=message_id)
            ],
            'a2a_context_id': reply.context_id,
            'a2a_task_id': None,
            'a2a_question': None,
            'a2a_error': None,
        }


def _route_after_reply(state: RemoteAgentState) -> str:
    return 'ask' if state.get('a2a_task_id') else END


_OUTER_NODE: ContextVar[tuple[RunnableConfig, Callable[[Any], None]] | None] = (
    ContextVar('a2a_outer_node', default=None)
)
"""The config and stream writer of the parent graph's node being run."""


class _RemoteStream:
    """Forwards one remote call's stream events to the local graph's stream.

    - A WORKING status message becomes a custom event
      `{"progress": <text>, "agent": <name>}` (`stream_mode="custom"`).
    - With `tokens`, response artifact chunks become LLM tokens
      (`stream_mode="messages"`), reported as a chat-model run named after
      the remote agent.

    Outside a graph run (or in a graph that isn't streaming) it does nothing.
    """

    def __init__(self, agent: str, *, tokens: bool = True) -> None:
        self._agent = agent
        self._tokens = tokens
        self._message_id = f'a2a-{uuid.uuid4()}'
        self._text = ''
        self._run: Any = None
        self._writer: Callable[[Any], None] | None = None
        self._config: RunnableConfig | None = None

    @property
    def message_id(self) -> str | None:
        """The streamed tokens' message id, or None if none were streamed."""
        return self._message_id if self._run is not None else None

    async def __aenter__(self) -> Self:
        outer = _OUTER_NODE.get()
        if outer is not None:
            self._config, self._writer = outer
        else:
            # A2ATool: it runs directly in the caller's graph node. Outside
            # a graph run there is no config (RuntimeError) or no LangGraph
            # runtime in it (KeyError), so nothing is forwarded.
            with contextlib.suppress(RuntimeError, KeyError):
                self._writer = get_stream_writer()
                self._config = get_config()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._run is not None:
            message = AIMessage(content=self._text, id=self._message_id)
            await self._run.on_llm_end(
                LLMResult(generations=[[ChatGeneration(message=message)]])
            )

    async def on_event(self, event: StreamResponse) -> None:
        if event.HasField('status_update'):
            status = event.status_update.status
            if (
                status.state == TaskState.TASK_STATE_WORKING
                and status.HasField('message')
                and self._writer is not None
            ):
                text = get_message_text(status.message)
                if text:
                    self._writer({'progress': text, 'agent': self._agent})
        elif event.HasField('artifact_update') and self._tokens:
            update = event.artifact_update
            if update.artifact.name == 'Interrupt' or update.last_chunk:
                # The last chunk repeats the whole reply (to_a2a), or is the
                # final artifact of a non-token-streaming agent.
                return
            text = get_artifact_text(update.artifact, delimiter='')
            if text:
                await self._token_out(text)

    async def _token_out(self, text: str) -> None:
        if self._config is None:
            return
        if self._run is None:
            manager = get_async_callback_manager_for_config(self._config)
            (self._run,) = await manager.on_chat_model_start(
                {'name': self._agent}, [[]], name=self._agent
            )
        self._text += text
        chunk = AIMessageChunk(content=text, id=self._message_id)
        await self._run.on_llm_new_token(
            text, chunk=ChatGenerationChunk(message=chunk)
        )


class _A2AToolInput(BaseModel):
    message: str = Field(description='The message to send to the agent.')


class A2ATool(BaseTool):
    """A LangChain tool that sends a message to a remote A2A agent.

    The tool's name and description come from the agent card (see
    `A2ATool.from_card_url`). The remote conversation is continued across
    calls within the same LangGraph thread.

    If the remote agent asks for input, `input_handler` answers it (e.g. by
    asking the user) while the tool call is still open, so the LLM sees only
    the final result. Without a handler, a plain-text question is returned
    to the LLM, and its next call answers that pending task; a question that
    needs a structured answer can't be answered that way, so the remote task
    is canceled and the LLM is told why.
    """

    args_schema: ArgsSchema | None = _A2AToolInput
    # Remote failures are always reported to the LLM as an error result:
    # LangChain turns the ToolException raised in _arun into
    # ToolMessage(status='error') for an agent's tool call.
    handle_tool_error: bool | str | Callable[[ToolException], Any] | None = True
    input_handler: InputHandler | None = None
    """Answers the remote agent's questions instead of the LLM."""
    _session: _A2ARemoteAgentSession = PrivateAttr()
    _conversations: dict[str, RemoteReply] = PrivateAttr(default_factory=dict)

    @classmethod
    async def from_card_url(
        cls,
        card_url: str,
        config: A2AClientConfig | None = None,
        *,
        input_handler: InputHandler | None = None,
    ) -> A2ATool:
        """Creates a tool whose name and description come from the card."""
        session = _A2ARemoteAgentSession(card_url, config)
        card = await session.card()
        tool = cls(
            name=_tool_name(card.name),
            description=_tool_description(card),
            input_handler=input_handler,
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
            # Progress only: the tool result goes to the LLM, not the user.
            async with _RemoteStream(self.name, tokens=False) as stream:
                reply = await self._session.send(
                    message,
                    context_id=previous.context_id if previous else None,
                    task_id=previous.task_id
                    if previous and previous.paused
                    else None,
                    on_event=stream.on_event,
                )
            # The handler answers the remote agent, so the LLM never sees
            # the question.
            while self.input_handler and reply.paused:
                answer = await self._ask_handler(reply)
                if answer is None:
                    return await self._cancel(
                        thread, reply, 'the user declined the request'
                    )
                reply = await self._session.send(
                    _answer_parts(answer, reply.input_request),
                    context_id=reply.context_id,
                    task_id=reply.task_id,
                )
        except (RemoteAgentError, A2AClientError, httpx.HTTPError) as e:
            # LangChain itself logs nothing for tool failures, so the
            # warning is ours. With handle_tool_error, LangChain turns the
            # ToolException into an error result for the LLM.
            logger.warning('Remote agent %r call failed: %s', self.name, e)
            raise ToolException(
                f'Remote agent {self.name!r} failed: {e}'
            ) from e
        if reply.input_request and reply.input_request.schema is not None:
            # No handler, and the LLM can only answer with text.
            return await self._cancel(
                thread, reply, 'it needs a structured answer'
            )
        self._conversations[thread] = reply
        if reply.paused:
            return (
                f'{self.name} needs more information: {reply.text}\n'
                'Call this tool again with the answer.'
            )
        return reply.text

    async def _ask_handler(
        self, reply: RemoteReply
    ) -> str | dict[str, Any] | None:
        """Calls the input handler with the question and the run's context.

        If the run is cancelled or the handler fails while the remote task
        waits, the remote task is canceled too.
        """
        assert self.input_handler is not None  # noqa: S101 - checked by caller
        request = reply.input_request or A2AInputRequest(text=reply.text)
        try:
            return await self.input_handler(request, _run_context())
        except BaseException:
            if reply.task_id:
                await asyncio.shield(
                    self._session._cancel_remote(reply.task_id)  # noqa: SLF001
                )
            raise

    async def _cancel(
        self, thread: str, reply: RemoteReply, reason: str
    ) -> str:
        """Cancels the waiting remote task and tells the LLM why."""
        if reply.task_id:
            await self._session._cancel_remote(reply.task_id)  # noqa: SLF001
        # Keep the remote conversation, but not the canceled task.
        self._conversations[thread] = replace(
            reply, state=TaskState.TASK_STATE_CANCELED, input_request=None
        )
        return f'{self.name} task was canceled: {reason}.'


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


def _input_request(task: Task) -> A2AInputRequest:
    """The question in a paused task's status message.

    Its text, plus the JSON Schema of an `input_schema` part (Structured
    Input extension) when the remote agent asks for a structured answer.
    """
    message = task.status.message
    request = A2AInputRequest(text=_task_text(task))
    for part in message.parts:
        meta = json_format.MessageToDict(part.metadata).get(
            STRUCTURED_INPUT_EXTENSION
        )
        if (
            part.HasField('data')
            and isinstance(meta, dict)
            and meta.get('type') == 'input_schema'
        ):
            schema = json_format.MessageToDict(part.data)
            request.schema = schema if isinstance(schema, dict) else None
            request.id = meta.get('id')
    return request


def _answer_parts(
    answer: str | dict[str, Any], request: A2AInputRequest | None
) -> list[Part]:
    """The answer as message parts.

    Text becomes a text part; JSON becomes a `structured_input` data part
    carrying the request's id (Structured Input extension).
    """
    if isinstance(answer, str):
        return [Part(text=answer)]
    meta: dict[str, Any] = {'type': 'structured_input'}
    if request is not None and request.id:
        meta['id'] = request.id
    part = Part(data=json_format.ParseDict(answer, struct_pb2.Value()))
    part.metadata.update({STRUCTURED_INPUT_EXTENSION: meta})
    return [part]


def _run_context() -> Any:
    """The LangGraph run context (`ainvoke(..., context=...)`), if any."""
    try:
        return get_runtime().context
    except (AttributeError, RuntimeError):
        # Called outside a graph run: there is no runtime.
        return None


def _is_terminal(state: TaskState) -> bool:
    return state in (*_FAILED_STATES, TaskState.TASK_STATE_COMPLETED)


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
