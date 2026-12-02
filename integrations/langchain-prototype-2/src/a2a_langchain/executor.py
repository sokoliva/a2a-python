"""Serve a compiled LangGraph graph as an A2A agent.

Mapping (see the design doc for the reasoning behind each rule):

| A2A                                   | LangGraph                            |
|---------------------------------------|--------------------------------------|
| contextId (+ authenticated caller)    | thread_id                            |
| new message                           | `{"messages": [HumanMessage]}`       |
| message on an INPUT_REQUIRED task     | `Command(resume=...)`                |
| `custom` stream events                | WORKING status messages              |
| `messages` stream tokens              | streamed artifact chunks (optional)  |
| `state.interrupts` non-empty          | INPUT_REQUIRED + `Interrupt` artifact|
| exception                             | FAILED (details logged, not sent)    |
| CancelTask                            | cancel the asyncio task -> CANCELED  |
"""

from __future__ import annotations

import asyncio
import logging
import uuid

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, Interrupt, StreamPart

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.owner_resolver import OwnerResolver, resolve_user_scope
from a2a.server.tasks import TaskUpdater
from a2a.types import (
    Artifact,
    Message,
    Part,
    Task,
    TaskState,
    TaskStatus,
)
from a2a_langchain.converters import (
    ContentToPartConverter,
    PartToContentConverter,
    a2a_message_to_human_message,
    a2a_part_to_content_block,
    content_block_to_a2a_part,
    interrupts_to_artifact,
    langchain_message_to_parts,
    last_ai_message,
    output_keys_reply,
    resume_value_from_message,
)


if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.pregel import Pregel

    from a2a.server.events import EventQueue


logger = logging.getLogger(__name__)

ThreadIdBuilder = Callable[[RequestContext], str]

RESPONSE_ARTIFACT_NAME = 'Assistant Response'
"""Name of the reply artifact; the same as LangGraph Server's."""

_THREAD_NAMESPACE = uuid.UUID('6f1c3a52-6d1e-4c4b-9c0a-a2a1a6c4e0d1')
"""Namespace for thread ids derived with uuid5; fixed so ids stay stable."""


def default_thread_id(
    context: RequestContext,
    owner_resolver: OwnerResolver = resolve_user_scope,
) -> str:
    """Scopes the LangGraph thread to the task owner, as a2a-sdk scopes tasks.

    The owner comes from the same OwnerResolver the task store uses, so a
    deployment that customizes task ownership gets the same thread isolation.
    Owner and contextId are hashed together (uuid5 over a length-prefixed
    pair) so no two pairs can collide, whatever characters they contain.
    """
    owner = owner_resolver(context.call_context)
    context_id = context.context_id or ''
    key = f'{len(owner)}:{owner}{context_id}'
    return str(uuid.uuid5(_THREAD_NAMESPACE, key))


@dataclass
class A2AServerConfig:
    """Hooks that customize how A2A requests map onto a LangGraph graph."""

    owner_resolver: OwnerResolver = resolve_user_scope
    """Resolves the task owner; use the same one as the task store."""

    thread_id_builder: ThreadIdBuilder | None = None
    """Maps a request to the LangGraph thread_id. Defaults to
    `default_thread_id` with `owner_resolver`."""

    part_to_content: PartToContentConverter = a2a_part_to_content_block
    """Converts incoming A2A parts to LangChain content blocks."""

    content_to_part: ContentToPartConverter = content_block_to_a2a_part
    """Converts LangChain content blocks in the reply to A2A parts."""

    stream_tokens: bool = False
    """Stream LLM tokens as artifact chunks. Off by default because every LLM
    call in the graph streams tokens, including internal ones."""

    token_nodes: frozenset[str] | None = None
    """When streaming tokens, only stream those from these graph nodes."""

    graph_config: RunnableConfig = field(default_factory=RunnableConfig)
    """Extra RunnableConfig merged into every run, e.g. `recursion_limit`."""


@dataclass
class _ActiveRun:
    task: asyncio.Task[None]
    thread_id: str


class LangGraphAgentExecutor(AgentExecutor):
    """An `AgentExecutor` that runs a compiled LangGraph graph per request."""

    def __init__(
        self,
        graph: Pregel,
        config: A2AServerConfig | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        """Initializes the executor.

        Args:
            graph: A compiled graph whose state has a `messages` key.
            config: Optional mapping hooks.
            checkpointer: Used when the graph has no checkpointer of its own.
                Multi-turn conversations and interrupts need one; without
                either, an in-memory one is used and a warning is logged.
        """
        if graph.checkpointer is None:
            if checkpointer is None:
                logger.warning(
                    'Graph %r has no checkpointer; using an in-memory one. '
                    'Conversations are lost on restart.',
                    graph.name,
                )
                checkpointer = InMemorySaver()
            # A copy, so the caller's graph object is left unchanged.
            graph = graph.copy(update={'checkpointer': checkpointer})
        self._graph = graph
        self._config = config or A2AServerConfig()
        self._output_keys = _declared_output_keys(graph)
        self._input_key = _text_input_key(graph)
        builder = self._config.thread_id_builder
        resolver = self._config.owner_resolver
        self._thread_id: ThreadIdBuilder = builder or (
            lambda context: default_thread_id(context, resolver)
        )
        self._runs_by_task: dict[str, _ActiveRun] = {}
        self._busy_threads: set[str] = set()

    async def execute(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """Runs one A2A request against the graph."""
        message = context.message
        task_id, context_id = context.task_id, context.context_id
        if message is None or not task_id or not context_id:
            raise ValueError('Request must have a message, task and context')

        updater = TaskUpdater(event_queue, task_id, context_id)
        if context.current_task is None:
            await event_queue.enqueue_event(
                Task(
                    id=task_id,
                    context_id=context_id,
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                    history=[message],
                )
            )

        thread_id = self._thread_id(context)
        if thread_id in self._busy_threads:
            await updater.reject(
                self._agent_message(
                    updater,
                    'Another request in this conversation is still running.',
                )
            )
            return

        base = self._config.graph_config
        run_config = RunnableConfig(
            **{k: v for k, v in base.items() if k != 'configurable'},
            configurable={
                **base.get('configurable', {}),
                'thread_id': thread_id,
            },
        )
        graph_input = await self._build_input(context, run_config)
        if graph_input is None:
            await updater.requires_input(
                self._agent_message(
                    updater,
                    'This task is waiting for input. Reply with an answer '
                    'to the pending question.',
                )
            )
            return

        self._busy_threads.add(thread_id)
        run = asyncio.create_task(
            self._run(graph_input, run_config, updater),
            name=f'langgraph:{task_id}',
        )
        self._runs_by_task[task_id] = _ActiveRun(run, thread_id)
        try:
            await run
        except asyncio.CancelledError:
            if not run.cancelled():
                raise
        finally:
            self._runs_by_task.pop(task_id, None)
            self._busy_threads.discard(thread_id)

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """Stops the run for the task and marks it CANCELED.

        LangGraph keeps the checkpoints of steps that finished before the
        cancel; the next turn in the conversation sees them.
        """
        task_id, context_id = context.task_id, context.context_id
        if not task_id or not context_id:
            raise ValueError('Cancel request must have a task and context')
        active = self._runs_by_task.get(task_id)
        if active is not None:
            active.task.cancel()
            await asyncio.gather(active.task, return_exceptions=True)
        await TaskUpdater(event_queue, task_id, context_id).cancel()

    async def _build_input(
        self, context: RequestContext, run_config: RunnableConfig
    ) -> dict[str, Any] | Command | None:
        """Decides between resuming an interrupt and starting a new turn.

        Returns None when the task is waiting for input but the message
        carries no usable answer.
        """
        message = context.message
        if message is None:
            return None
        task = context.current_task
        waiting = (
            task is not None
            and task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
        )
        if waiting:
            snapshot = await self._graph.aget_state(run_config)
            if snapshot.interrupts:
                value = resume_value_from_message(message)
                if value is None:
                    return None
                return Command(
                    resume=_resume_payload(value, snapshot.interrupts)
                )
        human = a2a_message_to_human_message(
            message, self._config.part_to_content
        )
        if self._input_key is None:
            return {'messages': [human]}
        # A graph without a `messages` key, e.g. state like
        # {"question", "answer"}: the user's text goes into its input key.
        return {self._input_key: human.text}

    async def _run(
        self,
        graph_input: dict[str, Any] | Command,
        run_config: RunnableConfig,
        updater: TaskUpdater,
    ) -> None:
        await updater.start_work()
        token_artifact_id: str | None = None
        try:
            async for part in self._graph.astream(
                graph_input,
                run_config,
                stream_mode=['custom', 'messages'],
                version='v2',
            ):
                token_artifact_id = await self._handle_stream_part(
                    part, updater, token_artifact_id
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            error_id = uuid.uuid4().hex[:8]
            logger.exception('Graph run failed (error id %s)', error_id)
            await updater.failed(
                self._agent_message(
                    updater, f'Agent execution failed (error id {error_id}).'
                )
            )
            return

        snapshot = await self._graph.aget_state(run_config)
        if snapshot.interrupts:
            await self._publish_interrupts(updater, snapshot.interrupts)
            return

        values = snapshot.values
        reply = last_ai_message(
            values.get('messages', [])
        ) or output_keys_reply(values, self._output_keys)
        parts = self._reply_parts(reply)
        if parts:
            await updater.add_artifact(
                parts,
                artifact_id=token_artifact_id,
                name=RESPONSE_ARTIFACT_NAME,
                append=False,
                last_chunk=True,
            )
        await updater.complete()

    async def _handle_stream_part(
        self,
        part: StreamPart[Any, Any],
        updater: TaskUpdater,
        token_artifact_id: str | None,
    ) -> str | None:
        if part['type'] == 'custom':
            text = _progress_text(part['data'])
            if text:
                await updater.start_work(self._agent_message(updater, text))
        elif part['type'] == 'messages' and self._config.stream_tokens:
            chunk, metadata = part['data']
            nodes = self._config.token_nodes
            if (
                nodes is not None
                and metadata.get('langgraph_node') not in nodes
            ):
                return token_artifact_id
            # `.text` covers both string content and a list of content
            # blocks (e.g. Anthropic), and skips reasoning/tool-call blocks.
            text = chunk.text if isinstance(chunk, AIMessageChunk) else ''
            if text:
                first = token_artifact_id is None
                token_artifact_id = token_artifact_id or uuid.uuid4().hex
                await updater.add_artifact(
                    [Part(text=text)],
                    artifact_id=token_artifact_id,
                    name=RESPONSE_ARTIFACT_NAME,
                    append=not first,
                    last_chunk=False,
                )
        return token_artifact_id

    async def _publish_interrupts(
        self, updater: TaskUpdater, interrupts: tuple[Interrupt, ...]
    ) -> None:
        artifact: Artifact = interrupts_to_artifact(interrupts)
        await updater.add_artifact(
            list(artifact.parts),
            artifact_id=artifact.artifact_id,
            name=artifact.name,
            last_chunk=True,
        )
        question = _progress_text(interrupts[0].value) or 'Input required.'
        await updater.requires_input(self._agent_message(updater, question))

    def _reply_parts(self, reply: BaseMessage | None) -> list[Part]:
        if reply is None:
            return []
        return langchain_message_to_parts(reply, self._config.content_to_part)

    @staticmethod
    def _agent_message(updater: TaskUpdater, text: str) -> Message:
        return updater.new_agent_message(parts=[Part(text=text)])


def _declared_output_keys(graph: Pregel) -> list[str] | None:
    """The keys of the graph's output schema, or None if it has none.

    A graph built with `output_schema=` reports only those keys; otherwise
    its whole state is the output.
    """
    try:
        properties = graph.get_output_jsonschema().get('properties')
    except Exception:  # noqa: BLE001 - no usable schema
        return None
    return list(properties) if properties else None


def _text_input_key(graph: Pregel) -> str | None:
    """Where the user's text goes in a graph that has no `messages` key.

    Returns None for graphs with `messages` (the normal case). Otherwise the
    first required input key, or the first input key if none is required.
    """
    try:
        schema = graph.get_input_jsonschema()
    except Exception:  # noqa: BLE001 - no usable schema
        return None
    properties = list(schema.get('properties') or {})
    if not properties or 'messages' in properties:
        return None
    required = schema.get('required') or []
    return required[0] if required else properties[0]


def _resume_payload(value: Any, interrupts: tuple[Interrupt, ...]) -> Any:
    """Builds the `Command(resume=...)` value.

    One pending interrupt takes the value as is. Several pending interrupts
    need `{interrupt_id: value}`: a map keyed by pending ids is passed
    through, and any other value answers every pending interrupt.
    """
    if len(interrupts) == 1:
        return value
    pending = {i.id for i in interrupts}
    if isinstance(value, dict) and value and set(value) <= pending:
        return value
    return dict.fromkeys(pending, value)


def _progress_text(value: Any) -> str:
    """Best-effort human-readable text for a progress or interrupt value."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ('question', 'message', 'progress', 'text'):
            if isinstance(value.get(key), str):
                return value[key]
    return ''


__all__ = [
    'RESPONSE_ARTIFACT_NAME',
    'A2AServerConfig',
    'LangGraphAgentExecutor',
    'default_thread_id',
]
