"""Serve any LangChain Runnable, not only LangGraph graphs.

A plain Runnable (an LCEL chain such as `prompt | model | parser`) keeps no
state between calls, while an A2A client sends only the new message and
expects the server to remember the conversation by contextId.

`runnable_as_graph` closes that gap by wrapping the Runnable in a one-node
LangGraph graph. The graph's checkpointer stores the conversation per
thread, so the existing executor serves the chain with memory, streaming,
cancel and busy-thread rejection unchanged. LangGraph's own persistence is
what LangChain recommends for memory; `RunnableWithMessageHistory` is
deprecated in favor of it.

A plain Runnable cannot pause, so it never reports INPUT_REQUIRED. A question
the model asks in its reply completes the task, and the caller answers with a
new message in the same context, which the stored history makes work.

What is stored per conversation is the user's messages and the Runnable's
final replies. An agent's intermediate tool calls and results are internal to
it and are not kept, unless `keep_all_messages=True`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.pregel import Pregel

from a2a_langchain.converters import structured_reply


if TYPE_CHECKING:
    from langchain_core.runnables import Runnable


InputMapper = Callable[[Sequence[BaseMessage]], Any]
"""Builds the Runnable's input from the conversation so far."""

OutputMapper = Callable[[Any], BaseMessage | Sequence[BaseMessage]]
"""Turns the Runnable's output into the reply message(s)."""


class RunnableNotSupportedError(TypeError):
    """The Runnable cannot be served as is; the message says what to change."""


def messages_input(messages: Sequence[BaseMessage]) -> dict[str, Any]:
    """`{"messages": [...]}`, for a chat prompt with a MessagesPlaceholder."""
    return {'messages': list(messages)}


def last_text_input(messages: Sequence[BaseMessage]) -> str:
    """The latest message as one string, for a chain that takes plain text."""
    return messages[-1].text if messages else ''


def messages_list_input(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """The conversation as a list of messages, e.g. for a bare chat model."""
    return list(messages)


def variable_input(name: str) -> InputMapper:
    """`{name: latest text}`, for a prompt with one variable, e.g. `{text}`."""

    def mapper(messages: Sequence[BaseMessage]) -> dict[str, str]:
        return {name: last_text_input(messages)}

    return mapper


def default_output(output: Any) -> BaseMessage | Sequence[BaseMessage]:
    """Turns a Runnable's output into the reply.

    - A message or string is the reply as is (text, images, files).
    - `{"messages": [...]}` (an agent's output) gives its messages.
    - `{"output": ...}` (legacy agent executors) gives that value as text.
    - Other structured output (a dict, a Pydantic model, a list, a number),
      e.g. from `JsonOutputParser` or `with_structured_output`, is sent as an
      A2A data part.
    - Output that is not an answer (no output, a prompt with no model after
      it, retrieved documents) is an error, since it means the chain is
      incomplete.
    """
    if isinstance(output, BaseMessage):
        return output
    if isinstance(output, str):
        return AIMessage(content=output)
    if isinstance(output, dict) and 'messages' in output:
        return output['messages']
    if isinstance(output, dict) and 'output' in output:
        return AIMessage(content=str(output['output']))
    if (
        output is None
        or isinstance(output, PromptValue)
        or _is_documents(output)
    ):
        raise RunnableNotSupportedError(
            f'The Runnable returned {_describe(output)}, which is not an '
            'answer. Add the missing step (e.g. a chat model after a prompt) '
            'or pass output_mapper.'
        )
    try:
        return structured_reply(output)
    except TypeError as e:
        raise RunnableNotSupportedError(
            f'The Runnable returned {type(output).__name__}, which to_a2a '
            'cannot send as text or JSON. Pass output_mapper, e.g. '
            'output_mapper=lambda out: AIMessage(content=str(out)).'
        ) from e


def _is_documents(output: Any) -> bool:
    return (
        isinstance(output, list)
        and bool(output)
        and all(isinstance(item, Document) for item in output)
    )


def _describe(output: Any) -> str:
    if output is None:
        return 'None'
    if _is_documents(output):
        return 'a list of Documents'
    return type(output).__name__


def infer_input_mapper(runnable: Runnable[Any, Any]) -> InputMapper:
    """Picks how to feed the conversation to a Runnable from its input schema.

    Called when to_a2a is set up, so a Runnable whose input can't be built
    fails then, with a message saying what to pass, not on the first request.
    """
    schema = runnable.get_input_jsonschema()
    properties = schema.get('properties') or {}
    required = schema.get('required') or list(properties)
    if 'messages' in properties:
        return messages_input
    if schema.get('type') == 'string':
        return last_text_input
    if schema.get('type') == 'object' and len(required) == 1:
        return variable_input(required[0])
    if schema.get('type') == 'object' and required:
        raise RunnableNotSupportedError(
            f'The Runnable takes the variables {sorted(required)}, and to_a2a '
            'cannot tell which one holds the user message. Pass input_mapper, '
            "e.g. input_mapper=lambda msgs: {'question': msgs[-1].text, ...}."
        )
    # No usable schema (a lambda, or a chat model accepting several input
    # types): the conversation as a list of messages fits most of these.
    return messages_list_input


def runnable_as_graph(  # noqa: PLR0913
    runnable: Runnable[Any, Any],
    *,
    input_mapper: InputMapper | None = None,
    output_mapper: OutputMapper = default_output,
    name: str | None = None,
    max_history_messages: int | None = None,
    keep_all_messages: bool = False,
) -> Pregel:
    """Wraps a Runnable in a one-node graph over the conversation messages.

    The node is a LangChain pipe: build the input from the conversation, run
    the Runnable, wrap its output as a state update. Its LLM tokens stream
    like any graph node's, and it is not compiled with a checkpointer: the
    executor attaches one.

    Args:
        runnable: Any Runnable except a LangGraph graph.
        input_mapper: Builds the Runnable's input. Inferred from its input
            schema when omitted (see `infer_input_mapper`).
        output_mapper: Turns the Runnable's output into the reply.
        name: Graph name; defaults to the Runnable's `run_name` or class.
        max_history_messages: Pass at most this many of the latest messages
            to the Runnable. The full conversation is still stored.
        keep_all_messages: Store every message the Runnable returns,
            including an agent's tool calls. By default only the final reply
            is stored, so internal steps don't leak into later turns.
    """
    _reject_own_history(runnable)
    if max_history_messages is not None and max_history_messages < 1:
        raise ValueError('max_history_messages must be at least 1')
    to_input = input_mapper or infer_input_mapper(runnable)

    def from_state(state: MessagesState) -> Any:
        messages = state['messages']
        if max_history_messages is not None:
            messages = messages[-max_history_messages:]
        return to_input(messages)

    def to_state_update(output: Any) -> dict[str, list[BaseMessage]]:
        reply = output_mapper(output)
        replies = [reply] if isinstance(reply, BaseMessage) else list(reply)
        if not keep_all_messages:
            replies = _final_reply(replies)
        return {'messages': replies}

    node = (
        RunnableLambda(from_state) | runnable | RunnableLambda(to_state_update)
    )
    graph_name = name or _runnable_name(runnable)
    return (
        StateGraph(MessagesState)  # ty: ignore[invalid-argument-type]
        .add_node('runnable', node)
        .add_edge(START, 'runnable')
        .add_edge('runnable', END)
        .compile(name=graph_name)
    )


def _final_reply(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The last AI message with content, i.e. the user-visible answer.

    An agent may return the whole conversation plus its tool calls and tool
    results; those are internal steps, not part of what the caller sees.
    """
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content:
            return [message]
    return messages[-1:]


def _reject_own_history(runnable: Runnable[Any, Any]) -> None:
    """Rejects Runnables that already keep their own conversation history."""
    if isinstance(runnable, RunnableWithMessageHistory):
        raise RunnableNotSupportedError(
            'This Runnable keeps its own history (RunnableWithMessageHistory), '
            'but to_a2a already keeps the conversation per contextId. Pass '
            'the chain you wrapped in RunnableWithMessageHistory instead.'
        )


def _runnable_name(runnable: Runnable[Any, Any]) -> str:
    """`run_name` from `with_config(...)` if set, else the class-based name."""
    config = getattr(runnable, 'config', None) or {}
    return config.get('run_name') or runnable.get_name()


def as_graph(
    agent: Runnable[Any, Any],
    *,
    input_mapper: InputMapper | None = None,
    output_mapper: OutputMapper | None = None,
    max_history_messages: int | None = None,
    keep_all_messages: bool = False,
) -> Pregel:
    """Returns LangGraph graphs unchanged and wraps any other Runnable."""
    if isinstance(agent, Pregel):
        options = (input_mapper, output_mapper, max_history_messages)
        if any(o is not None for o in options) or keep_all_messages:
            raise ValueError(
                'input_mapper, output_mapper, max_history_messages and '
                'keep_all_messages apply only to plain Runnables; a LangGraph '
                'graph reads and writes its own state.'
            )
        return agent
    return runnable_as_graph(
        agent,
        input_mapper=input_mapper,
        output_mapper=output_mapper or default_output,
        max_history_messages=max_history_messages,
        keep_all_messages=keep_all_messages,
    )
