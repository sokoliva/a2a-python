"""Unit tests for thread_id derivation and checkpointer handling."""

from __future__ import annotations

import logging
import uuid

from typing import TYPE_CHECKING

from a2a_langchain import A2AServerConfig, LangGraphAgentExecutor
from a2a_langchain.executor import default_thread_id
from langgraph.checkpoint.memory import InMemorySaver

from a2a.auth.user import User
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from tests.conftest import build_echo_graph


if TYPE_CHECKING:
    import pytest


class NamedUser(User):
    """An authenticated user with a fixed name."""

    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def is_authenticated(self) -> bool:
        return True

    @property
    def user_name(self) -> str:
        return self._name


def request(context_id: str, user: User | None = None) -> RequestContext:
    call = ServerCallContext(user=user) if user else ServerCallContext()
    return RequestContext(call_context=call, context_id=context_id)


def test_thread_id_is_stable_and_a_uuid() -> None:
    first = default_thread_id(request('ctx-1', NamedUser('alice')))
    again = default_thread_id(request('ctx-1', NamedUser('alice')))

    assert first == again
    assert uuid.UUID(first)


def test_same_context_id_gives_each_owner_their_own_thread() -> None:
    alice = default_thread_id(request('ctx-1', NamedUser('alice')))
    bob = default_thread_id(request('ctx-1', NamedUser('bob')))
    anonymous = default_thread_id(request('ctx-1'))

    assert len({alice, bob, anonymous}) == 3


def test_owner_and_context_id_cannot_be_shuffled_into_a_collision() -> None:
    # With plain "owner:context" joining, both of these would be "a:b:c".
    left = default_thread_id(request('b:c', NamedUser('a')))
    right = default_thread_id(request('c', NamedUser('a:b')))

    assert left != right


def test_custom_owner_resolver_is_used() -> None:
    def tenant_resolver(call: ServerCallContext) -> str:
        return 'shared-tenant'

    alice = default_thread_id(
        request('ctx-1', NamedUser('alice')), tenant_resolver
    )
    bob = default_thread_id(request('ctx-1', NamedUser('bob')), tenant_resolver)

    assert alice == bob


def test_executor_uses_the_configured_owner_resolver() -> None:
    executor = LangGraphAgentExecutor(
        build_echo_graph(),
        A2AServerConfig(owner_resolver=lambda call: 'tenant'),
        checkpointer=InMemorySaver(),
    )

    alice = executor._thread_id(request('ctx-1', NamedUser('alice')))
    bob = executor._thread_id(request('ctx-1', NamedUser('bob')))

    assert alice == bob


def test_checkpointer_argument_is_used_and_graph_left_unchanged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = build_echo_graph()
    saver = InMemorySaver()

    with caplog.at_level(logging.WARNING):
        executor = LangGraphAgentExecutor(graph, checkpointer=saver)

    assert executor._graph.checkpointer is saver
    assert graph.checkpointer is None
    assert 'no checkpointer' not in caplog.text


def test_missing_checkpointer_falls_back_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        executor = LangGraphAgentExecutor(build_echo_graph())

    assert isinstance(executor._graph.checkpointer, InMemorySaver)
    assert 'no checkpointer' in caplog.text


def test_graphs_own_checkpointer_wins() -> None:
    own = InMemorySaver()
    graph = build_echo_graph().copy(update={'checkpointer': own})

    executor = LangGraphAgentExecutor(graph, checkpointer=InMemorySaver())

    assert executor._graph.checkpointer is own
