"""The agent card: what callers' LLMs read to decide when to call the agent.

LangChain agents have no description field, so `description` is always
required. `name` is required unless the agent has its own.
"""

from __future__ import annotations

from typing import Any

import pytest

from a2a_langchain import to_a2a
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, MessagesState, StateGraph
from starlette.testclient import TestClient

from a2a.types import AgentCard
from tests.conftest import AGENT_URL, build_echo_graph


def served_card(app: object) -> dict[str, object]:
    with TestClient(app) as client:  # ty: ignore[invalid-argument-type]
        return client.get('/.well-known/agent-card.json').json()


def unnamed_graph() -> Any:
    return (
        StateGraph(MessagesState)
        .add_node('n', lambda state: {})
        .add_edge(START, 'n')
        .add_edge('n', END)
        .compile()
    )


def test_description_is_required() -> None:
    with pytest.raises(ValueError, match='description'):
        to_a2a(build_echo_graph(), url=AGENT_URL)


def test_named_graph_needs_only_a_description() -> None:
    app = to_a2a(build_echo_graph(), url=AGENT_URL, description='Echoes text')

    card = served_card(app)

    assert card['name'] == 'echo'
    assert card['description'] == 'Echoes text'


def test_graph_with_the_default_name_needs_a_name() -> None:
    with pytest.raises(ValueError, match='needs a name'):
        to_a2a(unnamed_graph(), url=AGENT_URL, description='d')


def test_plain_runnable_needs_a_name() -> None:
    with pytest.raises(ValueError, match='needs a name'):
        to_a2a(RunnableLambda(lambda _: 'x'), url=AGENT_URL, description='d')


def test_run_name_counts_as_the_runnables_name() -> None:
    chain = RunnableLambda(lambda _: 'x').with_config(run_name='summarizer')

    card = served_card(to_a2a(chain, url=AGENT_URL, description='Summarizes'))

    assert card['name'] == 'summarizer'


def test_name_argument_wins_over_the_agents_own_name() -> None:
    app = to_a2a(
        build_echo_graph(), url=AGENT_URL, name='parrot', description='d'
    )

    assert served_card(app)['name'] == 'parrot'


def test_full_agent_card_needs_neither() -> None:
    card = AgentCard(name='custom', description='A hand-written card')

    app = to_a2a(RunnableLambda(lambda _: 'x'), url=AGENT_URL, agent_card=card)

    assert served_card(app)['name'] == 'custom'
