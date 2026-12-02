"""End-to-end: one LangGraph agent behind to_a2a, called by both client APIs.

The server is a LangGraph booking agent served with `to_a2a`. It is called
over A2A by two LangGraph clients at the same time: a graph that uses
`A2ARemoteGraph` as a node, and an LLM-style caller using `A2ATool`. Each
client gets the server's `interrupt()` question back, answers it, and the
server finishes the booking.
"""

from __future__ import annotations

from typing import Any

from a2a_langchain import A2ARemoteGraph, A2ATool, RemoteAgentState
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from tests.conftest import AGENT_URL, build_booking_graph, client_config


class ParentState(RemoteAgentState):
    """A client graph's state; includes the keys A2ARemoteGraph needs."""


def build_client_graph(http: Any) -> Any:
    """A LangGraph agent that calls the remote booking agent as one node."""
    booking = A2ARemoteGraph(
        AGENT_URL, client_config(http), name='booking'
    ).compile()

    def confirm(state: ParentState) -> dict[str, Any]:
        reply = state['messages'][-1].text
        return {'messages': [{'role': 'assistant', 'content': f'OK: {reply}'}]}

    return (
        StateGraph(ParentState)
        .add_node('booking', booking)
        .add_node('confirm', confirm)
        .add_edge(START, 'booking')
        .add_edge('booking', 'confirm')
        .add_edge('confirm', END)
        .compile(checkpointer=InMemorySaver())
    )


async def test_both_client_apis_against_one_to_a2a_server(
    make_client: Any,
) -> None:
    http = make_client(build_booking_graph())
    graph_client = build_client_graph(http)
    tool_client = await A2ATool.from_card_url(AGENT_URL, client_config(http))
    graph_thread = RunnableConfig(configurable={'thread_id': 'graph-user'})
    tool_thread = RunnableConfig(configurable={'thread_id': 'tool-user'})

    # Both clients start a booking; the server asks each of them a question.
    paused = await graph_client.ainvoke(
        {'messages': [('user', 'Paris')]}, graph_thread, version='v2'
    )
    question = await tool_client.ainvoke({'message': 'Rome'}, tool_thread)

    assert paused.interrupts[0].value['question'] == 'Which dates?'
    assert 'Which dates?' in question

    # Each client answers its own question; the server finishes both.
    done = await graph_client.ainvoke(
        Command(resume='Dec 3-7'), graph_thread, version='v2'
    )
    answer = await tool_client.ainvoke({'message': 'May 1-2'}, tool_thread)

    assert done.value['messages'][-1].text == 'OK: Booked Paris for Dec 3-7'
    assert answer == 'Booked Rome for May 1-2'
