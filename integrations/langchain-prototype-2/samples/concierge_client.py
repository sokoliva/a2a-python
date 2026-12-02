"""Concierge: a LangGraph agent that is only an A2A client.

    you ──type──► concierge ──A2A──► travel agent
                  (this process,     (travel_agent_server.py,
                   A2A client)        A2A server)

The concierge is not served over A2A. You talk to it in this terminal; its
`A2ARemoteAgentNode` node forwards your message to the travel agent over HTTP.
When the travel agent asks a question, it reaches you as a LangGraph
interrupt, and your answer is sent back to the same remote task.

Terminal 1:  uv run python samples/travel_agent_server.py
Terminal 2:  uv run python samples/concierge_client.py

In a real deployment the travel agent runs elsewhere; pass its URL with
--travel-url (https is required for non-loopback hosts).
"""

from __future__ import annotations

import argparse
import asyncio
import uuid

from typing import Any

import httpx

from a2a_langchain import (
    A2AClientConfig,
    A2ARemoteAgentNode,
    RemoteAgentError,
    RemoteAgentState,
)
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command


class ConciergeState(RemoteAgentState):
    """Includes RemoteAgentState so the remote conversation ids persist."""


def summarize(state: ConciergeState) -> dict[str, Any]:
    """Wraps the travel agent's reply."""
    reply = state['messages'][-1].text
    return {'messages': [{'role': 'assistant', 'content': f'All set! {reply}'}]}


def build_concierge(http: httpx.AsyncClient, travel_url: str) -> Any:
    """Builds the concierge graph with the remote travel agent as a node."""
    travel = A2ARemoteAgentNode(
        travel_url, A2AClientConfig(httpx_client=http), name='travel'
    )
    return (
        StateGraph(ConciergeState)
        .add_node('travel', travel)
        .add_node('summarize', summarize)
        .add_edge(START, 'travel')
        .add_edge('travel', 'summarize')
        .add_edge('summarize', END)
        # A checkpointer is required to pause on interrupt() and resume.
        .compile(name='Concierge', checkpointer=InMemorySaver())
    )


async def read(prompt: str) -> str | None:
    """Reads a line without blocking the event loop; None on end of input."""
    try:
        return (await asyncio.to_thread(input, prompt)).strip()
    except EOFError:
        return None


async def chat(concierge: Any, travel_url: str) -> None:
    """Runs the conversation loop."""
    # One thread per session: the concierge remembers the conversation, and
    # its A2ARemoteAgentNode node keeps the remote contextId in this thread.
    thread = RunnableConfig(configurable={'thread_id': str(uuid.uuid4())})
    while True:
        text = await read('You: ')
        if text is None or text in {'/quit', '/exit'}:
            return
        if not text:
            continue
        try:
            result = await concierge.ainvoke(
                {'messages': [HumanMessage(text)]}, thread, version='v2'
            )
            # The travel agent asked something (A2A INPUT_REQUIRED).
            while result.interrupts:
                question = result.interrupts[0].value['question']
                answer = await read(f'Concierge: {question}\nYou: ')
                if answer is None:
                    return
                result = await concierge.ainvoke(
                    Command(resume=answer), thread, version='v2'
                )
        except (httpx.HTTPError, RemoteAgentError) as e:
            print(f'Concierge: travel agent at {travel_url} failed: {e!r}')
            continue
        print(f'Concierge: {result.value["messages"][-1].text}')


async def main() -> None:
    """Starts the interactive concierge."""
    parser = argparse.ArgumentParser(description='A2A client concierge')
    parser.add_argument('--travel-url', default='http://127.0.0.1:8201')
    args = parser.parse_args()

    print(f'Concierge ready. Travel agent: {args.travel_url}')
    print('Type a city to book a trip, /quit to exit.')
    async with httpx.AsyncClient(timeout=30) as http:
        await chat(build_concierge(http, args.travel_url), args.travel_url)


if __name__ == '__main__':
    asyncio.run(main())
