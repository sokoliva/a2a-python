"""Travel agent: the A2A server half of the client/server sample.

A LangGraph agent served over A2A with `to_a2a`. It asks for travel dates
with `interrupt()`, which A2A clients see as `INPUT_REQUIRED`.

Terminal 1:  uv run python samples/travel_agent_server.py
Terminal 2:  uv run python samples/concierge_client.py

Any A2A client can call it, not only the concierge. The agent card is at
http://127.0.0.1:8201/.well-known/agent-card.json.
"""

from __future__ import annotations

import argparse

from typing import Any

import uvicorn

from a2a_langchain import to_a2a
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt


def book_trip(state: MessagesState) -> dict[str, Any]:
    """Asks for dates with interrupt(), then books."""
    city = state['messages'][-1].text
    dates = interrupt({'question': f'Which dates do you want to visit {city}?'})
    print(f'[travel agent] booking {city} for {dates}', flush=True)
    return {
        'messages': [
            {
                'role': 'assistant',
                'content': f'Booked a trip to {city} for {dates}. Ref TRV-42.',
            }
        ]
    }


travel_graph = (
    StateGraph(MessagesState)
    .add_node('book_trip', book_trip)
    .add_edge(START, 'book_trip')
    .add_edge('book_trip', END)
    .compile(name='Travel Agent')
)


def main() -> None:
    """Serves the travel agent until Ctrl+C."""
    parser = argparse.ArgumentParser(description='A2A travel agent server')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8201)
    args = parser.parse_args()

    url = f'http://{args.host}:{args.port}'
    print(f'Travel agent serving A2A at {url} (Ctrl+C to stop)')
    app = to_a2a(
        travel_graph, url=url, description='Books trips; asks for travel dates.'
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
