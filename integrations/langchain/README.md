# a2a-sdk-langchain

> **Prototype.** Built to explore the design for b/584212539. The API is not
> final and the package is not published. Design doc: [`docs/design.md`](docs/design.md).

[A2A protocol](https://a2a-protocol.org/) integration for LangChain and
LangGraph, built on [`a2a-sdk`](https://github.com/a2aproject/a2a-python).

| API | Direction | What it does |
|---|---|---|
| `to_a2a(graph, url=...)` | inbound | Serves a compiled LangGraph graph as an A2A agent (JSON-RPC, HTTP+JSON, agent card). |
| `A2ARemoteGraph(card_url)` | outbound | A graph node that forwards the conversation to a remote A2A agent. The graph's edges decide when it runs. |
| `A2ATool.from_card_url(card_url)` | outbound | A LangChain tool that sends a message to a remote A2A agent. The LLM decides when to call it. |

## Serve a graph

```python
import uvicorn
from a2a_langchain import to_a2a

app = to_a2a(graph, url='http://localhost:8000')  # any compiled graph with `messages`
uvicorn.run(app, port=8000)
```

How A2A maps onto LangGraph:

| A2A | LangGraph |
|---|---|
| `contextId` (scoped to the authenticated caller) | `thread_id` |
| new message | `{"messages": [HumanMessage]}` |
| message on an `INPUT_REQUIRED` task | `Command(resume=...)`, from a `{"resume": ...}` DataPart or text |
| `get_stream_writer()` events | `WORKING` status messages |
| `interrupt(value)` | `INPUT_REQUIRED` + an `Interrupt` artifact, same shape as LangGraph Server |
| exception | `FAILED`; the details are logged, and the client gets only an error id |
| `CancelTask` | the run is stopped; the task becomes `CANCELED` |
| second request while the conversation is busy | `REJECTED` |

Token streaming is off by default (`A2AServerConfig(stream_tokens=True)`), because
every LLM call in a graph streams tokens, including internal ones.

## Call a remote agent

```python
from a2a_langchain import A2ARemoteGraph, A2ATool, RemoteAgentState

# As a node: the remote agent is always called at this step.
billing = A2ARemoteGraph('https://billing.example.com').compile()
graph = StateGraph(MyState).add_node('billing', billing)...  # MyState extends RemoteAgentState

# As a tool: the LLM decides.
tool = await A2ATool.from_card_url('https://billing.example.com')
agent = create_agent(model, tools=[tool])
```

When the remote agent returns `INPUT_REQUIRED`, `A2ARemoteGraph` calls `interrupt()`,
which passes the question up to whoever called your graph. On resume it sends only the
answer to the same remote task. `A2ATool` returns the question to the LLM instead.

Card URLs must be https (loopback hosts excepted). A card whose RPC URLs point to
another origin is rejected.

## Samples

No API key needed.

**Client and server in separate processes** (how it runs in practice):
```bash
cd integrations/langchain && uv sync
uv run python samples/travel_agent_server.py   # terminal 1: A2A server (to_a2a)
uv run python samples/concierge_client.py      # terminal 2: chat with the A2A client
```
```
You: Lisbon
Concierge: Which dates do you want to visit Lisbon?
You: June 3-7
Concierge: All set! Booked a trip to Lisbon for June 3-7. Ref TRV-42.
```
The concierge is a LangGraph agent that's only an A2A client. Its `A2ARemoteGraph`
node calls the travel agent over HTTP, and the travel agent's `interrupt()` question
reaches you as a LangGraph interrupt. Use `--travel-url` to point at an agent running
elsewhere.

**Everything in one process:** [`samples/travel_concierge.py`](samples/travel_concierge.py)
serves both agents. A plain A2A client calls the concierge, which is then both a server
and a client, and the sample also shows `A2ATool`.

```bash
uv run python samples/travel_concierge.py
uv run pytest
```

## Known gaps (prototype)

- Remote progress updates are not relayed through `A2ARemoteGraph`; only the final reply
  and questions are.
- The concurrency guard and active-run registry are per process. Several replicas would
  need a shared lock.
- Cancel keeps the checkpoints written before it (LangGraph's default); there is no
  rollback option.
- Only an `interrupt()` pause becomes `INPUT_REQUIRED`. There is no hook yet for agents
  that ask questions through structured LLM output.
- No release-please or publish wiring.
