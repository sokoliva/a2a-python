# a2a-sdk-langchain

> **Prototype 2.** Same as prototype 1 (`../langchain`), plus `to_a2a` accepts any
> LangChain Runnable, not only LangGraph graphs. Built to explore the design for
> b/584212539. The API is not final and the package is not published.

[A2A protocol](https://a2a-protocol.org/) integration for LangChain and
LangGraph, built on [`a2a-sdk`](https://github.com/a2aproject/a2a-python).

| API | Direction | What it does |
|---|---|---|
| `to_a2a(agent, url=...)` | inbound | Serves a LangGraph graph or any LangChain Runnable (e.g. an LCEL chain) as an A2A agent (JSON-RPC, HTTP+JSON, agent card). |
| `A2ARemoteAgentNode(card_url)` | outbound | A graph node that forwards the conversation to a remote A2A agent. The graph's edges decide when it runs. |
| `A2ATool.from_card_url(card_url)` | outbound | A LangChain tool that sends a message to a remote A2A agent. The LLM decides when to call it. |

## Serve a graph

```python
import uvicorn
from a2a_langchain import to_a2a

app = to_a2a(graph, url='http://localhost:8000', description='Books trips')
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

The agent card is what callers' LLMs read to decide when to call the agent, and
LangChain agents have no description field to take it from:
- `description` is required, unless you pass `agent_card=`. It's optional in the
  signature only so that a full card doesn't need it twice; `to_a2a` checks it when
  it's called.
- `name` is required unless you pass `agent_card=` or the agent has its own:
  `create_agent(name=...)`, `compile(name=...)` or `.with_config(run_name=...)`.
- `agent_card=` serves your own complete card instead. The generated card has one
  generic skill, text-only input and output, no security schemes and version
  `1.0.0`; write your own card when you need real skills with examples, OAuth or
  API-key security, other input/output types, or provider details.

Token streaming is off by default (`A2AServerConfig(stream_tokens=True)`), because
every LLM call in a graph streams tokens, including internal ones.

## Serve a plain Runnable

```python
chain = prompt | model | StrOutputParser()          # an LCEL chain, not a graph
app = to_a2a(chain, url='http://localhost:8000', name='trip_booker',
             description='Books trips')
```

A plain Runnable keeps no state between calls, but an A2A client sends only the new
message. `to_a2a` wraps the Runnable in a one-node LangGraph graph, so the graph's
checkpointer keeps the conversation per `contextId`. Memory, streaming, cancel and
busy-thread rejection then work as for any graph. (`RunnableWithMessageHistory` is
deprecated in favor of exactly this: LangGraph persistence.)

| | LangGraph graph | Plain Runnable |
|---|---|---|
| Conversation memory | its checkpointer | added by `to_a2a` |
| `INPUT_REQUIRED` | from `interrupt()` | never: a question in the reply completes the task, and the answer comes as a new message in the same context |
| Input | its own state | picked from the Runnable's input schema when `to_a2a` is called: `{"messages": [...]}` for a `MessagesPlaceholder`, the only variable for a prompt like `{text}`, plain text for `str` input, the message list otherwise. Several variables need `input_mapper`, and `to_a2a` fails right away saying so |
| Output | see below | see below |
| What is stored | its own state | the user's messages and the final replies. An agent's tool calls and results stay internal unless `keep_all_messages=True` |

How the answer reaches the client:

| The graph or chain answers with | A2A reply |
|---|---|
| an AI message with text | text part |
| an AI message with an image or file | file part |
| graph state such as `{"answer": ..., "sources": [...]}` (no AI message) | data part with the output keys (`output_schema` if set, never `messages`) |
| a Pydantic model, dict, list or number (`with_structured_output`, `JsonOutputParser`) | data part |
| `None`, a prompt with no model after it, or retrieved Documents | `FAILED`; the server log says what's missing |

A graph without a `messages` key gets the user's text in its first required input key
(for example `question`).

Other options for plain Runnables:
- `max_history_messages=N` passes only the last N messages to the Runnable, to keep
  prompts bounded. The full conversation is still stored.
- A Runnable that already keeps its own history (`RunnableWithMessageHistory`) is
  rejected: pass the chain inside it, since `to_a2a` keeps the conversation.

## Call a remote agent

```python
from a2a_langchain import A2ARemoteAgentNode, A2ATool, RemoteAgentState

# As a node: the remote agent is always called at this step.
graph = StateGraph(MyState).add_node(  # MyState extends RemoteAgentState
    'billing', A2ARemoteAgentNode('https://billing.example.com')
)

# As a tool: the LLM decides.
tool = await A2ATool.from_card_url('https://billing.example.com')
agent = create_agent(model, tools=[tool])
```

When the remote agent returns `INPUT_REQUIRED`, `A2ARemoteAgentNode` calls `interrupt()`,
which passes the question up to whoever called your graph. On resume it sends only the
answer to the same remote task.

By default `A2ATool` returns the question to the LLM as the tool result, and the LLM's
next call answers it. When the user has to answer and not the LLM (e.g. to approve a
payment), give the tool an `input_handler`. It's called while the tool call is still
open; the answer goes to the same remote task, and the LLM sees only the final result:

```python
async def ask_user(request: A2AInputRequest, context: RunContext) -> str | dict | None:
    # request.text:   "Approve the payment of $420?"
    # request.schema: JSON Schema of the expected answer, or None
    await context.websocket.send_json({'question': request.text, 'schema': request.schema})
    return await context.websocket.receive_json()  # the answer, or None to decline

tool = await A2ATool.from_card_url('https://billing.example.com', input_handler=ask_user)
agent = create_agent(model, tools=[tool], context_schema=RunContext)
# Per request: the app passes this user's connection to the run
await agent.ainvoke({'messages': [...]}, context=RunContext(websocket=ws))
```

`context` is LangGraph's run context (`ainvoke(..., context=...)`), or `None` when the
tool is called outside a graph. A dict answer is sent as a data part for the remote
agent's schema ([Structured Input extension](https://github.com/a2aproject/experimental-ext-structured-input/tree/main/v1)).
Returning `None` cancels the remote task and tells the LLM. Without a handler, a
question that needs a structured answer can't be answered through the tool's text
argument, so the tool cancels the remote task and tells the LLM.

If the remote call fails (the remote task fails, is rejected or canceled, or the
network call errors or times out), `A2ARemoteAgentNode` doesn't stop the graph and
doesn't add anything to the conversation. Instead it:
- sets the `a2a_error` state key to the reason, so your graph decides what to do and
  what, if anything, to tell the user (e.g. a conditional edge to your own step);
- logs a warning for the developer. Python prints it by default; silence it with
  `logging.getLogger('a2a_langchain').setLevel(logging.ERROR)`.

[`samples/remote_failure_demo.py`](samples/remote_failure_demo.py) shows both: a
LangGraph app calls a plain a2a-sdk server that fails every task, and replies to the
user in its own words.

`A2ATool` always reports a failed call to the LLM: an agent gets an error tool result
(`ToolMessage(status='error')`) with the reason, and the LLM decides what to tell the
user. The same warning is logged. [`samples/tool_failure_demo.py`](samples/tool_failure_demo.py)
shows an LLM agent whose tool calls a server that fails every task.

If your graph run is cancelled while `A2ARemoteAgentNode` or `A2ATool` is waiting for
the remote agent, the remote task is cancelled too (`CancelTask`, best effort with a
5-second timeout; failures are only logged). This includes `A2ATool` waiting for its
`input_handler`. Two limits: a remote task waiting on a question while your graph is
paused, or after its question went to the LLM, is not cancelled; and the task id is
only known early if the remote agent streams.

### Streaming

While the remote agent works, both APIs pass its stream on to your graph's stream, so
your app can show it to the user:

| Remote agent sends (A2A) | Your app receives (`graph.astream`) | `A2ARemoteAgentNode` | `A2ATool` |
|---|---|---|---|
| WORKING status update with text (progress) | `"custom"` event `{"progress": <text>, "agent": <name>}` | yes | yes |
| response artifact chunks with `append` (tokens) | `"messages"` `AIMessageChunk`s, from a chat-model run named after the agent | yes | no: the tool result goes to the LLM, not the user |
| COMPLETED | the stream ends; the reply is in state as one `AIMessage` (same id as its tokens) | yes | the tool result |

```python
async for mode, data in graph.astream(inputs, config, stream_mode=['custom', 'messages']):
    if mode == 'custom':
        show_status(data['progress'])          # "Searching flights..."
    else:
        chunk, metadata = data
        show_token(chunk.content)              # "Booked", " your", " flight", ...
```

No `subgraphs=True` is needed, even though `A2ARemoteAgentNode` runs a small graph
inside. The remote agent must stream (`capabilities.streaming`); tokens arrive only if it
streams them (with `to_a2a`: `A2AServerConfig(stream_tokens=True)`). Outside a graph run,
nothing is forwarded. [`samples/streaming_demo.py`](samples/streaming_demo.py) prints
both ends side by side.

Card URLs must be https (loopback hosts excepted). A card whose RPC URLs point to
another origin is rejected.

## Samples

No API key needed.

**Client and server in separate processes** (how it runs in practice):
```bash
cd integrations/langchain-prototype-2 && uv sync
uv run python samples/travel_agent_server.py   # terminal 1: A2A server (to_a2a)
uv run python samples/concierge_client.py      # terminal 2: chat with the A2A client
```
```
You: Lisbon
Concierge: Which dates do you want to visit Lisbon?
You: June 3-7
Concierge: All set! Booked a trip to Lisbon for June 3-7. Ref TRV-42.
```
The concierge is a LangGraph agent that's only an A2A client. Its `A2ARemoteAgentNode`
node calls the travel agent over HTTP, and the travel agent's `interrupt()` question
reaches you as a LangGraph interrupt. Use `--travel-url` to point at an agent running
elsewhere.

**Everything in one process:** [`samples/travel_concierge.py`](samples/travel_concierge.py)
serves both agents. A plain A2A client calls the concierge, which is then both a server
and a client, and the sample also shows `A2ATool`.

**Streaming:** [`samples/streaming_demo.py`](samples/streaming_demo.py) prints what a
plain A2A client receives from a streaming agent (status and artifact updates), and what
your app receives from `graph.astream()` when that agent is an `A2ARemoteAgentNode`
(`"custom"` progress and `"messages"` tokens).

**Serving an LCEL chain:** [`samples/serve_chain.py`](samples/serve_chain.py) serves
`prompt | model` with `to_a2a`. The model asks for the city, and the follow-up message in
the same context is answered with the first one in view.

```bash
uv run python samples/travel_concierge.py
uv run python samples/streaming_demo.py
uv run python samples/serve_chain.py
uv run pytest
```

## Known gaps (prototype)

- `A2ATool` passes on the remote agent's progress but not its tokens.
- The concurrency guard and active-run registry are per process. Several replicas would
  need a shared lock.
- Cancel keeps the checkpoints written before it (LangGraph's default); there is no
  rollback option.
- Only an `interrupt()` pause becomes `INPUT_REQUIRED`. There is no hook yet for agents
  that ask questions through structured LLM output.
- No release-please or publish wiring.
- Plain Runnables:
  - LLM tokens stream only from LangChain chat models inside the chain. Any other
    step sends its result when it finishes.
  - A chain's own `configurable` fields are set through
    `A2AServerConfig(graph_config={'configurable': {...}})`.
  - Mappers run in a thread pool when they're plain functions. Keep them free of
    blocking I/O.
