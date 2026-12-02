# Design: A2A integration for LangChain and LangGraph (`a2a-sdk-langchain`)

| | |
|---|---|
| Status | Draft |
| Bug | b/584212539 (parent b/584213440) |
| Upstream | langchain-ai/langchain#41763 |
| Prototype | `a2a-python/integrations/langchain` |
| Last updated | 2026-11-23 |

## 1. Summary

We will publish `a2a-sdk-langchain`, a Python package in a2a-python, with three APIs:

- `to_a2a(graph)`: serves a LangGraph agent as an A2A server.
- `A2ARemoteGraph`: a graph node that calls a remote A2A agent.
- `A2ATool`: a LangChain tool that lets an LLM call a remote A2A agent.

Once the package is released, we will request a listing in LangChain's integrations catalog.

## 2. Background

### 2.1 Problem

- **Inbound** (other agents call a LangGraph agent): only LangGraph Server (`langgraph-api`, Elastic-2.0) supports this, at `/a2a/{assistant_id}`. Per the bug, production use needs a paid license. Its docs ([server-a2a](https://docs.langchain.com/langsmith/server-a2a)) list these gaps: v0.3 wire format, JSON-RPC only, no `SubscribeToTask`, no push notifications.
- **Outbound** (a LangGraph agent calls other agents): no support. LangChain's own docs example uses hand-written JSON-RPC.
- Today, serving a LangGraph agent over A2A means writing an `AgentExecutor` by hand (e.g. [a2a-samples `langgraph/app/agent_executor.py`](https://github.com/a2aproject/a2a-samples/blob/main/samples/python/agents/langgraph/app/agent_executor.py)).

LangChain's policy ([publish guide](https://docs.langchain.com/oss/python/contributing/publish-langchain)) is that integrations ship as standalone packages from the integrator's org and are then listed in their catalog. We expect #41763 to be rejected for that reason.

### 2.2 Terms

- **Client and server are roles in a single call.** The agent that sends `SendMessage` is the client, and the agent that answers is the server. One agent can be a server to its caller and a client to the agents it calls.
- The A2A spec defines both roles. **A2A Client**: "An application or agent that initiates requests to an A2A Server on behalf of a user or another system." **A2A Server (Remote Agent)**: "An agent or agentic system that exposes an A2A-compliant endpoint, processing tasks and providing responses." This doc uses the same terms.
- **Inbound** means our package acts as the server. **Outbound** means it acts as the client.
- **LangGraph agent:** any compiled LangGraph graph, including agents built with LangChain's `create_agent()`. `langchain` depends on `langgraph`, so every LangChain agent is a LangGraph agent. This doc says "LangGraph agent" for both.

## 3. Goals and non-goals

**Goals (v0.1)**
- Python only. All three APIs ship together.
- `to_a2a`: A2A v1.0 over JSON-RPC and HTTP+JSON. Supports multi-turn conversations, streaming, cancel, and `interrupt()` → `INPUT_REQUIRED` → resume.
- The interrupt artifact and the resume format match LangGraph Server, so its clients work unchanged.
- `A2ARemoteGraph` and `A2ATool`, both built from an agent card URL.
- An end-to-end test with both roles in one process.
- A README, a runnable sample, and a filed catalog listing issue. Whether LangChain merges the listing is tracked but not required.

**Non-goals**
- JS/TS (planned later).
- Hosting or deployment.
- Parity with LangGraph Server extras (A2UI, `historyScope`).
- Loop prevention between peer agents.

## 4. Overview

| API | Role | Who decides to call the remote agent | Depends on |
|---|---|---|---|
| `to_a2a(graph, url=...)` | server | n/a | `langgraph`, `a2a-sdk[http-server]` |
| `A2ARemoteGraph(card_url)` | client | the graph's edges | `langgraph` |
| `A2ATool.from_card_url(card_url)` | client | the LLM | `langchain-core` |

The other side of each call can be any A2A agent (ADK, CrewAI, LangGraph, …). The client APIs hold only the remote agent's URL, its agent card and the conversation ids. The remote agent runs on its own server and can't tell which API called it.

## 5. Detailed design

### 5.1 `to_a2a`: serve a LangGraph agent

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400, "subGraphTitleMargin": {"top": 0, "bottom": 20}}}}%%
flowchart LR
  client["A2A client<br/>(any app or agent)"]
  subgraph server["A2A server"]
    direction LR
    wrapper["to_a2a"] --> agent["LangGraph agent"]
  end
  client <-->|A2A| wrapper
```

```python
app = to_a2a(graph, url='https://agent.example.com')   # Starlette app
uvicorn.run(app, port=8000)
```

- Serves JSON-RPC at `/a2a/jsonrpc`, HTTP+JSON at `/a2a/rest`, and the agent card at `/.well-known/agent-card.json`.
- The card is generated from the graph's name, unless an `agent_card` is passed.
- If the graph has no checkpointer, an `InMemorySaver` is attached.
- The work is done by `LangGraphAgentExecutor`, an a2a-sdk `AgentExecutor`.
- Hooks (`A2AServerConfig`): `thread_id_builder`, part converters, `stream_tokens`, `token_nodes`, `graph_config` (e.g. `recursion_limit`).

**Mapping**

| A2A | LangGraph |
|---|---|
| `contextId` + authenticated caller | `thread_id = f"{principal}:{contextId}"` |
| New message | `{"messages": [HumanMessage]}` |
| Message on an `INPUT_REQUIRED` task | `Command(resume=value)`. The value comes from a DataPart `{"resume": v}` or the text |
| `get_stream_writer()` event | `WORKING` status message |
| LLM tokens (opt-in) | artifact chunks |
| Pending `interrupt()` | `INPUT_REQUIRED` + an `Interrupt` artifact `{id, value, response_schema?}` |
| Exception | `FAILED`. The client gets only an error id |
| `CancelTask` | the run is cancelled → `CANCELED` |
| Request while the thread is running | `REJECTED` |

**Rules**

| Rule | Reason (Appendix A) |
|---|---|
| Decide answer vs new turn from the task state (`INPUT_REQUIRED`), never from the text | LangGraph decides by input type. A plain message on a paused thread drops the question and restarts (E2) |
| Detect "waiting for input" with `state.interrupts`, not `state.next` | A cancelled run also leaves `next` non-empty (E4, E5) |
| Reject a second run on a busy thread | LangGraph has no guard. The later run overwrote the earlier reply (E5) |
| Scope `thread_id` to the caller | LangGraph does no access checks (E1) |
| Stream with `astream(version="v2")` | v3 `stream_events` is experimental and dropped events (E3) |
| Token streaming off by default | Tokens from every LLM call are streamed, including internal calls (E3) |
| Cancel keeps checkpoints written before the cancel | LangGraph's and Agent Server's default (E4) |

### 5.2 `A2ARemoteGraph`: a remote agent as a graph node

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400, "subGraphTitleMargin": {"top": 0, "bottom": 10}}}}%%
flowchart LR
  subgraph client["LangGraph&nbsp;agent&nbsp;(A2A&nbsp;client)"]
    direction LR
    a["node"] --> remote["A2ARemoteGraph"]
  end
  server["Remote agent (A2A server)<br/>any framework"]
  remote <-->|A2A| server
```

```python
remote = A2ARemoteGraph('https://agent.example.com').compile()
graph = StateGraph(MyState).add_node('remote', remote)   # MyState extends RemoteAgentState
```

- The graph's edges decide when the call happens. No LLM is involved.
- Sends the latest user message and appends the reply as an `AIMessage`.
- Remote ids (`a2a_context_id`, `a2a_task_id`) are stored in graph state, so the checkpointer persists them per thread.
- A remote `INPUT_REQUIRED` becomes a local `interrupt()`. The question goes up to whoever called this graph. On resume, only the answer is sent, to the stored remote task.
- Internally it has two nodes, `send` and `ask`, because LangGraph re-runs an interrupted node from its first line (E2). With a single node, every resume would resend the original message.

### 5.3 `A2ATool`: a remote agent as an LLM tool

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400, "subGraphTitleMargin": {"top": 0, "bottom": 10}}}}%%
flowchart LR
  subgraph client["LangGraph&nbsp;agent&nbsp;(A2A&nbsp;client)"]
    direction LR
    llm["LLM"] -->|tool call| t["A2ATool"]
  end
  server["Remote agent (A2A server)<br/>any framework"]
  t <-->|A2A| server
```

```python
tool = await A2ATool.from_card_url('https://agent.example.com')
agent = create_agent(model, tools=[tool])
```

- The LLM decides when to call the tool.
- The tool name and description come from the agent card. The name is sanitized (`Travel Agent` → `travel_agent`), and the description is capped at 1024 characters.
- Input is a single field, `message: str`. The remote conversation continues per LangGraph `thread_id`.
- A remote `INPUT_REQUIRED` is returned to the LLM as text, and the LLM's next call answers it.
- Remote errors are returned as the tool result, so the LLM can react.

### 5.4 Shared client

`A2ARemoteGraph` and `A2ATool` share `A2AClientSession`, which handles card fetching (cached), sending, folding stream events into one result, and tracking remote ids. Config (`A2AClientConfig`): `timeout` (600 s, ADK's default), `httpx_client`, `allow_insecure_card_url`.

## 6. Security

- `thread_id` is scoped to the authenticated caller. Unauthenticated callers are isolated only by the `contextId` being unguessable.
- Exception details are logged but never sent to the client.
- Card checks (from ADK): the card URL must be https unless it's a loopback host, every RPC URL in the card must be on the card's origin, and the card description is capped and quoted before it reaches a prompt.

## 7. Packaging and release

- A standalone uv project in `integrations/langchain/` with its own lock file (see §9.1).
- CI: a separate job, triggered by changes under `integrations/langchain/**` or `src/**`.
- Release: release-please in multi-package mode with component tags (`a2a-sdk-langchain-v0.1.0`), and one publish job per package. Confirm that existing `a2a-sdk` tags keep their format.
- PyPI: reserve `a2a-sdk-langchain`, `langchain-a2a` and `a2a-langchain`, and set up trusted publishing.
- PRs:
  1. Release plumbing and an empty package.
  2. `to_a2a`.
  3. `A2ARemoteGraph` and `A2ATool`.
  4. README and sample.
  5. Catalog listing issue.

## 8. Testing

- In-process tests through the real a2a-sdk client and server (`httpx.ASGITransport`), with no mocks. The prototype has 20.
- A sample with two agents over real HTTP (`samples/travel_concierge.py`). It needs no API key.
- To add: the A2A TCK against `to_a2a`, and install-smoke.

## 9. Alternatives considered

### 9.1 Where the package lives

| Option | Example | Pros | Cons |
|---|---|---|---|
| In LangChain's repo | — | Official placement | Against LangChain's policy. #41763 is likely to be rejected |
| Extra on the SDK (`a2a-sdk[langchain]`) | `google-adk[a2a]` | One install | Puts framework dependencies and release coupling into the SDK |
| Separate repo (`a2a-python-integrations`) | OpenTelemetry contrib | Isolated CI, dependencies and releases | SDK changes aren't tested against integrations in the same PR. One more repo to maintain |
| **Separate package in a2a-python** | — | Tested against the SDK in the same PR. Reuses CI and release tooling | Shared CI. Multi-package release setup |

**Decision:** a separate package in a2a-python, as a standalone uv project with its own lock file. LangChain's dependencies are never resolved together with the SDK's, so the five planned sibling packages can't block each other. If the shared CI gets noisy, move the packages to a separate integrations repo. That's easy because each package is self-contained.

### 9.2 Package name

| Option | Pros | Cons |
|---|---|---|
| **`a2a-sdk-langchain`** | Consistent with the sibling packages (`a2a-sdk-<framework>`). Shows who publishes it | Less common in LangChain's catalog |
| `langchain-a2a` | Most common pattern in LangChain's catalog (see below) | Inconsistent with the siblings |
| `a2a-langchain` | Shorter. Groups with other A2A packages | Looks like the third-party packages already on PyPI (`a2a-langchain-adapters`, `a2a-langgraph`, `a2a-openai-agents`), so it's unclear who publishes it. Doesn't match the SDK's distribution name `a2a-sdk` |

LangChain's list of external integrations ([`integration_external_docs.yaml`](https://github.com/langchain-ai/docs/blob/main/scripts/data/integration_external_docs.yaml), 2026-11-23) has 843 Python listings for 668 unique packages (a package is listed once per category): 520 (78%) are named `langchain-*` and 24 `*-langchain`, so other patterns are accepted. The file covers only external listings (under 50k monthly downloads), not hosted integrations. We use "langchain" rather than "langgraph" because `langchain` depends on `langgraph` and users search for LangChain. `langgraph-a2a` is already taken on PyPI.

**Decision:** `a2a-sdk-langchain`. Reserve `langchain-a2a` and `a2a-langchain` too, so nobody else publishes under a confusing name.

### 9.3 Name of `A2ARemoteGraph`

What the current name means:
- **"Graph":** it's a compiled LangGraph graph used as a node (a subgraph). The name comes from the bug and mirrors LangGraph's `RemoteGraph`.
- **"Remote":** it names what the object stands for, an agent running elsewhere. The object itself runs locally. `RemoteGraph` and ADK's `RemoteA2aAgent` follow the same convention.

Problems:
- The remote side can be any A2A agent, not only a graph.
- Unlike `RemoteGraph`, it needs `.compile()` before use.
- "Remote" can be read as "this object is remote".

| Option | Pros | Cons |
|---|---|---|
| `A2ARemoteGraph` | Matches the bug and `RemoteGraph` | Suggests the remote is a graph |
| `A2ARemoteAgent` | Correct about the remote. Matches ADK's `RemoteA2aAgent` | Loses the link to `RemoteGraph` |
| `A2AAgentNode` | Says how it's used | Not a LangGraph naming convention |

**Recommendation:** `A2ARemoteAgent`, with `compile()` called inside so it can be added as a node directly. To be decided in review.

## 10. Open questions

1. A message without a `taskId` arrives while a thread is paused: reject it, or treat it as a new turn and cancel the old task? The prototype treats it as a new turn. Recommendation: reject.
2. Should `to_a2a` have a hook for agents that signal input-required through structured LLM output (the a2a-samples pattern)? Without one, those agents report `COMPLETED`.
3. LangGraph Server's behavior hasn't been verified with `langgraph dev`: how several pending interrupts are resumed, and what a `contextId`-only message on a paused task does.
4. Concurrent-run reply loss was seen only with `InMemorySaver`.
5. Multi-replica deployments need a shared per-thread lock.
6. `A2ARemoteGraph` doesn't relay the remote agent's progress messages.
7. How will LangChain react to `to_a2a` overlapping with Agent Server?

## Appendix A. Evidence

Experiments run on langgraph 1.2.20 with `InMemorySaver`.

| | Experiment | Finding |
|---|---|---|
| E1 | Checkpointer and `thread_id` | Same `thread_id` → memory. An unknown id reads as empty state. No access checks |
| E2 | `interrupt()` / `Command(resume)` | The node re-runs from its first line on resume. A plain message on a paused thread starts a new turn, and the question is dropped. Parallel interrupts need `{id: value}` |
| E3 | v2 vs v3 streaming | v2 delivered progress, tokens and interrupts. v3 is marked experimental, dropped progress events, and emitted no lifecycle events |
| E4 | Cancel mid-run | Finished steps are kept. `next` still points at the cancelled node. The next turn sees the partial output |
| E5 | Two runs on one thread | Both succeed, but the later save overwrites the earlier reply. `interrupts` tells a paused thread from a cancelled one |

## Appendix B. References

- LangGraph Server A2A: https://docs.langchain.com/langsmith/server-a2a
- LangChain publishing policy: https://docs.langchain.com/oss/python/contributing/publish-langchain
- ADK A2A: https://adk.dev/a2a/quickstart-exposing/, https://adk.dev/a2a/quickstart-consuming/
- a2a-samples LangGraph agent: https://github.com/a2aproject/a2a-samples/tree/main/samples/python/agents/langgraph
