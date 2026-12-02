"""A2A protocol integration for LangChain and LangGraph.

Inbound:  `to_a2a(graph, url=...)` serves a compiled graph as an A2A agent.
Outbound: `A2ARemoteGraph` (a graph node) and `A2ATool` (an LLM tool) call
          remote A2A agents.
"""

from a2a_langchain.client import (
    A2AClientConfig,
    A2AClientSession,
    A2ARemoteGraph,
    A2ATool,
    RemoteAgentError,
    RemoteAgentState,
    RemoteReply,
)
from a2a_langchain.executor import (
    RESPONSE_ARTIFACT_NAME,
    A2AServerConfig,
    LangGraphAgentExecutor,
    default_thread_id,
)
from a2a_langchain.server import build_agent_card, to_a2a


__all__ = [
    'RESPONSE_ARTIFACT_NAME',
    'A2AClientConfig',
    'A2AClientSession',
    'A2ARemoteGraph',
    'A2AServerConfig',
    'A2ATool',
    'LangGraphAgentExecutor',
    'RemoteAgentError',
    'RemoteAgentState',
    'RemoteReply',
    'build_agent_card',
    'default_thread_id',
    'to_a2a',
]
