"""A2A protocol integration for LangChain and LangGraph.

Inbound:  `to_a2a(agent, url=...)` serves a LangGraph graph or any LangChain
          Runnable (e.g. an LCEL chain) as an A2A agent.
Outbound: `A2ARemoteAgentNode` (a graph node) and `A2ATool` (an LLM tool) call
          remote A2A agents.
"""

from a2a_langchain.client import (
    STRUCTURED_INPUT_EXTENSION,
    A2AClientConfig,
    A2AInputRequest,
    A2ARemoteAgentNode,
    A2ATool,
    InputHandler,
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
from a2a_langchain.runnable import (
    RunnableNotSupportedError,
    default_output,
    infer_input_mapper,
    last_text_input,
    messages_input,
    messages_list_input,
    runnable_as_graph,
    variable_input,
)
from a2a_langchain.server import build_agent_card, to_a2a


__all__ = [
    'RESPONSE_ARTIFACT_NAME',
    'STRUCTURED_INPUT_EXTENSION',
    'A2AClientConfig',
    'A2AInputRequest',
    'A2ARemoteAgentNode',
    'A2AServerConfig',
    'A2ATool',
    'InputHandler',
    'LangGraphAgentExecutor',
    'RemoteAgentError',
    'RemoteAgentState',
    'RemoteReply',
    'RunnableNotSupportedError',
    'build_agent_card',
    'default_output',
    'default_thread_id',
    'infer_input_mapper',
    'last_text_input',
    'messages_input',
    'messages_list_input',
    'runnable_as_graph',
    'to_a2a',
    'variable_input',
]
