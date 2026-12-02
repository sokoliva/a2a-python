"""Serve a plain LCEL chain over A2A, with conversation memory.

    A2A client ──A2A──► to_a2a(prompt | model | parser)

The chain is not a LangGraph graph and remembers nothing between calls.
to_a2a keeps the conversation per contextId, so the second message sees the
first. A plain chain cannot pause, so a question in its reply completes the
task and the answer arrives as a new message in the same context.

The "model" is a small function, so no API key is needed. Replace it with
any chat model, e.g. `prompt | ChatGoogleGenerativeAI(...) | StrOutputParser()`.

Run:  uv run python samples/serve_chain.py
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid

from typing import TYPE_CHECKING

import httpx
import uvicorn

from a2a_langchain import RESPONSE_ARTIFACT_NAME, to_a2a
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda

from a2a.client import ClientConfig, create_client
from a2a.helpers import get_artifact_text
from a2a.types import Message, Part, Role, SendMessageRequest, TaskState


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from langchain_core.prompt_values import ChatPromptValue
    from starlette.applications import Starlette


URL = 'http://127.0.0.1:8301'

prompt = ChatPromptTemplate.from_messages(
    [
        ('system', 'You book trips. Ask for the city if it is missing.'),
        MessagesPlaceholder('messages'),
    ]
)


def trip_model(prompt_value: ChatPromptValue) -> str:
    """Stands in for an LLM: asks for the city, then books what it was told.

    It only sees what the chain is given, so the second reply proves the
    server passed the first turn back in.
    """
    users = [m.text for m in prompt_value.to_messages() if m.type == 'human']
    if len(users) == 1:
        return 'Which city would you like to visit?'
    return f'Booked: {users[0]!r} to {users[-1]}.'


chain = prompt.pipe(RunnableLambda(trip_model)).with_config(
    run_name='Trip Booker'
)


@contextlib.asynccontextmanager
async def serve(app: Starlette, url: str) -> AsyncGenerator[None]:
    """Runs an ASGI app with uvicorn in the background."""
    port = int(url.rsplit(':', 1)[1])
    server = uvicorn.Server(
        uvicorn.Config(app, host='127.0.0.1', port=port, log_level='warning')
    )
    task = asyncio.create_task(server.serve())
    async with httpx.AsyncClient() as probe:
        for _ in range(100):
            with contextlib.suppress(httpx.TransportError):
                await probe.get(f'{url}/.well-known/agent-card.json')
                break
            await asyncio.sleep(0.05)
    try:
        yield
    finally:
        server.should_exit = True
        await task


async def ask(
    http: httpx.AsyncClient, text: str, context_id: str = ''
) -> tuple[str, str]:
    """Sends one message; returns the reply text and the contextId."""
    client = await create_client(
        URL, client_config=ClientConfig(httpx_client=http)
    )
    request = SendMessageRequest(
        message=Message(
            role=Role.ROLE_USER,
            message_id=str(uuid.uuid4()),
            parts=[Part(text=text)],
            context_id=context_id,
        )
    )
    reply, state = '', ''
    async for event in client.send_message(request):
        if event.HasField('task'):
            context_id = event.task.context_id
        if event.HasField('artifact_update'):
            artifact = event.artifact_update.artifact
            context_id = context_id or event.artifact_update.context_id
            if artifact.name == RESPONSE_ARTIFACT_NAME:
                reply = get_artifact_text(artifact)
        if event.HasField('status_update'):
            context_id = context_id or event.status_update.context_id
            state = TaskState.Name(event.status_update.status.state)
    print(f'  you   -> {text!r}\n  agent <- {reply!r}  [{state}]')
    return reply, context_id


async def main() -> None:
    """Two turns in one conversation with the chain."""
    async with (
        httpx.AsyncClient(timeout=30) as http,
        serve(
            to_a2a(
                chain, url=URL, description='Books trips; asks for the city.'
            ),
            URL,
        ),
    ):
        card = (await http.get(f'{URL}/.well-known/agent-card.json')).json()
        print(f'Serving chain as A2A agent {card["name"]!r}\n')
        _, context_id = await ask(http, 'Book me a trip')
        reply, _ = await ask(http, 'Lisbon', context_id)
    if "'Book me a trip' to Lisbon" not in reply:
        raise SystemExit('The second turn did not see the first one')
    print('\nOK: the chain kept the conversation across two A2A messages.')


if __name__ == '__main__':
    asyncio.run(main())
