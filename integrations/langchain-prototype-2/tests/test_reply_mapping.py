"""How a graph's or chain's answer reaches the A2A client.

One test per row of the mapping table:

| Answer                                   | A2A reply             |
|------------------------------------------|-----------------------|
| AI message with text                     | text part             |
| AI message with an image                 | file part             |
| graph state `{"answer", "sources"}`      | data part             |
| Pydantic model / `JsonOutputParser` dict | data part             |
| prompt with no model / None / Documents  | FAILED, with a hint   |
"""

from __future__ import annotations

import base64

from typing import Any

import pytest

from a2a_langchain import RESPONSE_ARTIFACT_NAME, RunnableNotSupportedError
from a2a_langchain.runnable import default_output
from google.protobuf import json_format
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from typing_extensions import TypedDict

from a2a.types import Part, Task, TaskState
from tests.test_server import send, text


class Booking(BaseModel):
    """Structured output, e.g. from `with_structured_output(Booking)`."""

    city: str
    nights: int


class RagState(TypedDict, total=False):
    """A graph whose answer is in custom keys, not in `messages`."""

    question: str
    answer: str
    sources: list[str]


def reply_parts(task: Task) -> list[Part]:
    return [
        part
        for artifact in task.artifacts
        if artifact.name == RESPONSE_ARTIFACT_NAME
        for part in artifact.parts
    ]


def data_of(part: Part) -> Any:
    return json_format.MessageToDict(part.data)


def rag_graph() -> Any:
    def answer(state: RagState) -> dict[str, Any]:
        return {'answer': 'Lisbon', 'sources': ['guide.pdf']}

    return (
        StateGraph(RagState, input_schema=RagState)
        .add_node('answer', answer)
        .add_edge(START, 'answer')
        .add_edge('answer', END)
        .compile(name='rag')
    )


# --- Row 1 and 2: an AI message (the existing path) ------------------------


async def test_ai_message_text_becomes_a_text_part(make_client: Any) -> None:
    http = make_client(RunnableLambda(lambda _: AIMessage('Hello')))

    task, _ = await send(http, text('hi'))

    (part,) = reply_parts(task)
    assert part.text == 'Hello'


async def test_ai_message_image_becomes_a_file_part(make_client: Any) -> None:
    png = base64.b64encode(b'\x89PNG').decode()
    image = {'type': 'image', 'base64': png, 'mime_type': 'image/png'}
    http = make_client(RunnableLambda(lambda _: AIMessage(content=[image])))

    task, _ = await send(http, text('hi'))

    (part,) = reply_parts(task)
    assert part.raw == b'\x89PNG'
    assert part.media_type == 'image/png'


# --- Row 3: a graph whose answer is in custom state keys -------------------


async def test_graph_state_answer_becomes_a_data_part(make_client: Any) -> None:
    http = make_client(rag_graph())

    task, _ = await send(http, [Part(text='Where to go?')])

    assert task.status.state == TaskState.TASK_STATE_COMPLETED
    (part,) = reply_parts(task)
    assert data_of(part) == {
        'question': 'Where to go?',
        'answer': 'Lisbon',
        'sources': ['guide.pdf'],
    }


async def test_graph_output_schema_limits_the_data_part(
    make_client: Any,
) -> None:
    class Out(TypedDict):
        answer: str
        sources: list[str]

    def answer(state: RagState) -> dict[str, Any]:
        return {'answer': 'Lisbon', 'sources': ['a.pdf']}

    graph = (
        StateGraph(RagState, output_schema=Out)
        .add_node('n', answer)
        .add_edge(START, 'n')
        .add_edge('n', END)
        .compile()
    )
    http = make_client(graph)

    task, _ = await send(http, [Part(text='q')])

    (part,) = reply_parts(task)
    assert data_of(part) == {'answer': 'Lisbon', 'sources': ['a.pdf']}


# --- Row 4: structured output from a chain ---------------------------------


async def test_pydantic_output_becomes_a_data_part(make_client: Any) -> None:
    http = make_client(
        RunnableLambda(lambda _: Booking(city='Lisbon', nights=3))
    )

    task, _ = await send(http, text('hi'))

    (part,) = reply_parts(task)
    assert data_of(part) == {'city': 'Lisbon', 'nights': 3}


async def test_dict_output_becomes_a_data_part(make_client: Any) -> None:
    http = make_client(
        RunnableLambda(lambda _: {'city': 'Lisbon', 'nights': 3})
    )

    task, _ = await send(http, text('hi'))

    (part,) = reply_parts(task)
    assert data_of(part) == {'city': 'Lisbon', 'nights': 3}


async def test_list_output_becomes_a_data_part(make_client: Any) -> None:
    http = make_client(RunnableLambda(lambda _: ['Lisbon', 'Porto']))

    task, _ = await send(http, text('hi'))

    (part,) = reply_parts(task)
    assert data_of(part) == ['Lisbon', 'Porto']


# --- Row 5: output that is not an answer -----------------------------------


@pytest.mark.parametrize(
    ('output', 'described'),
    [
        (None, 'None'),
        (ChatPromptTemplate.from_template('hi').invoke({}), 'ChatPromptValue'),
        ([Document(page_content='doc')], 'a list of Documents'),
    ],
)
def test_non_answers_are_rejected_with_a_hint(
    output: Any, described: str
) -> None:
    with pytest.raises(RunnableNotSupportedError, match='not an answer') as e:
        default_output(output)

    assert described in str(e.value)


async def test_prompt_without_a_model_fails_the_task(make_client: Any) -> None:
    http = make_client(ChatPromptTemplate.from_template('Summarize: {text}'))

    task, _ = await send(http, text('hi'))

    assert task.status.state == TaskState.TASK_STATE_FAILED


def test_output_that_is_not_json_is_rejected_with_a_hint() -> None:
    with pytest.raises(RunnableNotSupportedError, match='output_mapper'):
        default_output(object())
