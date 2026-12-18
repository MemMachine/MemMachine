import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

pytest.importorskip("cohere", reason="needs the cohere extra")

import cohere

from memmachine_server.common.data_types import ExternalServiceAPIError
from memmachine_server.common.reranker.cohere_reranker import (
    CohereReranker,
    CohereRerankerParams,
)


def stub_client(relevance_scores: list[float] | None = None) -> AsyncMock:
    """Stub of cohere.AsyncClientV2 whose rerank returns canned results."""
    client = AsyncMock(spec=cohere.AsyncClientV2)

    async def rerank(*, model, query, documents, request_options=None):
        scores = relevance_scores or [
            1.0 / (index + 1) for index in range(len(documents))
        ]

        # Return results in descending relevance order like the real API.
        results = sorted(
            (
                SimpleNamespace(index=index, relevance_score=score)
                for index, score in enumerate(scores)
            ),
            key=lambda result: result.relevance_score,
            reverse=True,
        )
        return SimpleNamespace(results=results)

    client.rerank.side_effect = rerank
    return client


@pytest.fixture
def client():
    return stub_client()


@pytest.fixture
def reranker(client):
    return CohereReranker(CohereRerankerParams(client=client, model="rerank-v3.5"))


@pytest.mark.asyncio
async def test_scores_map_back_to_original_positions():
    reranker = CohereReranker(
        CohereRerankerParams(
            client=stub_client(relevance_scores=[0.2, 0.9, 0.5]),
            model="rerank-v3.5",
        )
    )

    scores = await reranker.score("query", ["a", "b", "c"])

    assert scores == [0.2, 0.9, 0.5]


@pytest.mark.asyncio
async def test_empty_candidates_do_not_call_api(reranker, client):
    assert await reranker.score("query", []) == []
    client.rerank.assert_not_awaited()


@pytest.mark.asyncio
async def test_blank_candidates_do_not_call_api(reranker, client):
    assert await reranker.score("query", ["", "  "]) == [0.0, 0.0]
    client.rerank.assert_not_awaited()


@pytest.mark.asyncio
async def test_blank_query_is_replaced(reranker, client):
    await reranker.score("  ", ["a"])

    client.rerank.assert_awaited_once_with(
        model="rerank-v3.5", query=".", documents=["a"], request_options=None
    )


@pytest.mark.asyncio
async def test_request_parameters_passed_through(reranker, client):
    await reranker.score("query", ["a", "b"])

    client.rerank.assert_awaited_once_with(
        model="rerank-v3.5",
        query="query",
        documents=["a", "b"],
        request_options=None,
    )


@pytest.mark.asyncio
async def test_client_error_wrapped(reranker, client):
    client.rerank.side_effect = RuntimeError("boom")

    with pytest.raises(ExternalServiceAPIError):
        await reranker.score("query", ["a"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        # The API reset the connection. httpx gives this error no message.
        httpx.ReadError(""),
        # The API closed the connection.
        httpx.RemoteProtocolError("Server disconnected without sending a response."),
    ],
    ids=lambda error: type(error).__name__,
)
async def test_request_is_sent_once_more_when_the_connection_drops(error, caplog):
    client = stub_client(relevance_scores=[0.2, 0.9])
    answer = client.rerank.side_effect
    calls = 0

    async def drop_the_first_request(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise error
        return await answer(**kwargs)

    client.rerank.side_effect = drop_the_first_request
    additional_body_parameters = {"instruction": "Find memories."}
    reranker = CohereReranker(
        CohereRerankerParams(
            client=client,
            model="rerank-v3.5",
            additional_body_parameters=additional_body_parameters,
            query_template="Question: {query}",
            document_template="Memory: {document}",
        )
    )

    with caplog.at_level(logging.INFO, logger=CohereReranker.__module__):
        scores = await reranker.score("query", ["a", "b"])

    assert scores == [0.2, 0.9]
    # The second request is the first one again, prompt included.
    first_request, second_request = client.rerank.await_args_list
    assert first_request.kwargs == {
        "model": "rerank-v3.5",
        "query": "Question: query",
        "documents": ["Memory: a", "Memory: b"],
        "request_options": {"additional_body_parameters": additional_body_parameters},
    }
    assert second_request == first_request
    assert [
        (record.levelname, record.getMessage())
        for record in caplog.records
        if record.name == CohereReranker.__module__
    ] == [
        (
            "INFO",
            (
                "Retrying rerank with Cohere model rerank-v3.5 once after "
                f"{type(error).__name__}"
            ),
        )
    ]


@pytest.mark.asyncio
async def test_gives_up_when_the_connection_drops_again(reranker, client):
    client.rerank.side_effect = [
        httpx.ReadError("first drop"),
        httpx.RemoteProtocolError("second drop"),
    ]

    with pytest.raises(
        ExternalServiceAPIError, match="due to RemoteProtocolError: second drop"
    ) as exc_info:
        await reranker.score("query", ["a"])

    assert client.rerank.await_count == 2
    assert isinstance(exc_info.value.__cause__, httpx.RemoteProtocolError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        # Not a dropped connection: the request was never sent.
        httpx.ConnectError("Connection refused"),
        # A slow API would hold the search twice as long.
        httpx.ReadTimeout("timed out"),
        cohere.ServiceUnavailableError(body="unavailable"),
        RuntimeError("boom"),
    ],
    ids=lambda error: type(error).__name__,
)
async def test_other_errors_are_not_sent_again(reranker, client, error):
    client.rerank.side_effect = error

    with pytest.raises(ExternalServiceAPIError):
        await reranker.score("query", ["a"])

    client.rerank.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancellation_is_not_sent_again_or_wrapped(reranker, client):
    client.rerank.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await reranker.score("query", ["a"])

    client.rerank.assert_awaited_once()


@pytest.mark.asyncio
async def test_concurrent_scores_are_in_flight_simultaneously(reranker, client):
    num_calls = 64
    in_flight = 0
    all_in_flight = asyncio.Event()

    async def rerank(*, model, query, documents, request_options=None):
        nonlocal in_flight
        in_flight += 1
        if in_flight == num_calls:
            all_in_flight.set()
        # Deadlocks (and times out) if calls are serialized by a
        # bounded worker pool instead of running concurrently.
        await all_in_flight.wait()
        return SimpleNamespace(results=[SimpleNamespace(index=0, relevance_score=1.0)])

    client.rerank.side_effect = rerank

    await asyncio.wait_for(
        asyncio.gather(*(reranker.score("query", ["a"]) for _ in range(num_calls))),
        timeout=5,
    )


@pytest.mark.asyncio
async def test_additional_body_parameters_sent_as_request_options(client):
    additional_body_parameters = {
        "instruction": "Find memories that answer the question.",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    reranker = CohereReranker(
        CohereRerankerParams(
            client=client,
            model="rerank-v3.5",
            additional_body_parameters=additional_body_parameters,
        )
    )

    await reranker.score("query", ["a"])

    client.rerank.assert_awaited_once_with(
        model="rerank-v3.5",
        query="query",
        documents=["a"],
        request_options={"additional_body_parameters": additional_body_parameters},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected_query"),
    [
        (
            "Where does Alice live?",
            "Instruct: memory search\nQuery: Where does Alice live?",
        ),
        # The template applies to the "." that replaces a blank query.
        ("  ", "Instruct: memory search\nQuery: ."),
        # Fields and braces in the query are inserted as they are.
        ("{query} {} {0}", "Instruct: memory search\nQuery: {query} {} {0}"),
    ],
)
async def test_query_template_renders_query(client, query, expected_query):
    reranker = CohereReranker(
        CohereRerankerParams(
            client=client,
            model="rerank-v3.5",
            query_template="Instruct: memory search\nQuery: {query}",
        )
    )

    await reranker.score(query, ["a"])

    client.rerank.assert_awaited_once_with(
        model="rerank-v3.5", query=expected_query, documents=["a"], request_options=None
    )


@pytest.mark.asyncio
async def test_query_template_fills_every_placeholder_and_unescapes_braces(
    client,
):
    reranker = CohereReranker(
        CohereRerankerParams(
            client=client,
            model="rerank-v3.5",
            query_template='{{"task": "memory search"}} {query} / {query}',
        )
    )

    await reranker.score("query", ["a"])

    assert (
        client.rerank.await_args.kwargs["query"]
        == '{"task": "memory search"} query / query'
    )


@pytest.mark.asyncio
async def test_document_template_renders_each_document():
    client = stub_client(relevance_scores=[0.2, 0.9, 0.5])
    reranker = CohereReranker(
        CohereRerankerParams(
            client=client,
            model="rerank-v3.5",
            document_template='{{"source": "memory"}} {document} / {document}',
        )
    )

    scores = await reranker.score("query", ["a", "{document} {}", ""])

    # Scores map back to the original candidates, and every candidate,
    # blank or holding fields and braces, is rendered the same way.
    assert scores == [0.2, 0.9, 0.5]
    client.rerank.assert_awaited_once_with(
        model="rerank-v3.5",
        query="query",
        documents=[
            '{"source": "memory"} a / a',
            '{"source": "memory"} {document} {} / {document} {}',
            '{"source": "memory"}  / ',
        ],
        request_options=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query_template", "document_template", "query_first", "expected_text"),
    [
        (
            "<part1>{query}<part2>",
            "{document}<part3>",
            True,
            "<part1>query<part2>document<part3>",
        ),
        (
            "{query}<part3>",
            "<part1>{document}<part2>",
            False,
            "<part1>document<part2>query<part3>",
        ),
        (
            "Question: {query}\nMemory: ",
            "{document}\nAnswer:",
            True,
            "Question: query\nMemory: document\nAnswer:",
        ),
    ],
)
async def test_query_and_document_templates_fill_a_template_that_joins_them(
    client, query_template, document_template, query_first, expected_text
):
    reranker = CohereReranker(
        CohereRerankerParams(
            client=client,
            model="rerank-v3.5",
            query_template=query_template,
            document_template=document_template,
        )
    )

    await reranker.score("query", ["document"])

    kwargs = client.rerank.await_args.kwargs
    (document,) = kwargs["documents"]
    joined = kwargs["query"] + document if query_first else document + kwargs["query"]
    assert joined == expected_text


@pytest.mark.asyncio
async def test_blank_candidates_do_not_call_api_with_prompt(client):
    reranker = CohereReranker(
        CohereRerankerParams(
            client=client,
            model="rerank-v3.5",
            additional_body_parameters={"instruction": "Find memories."},
            query_template="Question: {query}",
            document_template="Memory: {document}",
        )
    )

    assert await reranker.score("query", ["", "  "]) == [0.0, 0.0]
    client.rerank.assert_not_awaited()


def fake_rerank_api(
    requests: list[httpx.Request],
    dropped_requests: int = 0,
    dropped_with: type[httpx.TransportError] = httpx.ReadError,
) -> httpx.MockTransport:
    """Transport that records each request and answers like the rerank API.

    The first dropped_requests requests fail with dropped_with: ReadError
    as on a connection that the API has reset, RemoteProtocolError as on one
    that it has closed.
    """

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) <= dropped_requests:
            raise dropped_with("connection dropped", request=request)
        documents = json.loads(request.content)["documents"]
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": index, "relevance_score": 1.0 / (index + 1)}
                    for index in range(len(documents))
                ]
            },
        )

    return httpx.MockTransport(handle)


@pytest.mark.asyncio
async def test_sdk_request_body_without_prompt():
    requests: list[httpx.Request] = []
    async with httpx.AsyncClient(transport=fake_rerank_api(requests)) as http_client:
        reranker = CohereReranker(
            CohereRerankerParams(
                client=cohere.AsyncClientV2(
                    api_key="test-key",
                    base_url="http://reranker.test",
                    httpx_client=http_client,
                ),
                model="Qwen/Qwen3-Reranker-8B",
            )
        )

        scores = await reranker.score("query", ["a", "b"])

    assert scores == [1.0, 0.5]
    (request,) = requests
    assert request.url.path == "/v2/rerank"
    assert json.loads(request.content) == {
        "model": "Qwen/Qwen3-Reranker-8B",
        "query": "query",
        "documents": ["a", "b"],
    }


@pytest.mark.asyncio
async def test_sdk_request_body_carries_prompt():
    requests: list[httpx.Request] = []
    async with httpx.AsyncClient(transport=fake_rerank_api(requests)) as http_client:
        reranker = CohereReranker(
            CohereRerankerParams(
                client=cohere.AsyncClientV2(
                    api_key="test-key",
                    base_url="http://reranker.test",
                    httpx_client=http_client,
                ),
                model="Qwen/Qwen3-Reranker-8B",
                additional_body_parameters={
                    "instruction": "Find memories that answer the question.",
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                query_template="Question: {query}",
                document_template="Memory: {document}",
            )
        )

        scores = await reranker.score("Where does Alice live?", ["a", "b"])

    assert scores == [1.0, 0.5]
    (request,) = requests
    assert request.url.path == "/v2/rerank"
    assert json.loads(request.content) == {
        "model": "Qwen/Qwen3-Reranker-8B",
        "query": "Question: Where does Alice live?",
        "documents": ["Memory: a", "Memory: b"],
        "instruction": "Find memories that answer the question.",
        "chat_template_kwargs": {"enable_thinking": False},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped_with", [httpx.ReadError, httpx.RemoteProtocolError])
async def test_sdk_request_is_sent_once_more_when_the_connection_drops(dropped_with):
    requests: list[httpx.Request] = []
    async with httpx.AsyncClient(
        transport=fake_rerank_api(
            requests, dropped_requests=1, dropped_with=dropped_with
        )
    ) as http_client:
        reranker = CohereReranker(
            CohereRerankerParams(
                client=cohere.AsyncClientV2(
                    api_key="test-key",
                    base_url="http://reranker.test",
                    httpx_client=http_client,
                ),
                model="Qwen/Qwen3-Reranker-8B",
                additional_body_parameters={"instruction": "Find memories."},
            )
        )

        scores = await reranker.score("query", ["a", "b"])

    assert scores == [1.0, 0.5]
    first_request, second_request = requests
    assert second_request.url == first_request.url
    assert json.loads(second_request.content) == json.loads(first_request.content)


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped_with", [httpx.ReadError, httpx.RemoteProtocolError])
async def test_sdk_request_is_sent_at_most_twice_when_the_connection_keeps_dropping(
    dropped_with,
):
    requests: list[httpx.Request] = []
    async with httpx.AsyncClient(
        transport=fake_rerank_api(
            requests, dropped_requests=10, dropped_with=dropped_with
        )
    ) as http_client:
        reranker = CohereReranker(
            CohereRerankerParams(
                client=cohere.AsyncClientV2(
                    api_key="test-key",
                    base_url="http://reranker.test",
                    httpx_client=http_client,
                ),
                model="Qwen/Qwen3-Reranker-8B",
            )
        )

        with pytest.raises(
            ExternalServiceAPIError, match=f"due to {dropped_with.__name__}"
        ):
            await reranker.score("query", ["a", "b"])

    # Cohere's client retries neither error itself, so the two requests are
    # the reranker's.
    assert len(requests) == 2
