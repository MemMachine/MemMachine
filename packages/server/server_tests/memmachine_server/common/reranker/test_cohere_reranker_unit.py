import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager
from email.utils import formatdate
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import SecretStr

from memmachine_server.common.data_types import ExternalServiceAPIError
from memmachine_server.common.reranker.cohere_reranker import (
    CohereReranker,
    CohereRerankerParams,
)

URL = "http://reranker.test/v2/rerank"
NOW = 1_800_000_000.0

# A step of a FakeRerankAPI script: "ok" for an answer that scores the
# document at index i 1 / (i + 1), a status code for an error answer, an
# httpx.Response to send as it is, or an httpx.TransportError subclass to
# raise.
Step = str | int | httpx.Response | type[httpx.TransportError]


class FakeRerankAPI:
    """Rerank API that answers each request with the next step of a script.

    The last step repeats.
    """

    def __init__(self, *steps: Step) -> None:
        self.steps = steps or ("ok",)
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        step = self.steps[min(len(self.requests), len(self.steps)) - 1]
        if isinstance(step, httpx.Response):
            return step
        if isinstance(step, int):
            # Fixed bytes: how httpx writes json= differs between versions.
            return httpx.Response(
                step, content=f'{{"message":"status {step}"}}'.encode()
            )
        if isinstance(step, type):
            raise step(f"{step.__name__} on request {len(self.requests)}")
        documents = json.loads(request.content)["documents"]
        return httpx.Response(
            200,
            json={
                "results": sorted(
                    (
                        {"index": index, "relevance_score": 1.0 / (index + 1)}
                        for index in range(len(documents))
                    ),
                    key=lambda result: result["relevance_score"],
                    reverse=True,
                )
            },
        )

    @property
    def bodies(self) -> list[dict]:
        return [json.loads(request.content) for request in self.requests]


@asynccontextmanager
async def reranker_for(
    handler: Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[None, None, httpx.Response]]
    | FakeRerankAPI,
    **params,
) -> AsyncIterator[CohereReranker]:
    """Yield a reranker whose requests go to the handler."""
    if isinstance(handler, FakeRerankAPI):
        handler = handler.handle
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        yield CohereReranker(
            CohereRerankerParams.model_validate(
                {
                    "client": client,
                    "url": URL,
                    "model": "rerank-v3.5",
                    "api_key": SecretStr("test-key"),
                    **params,
                }
            )
        )


def ok_response(results: list[dict], **extra_fields) -> httpx.Response:
    return httpx.Response(200, json={"results": results, **extra_fields})


@pytest.fixture
def sleep() -> Iterator[AsyncMock]:
    """Replace asyncio.sleep, so retry waits take no time and are recorded."""
    with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
        yield sleep


@pytest.fixture
def fixed_clock_and_jitter() -> Iterator[None]:
    """Fix the time, and make every jitter its largest."""
    with (
        patch("time.time", return_value=NOW),
        patch("random.uniform", side_effect=lambda low, high: high),
    ):
        yield


def waits(sleep: AsyncMock) -> list[float]:
    return [call.args[0] for call in sleep.await_args_list]


@pytest.mark.asyncio
async def test_scores_map_back_to_original_positions():
    api = FakeRerankAPI(
        ok_response(
            [
                {"index": 1, "relevance_score": 0.9},
                {"index": 2, "relevance_score": 0.5},
                {"index": 0, "relevance_score": 0.2},
            ]
        )
    )
    async with reranker_for(api) as reranker:
        assert await reranker.score("query", ["a", "b", "c"]) == [0.2, 0.9, 0.5]


@pytest.mark.asyncio
@pytest.mark.parametrize("candidates", [[], ["", "  "]])
async def test_empty_or_blank_candidates_send_no_request(candidates):
    api = FakeRerankAPI()
    async with reranker_for(
        api,
        additional_body_parameters={"instruction": "Find memories."},
        query_template="Question: {query}",
        document_template="Memory: {document}",
    ) as reranker:
        assert await reranker.score("query", candidates) == [0.0] * len(candidates)

    assert api.requests == []


@pytest.mark.asyncio
async def test_request_url_headers_and_body():
    api = FakeRerankAPI()
    async with reranker_for(api, model="Qwen/Qwen3-Reranker-8B") as reranker:
        assert await reranker.score("query", ["a", "b"]) == [1.0, 0.5]

    (request,) = api.requests
    assert request.method == "POST"
    assert request.url == URL
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["content-type"] == "application/json"
    assert api.bodies == [
        {"model": "Qwen/Qwen3-Reranker-8B", "query": "query", "documents": ["a", "b"]}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", [None, SecretStr("")])
async def test_no_authorization_header_without_key(api_key):
    api = FakeRerankAPI()
    async with reranker_for(api, api_key=api_key) as reranker:
        await reranker.score("query", ["a"])

    (request,) = api.requests
    assert "authorization" not in request.headers


@pytest.mark.asyncio
async def test_blank_query_is_replaced():
    api = FakeRerankAPI()
    async with reranker_for(api) as reranker:
        await reranker.score("  ", ["a"])

    assert api.bodies[0]["query"] == "."


@pytest.mark.asyncio
async def test_additional_body_parameters_replace_fields_of_the_request():
    api = FakeRerankAPI()
    async with reranker_for(
        api,
        additional_body_parameters={"model": "other-model", "query": "other query"},
    ) as reranker:
        await reranker.score("query", ["a"])

    assert api.bodies == [
        {"model": "other-model", "query": "other query", "documents": ["a"]}
    ]


@pytest.mark.asyncio
async def test_request_body_carries_prompt():
    api = FakeRerankAPI()
    async with reranker_for(
        api,
        model="Qwen/Qwen3-Reranker-8B",
        additional_body_parameters={
            "instruction": "Find memories that answer the question.",
            "chat_template_kwargs": {"enable_thinking": False},
        },
        query_template="Question: {query}",
        document_template="Memory: {document}",
    ) as reranker:
        assert await reranker.score("Where does Alice live?", ["a", "b"]) == [
            1.0,
            0.5,
        ]

    assert api.bodies == [
        {
            "model": "Qwen/Qwen3-Reranker-8B",
            "query": "Question: Where does Alice live?",
            "documents": ["Memory: a", "Memory: b"],
            "instruction": "Find memories that answer the question.",
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ]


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
async def test_query_template_renders_query(query, expected_query):
    api = FakeRerankAPI()
    async with reranker_for(
        api, query_template="Instruct: memory search\nQuery: {query}"
    ) as reranker:
        await reranker.score(query, ["a"])

    assert api.bodies[0]["query"] == expected_query


@pytest.mark.asyncio
async def test_query_template_fills_every_placeholder_and_unescapes_braces():
    api = FakeRerankAPI()
    async with reranker_for(
        api, query_template='{{"task": "memory search"}} {query} / {query}'
    ) as reranker:
        await reranker.score("query", ["a"])

    assert api.bodies[0]["query"] == '{"task": "memory search"} query / query'


@pytest.mark.asyncio
async def test_document_template_renders_each_document():
    api = FakeRerankAPI()
    async with reranker_for(
        api, document_template='{{"source": "memory"}} {document} / {document}'
    ) as reranker:
        scores = await reranker.score("query", ["a", "{document} {}", ""])

    # Every candidate, blank or holding fields and braces, is rendered the
    # same way, and scored.
    assert scores == [1.0, 0.5, 1.0 / 3]
    assert api.bodies[0]["documents"] == [
        '{"source": "memory"} a / a',
        '{"source": "memory"} {document} {} / {document} {}',
        '{"source": "memory"}  / ',
    ]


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
    query_template, document_template, query_first, expected_text
):
    api = FakeRerankAPI()
    async with reranker_for(
        api, query_template=query_template, document_template=document_template
    ) as reranker:
        await reranker.score("query", ["document"])

    body = api.bodies[0]
    (document,) = body["documents"]
    joined = body["query"] + document if query_first else document + body["query"]
    assert joined == expected_text


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [408, 409, 429, 500, 503, 504])
async def test_retried_status_is_sent_again(sleep, fixed_clock_and_jitter, status):
    api = FakeRerankAPI(status, "ok")
    async with reranker_for(api) as reranker:
        assert await reranker.score("query", ["a", "b"]) == [1.0, 0.5]

    assert len(api.requests) == 2
    assert api.bodies[1] == api.bodies[0]
    assert waits(sleep) == [1.1]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_other_error_status_fails_at_once(sleep, status):
    api = FakeRerankAPI(status)
    async with reranker_for(api) as reranker:
        with pytest.raises(
            ExternalServiceAPIError,
            match=re.escape(
                f"Cohere model rerank-v3.5 because the rerank API answered {status}: "
                f'{{"message":"status {status}"}}'
            ),
        ):
            await reranker.score("query", ["a"])

    assert len(api.requests) == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_retried_status_is_sent_at_most_twice_more(sleep, fixed_clock_and_jitter):
    api = FakeRerankAPI(503)
    async with reranker_for(api) as reranker:
        with pytest.raises(ExternalServiceAPIError, match="answered 503"):
            await reranker.score("query", ["a"])

    assert len(api.requests) == 3
    # The backoff doubles, plus 10% jitter at most.
    assert waits(sleep) == [1.1, 2.2]


@pytest.mark.asyncio
async def test_connect_error_is_retried_at_most_twice(sleep, fixed_clock_and_jitter):
    api = FakeRerankAPI(httpx.ConnectError)
    async with reranker_for(api) as reranker:
        with pytest.raises(
            ExternalServiceAPIError,
            match="due to ConnectError: ConnectError on request 3",
        ) as exc_info:
            await reranker.score("query", ["a"])

    assert len(api.requests) == 3
    assert waits(sleep) == [1.1, 2.2]
    assert isinstance(exc_info.value.__cause__, httpx.ConnectError)


@pytest.mark.asyncio
async def test_connect_error_wait_is_capped(sleep, fixed_clock_and_jitter):
    api = FakeRerankAPI(httpx.ConnectError, httpx.ConnectError, "ok")
    async with reranker_for(api, max_retry_interval_seconds=1) as reranker:
        await reranker.score("query", ["a"])

    assert waits(sleep) == [1.0, 1.0]


@pytest.mark.asyncio
async def test_cancellation_during_a_retry_wait_is_not_wrapped(sleep):
    sleep.side_effect = asyncio.CancelledError
    api = FakeRerankAPI(503, "ok")
    async with reranker_for(api) as reranker:
        with pytest.raises(asyncio.CancelledError):
            await reranker.score("query", ["a"])

    assert len(api.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped_with", [httpx.ReadError, httpx.RemoteProtocolError])
async def test_request_is_sent_once_more_at_once_when_the_connection_drops(
    sleep, caplog, dropped_with
):
    api = FakeRerankAPI(dropped_with, "ok")
    async with reranker_for(
        api,
        additional_body_parameters={"instruction": "Find memories."},
        query_template="Question: {query}",
        document_template="Memory: {document}",
    ) as reranker:
        with caplog.at_level(logging.INFO, logger=CohereReranker.__module__):
            assert await reranker.score("query", ["a", "b"]) == [1.0, 0.5]

    # The second request is the first one again, prompt included.
    first_request, second_request = api.requests
    assert second_request.url == first_request.url
    assert second_request.headers == first_request.headers
    assert api.bodies[1] == api.bodies[0]
    sleep.assert_not_awaited()
    assert [
        (record.levelname, record.getMessage())
        for record in caplog.records
        if record.name == CohereReranker.__module__
    ] == [
        (
            "INFO",
            (
                "Retrying rerank with Cohere model rerank-v3.5 in 0.00 seconds "
                f"after {dropped_with.__name__}"
            ),
        )
    ]


@pytest.mark.asyncio
async def test_gives_up_when_the_connection_drops_again(sleep):
    api = FakeRerankAPI(httpx.ReadError, httpx.RemoteProtocolError)
    async with reranker_for(api) as reranker:
        with pytest.raises(
            ExternalServiceAPIError,
            match="due to RemoteProtocolError: RemoteProtocolError on request 2",
        ) as exc_info:
            await reranker.score("query", ["a"])

    assert len(api.requests) == 2
    assert isinstance(exc_info.value.__cause__, httpx.RemoteProtocolError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steps", "request_count", "wait_count", "error"),
    [
        # A dropped connection is retried apart from the two retries a status
        # or ConnectError gets, in any order.
        ((503, 503, httpx.ReadError, "ok"), 4, 2, None),
        ((httpx.ReadError, 503, 503, "ok"), 4, 2, None),
        ((503, httpx.ReadError, 503, "ok"), 4, 2, None),
        ((429, 429, httpx.RemoteProtocolError, "ok"), 4, 2, None),
        ((httpx.ConnectError, 503, httpx.ReadError, "ok"), 4, 2, None),
        # No more than four requests are sent.
        ((503, 503, httpx.ReadError, 503, 503, "ok"), 4, 2, "answered 503"),
        ((httpx.ReadError, 503, 503, 503), 4, 2, "answered 503"),
        ((503, httpx.ReadError, httpx.ReadError), 3, 1, "due to ReadError"),
    ],
)
async def test_mixed_failures(sleep, steps, request_count, wait_count, error):
    api = FakeRerankAPI(*steps)
    async with reranker_for(api) as reranker:
        if error is None:
            assert await reranker.score("query", ["a", "b"]) == [1.0, 0.5]
        else:
            with pytest.raises(ExternalServiceAPIError, match=error):
                await reranker.score("query", ["a", "b"])

    assert len(api.requests) == request_count
    assert sleep.await_count == wait_count


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "max_retry_interval_seconds", "expected_wait"),
    [
        ({"retry-after-ms": "1500"}, 60, 1.5),
        ({"retry-after-ms": "1500", "retry-after": "3"}, 60, 1.5),
        # retry-after-ms counts only if it is a positive, finite number.
        ({"retry-after-ms": "0", "retry-after": "3"}, 60, 3.0),
        ({"retry-after-ms": "nan", "retry-after": "3"}, 60, 3.0),
        ({"retry-after-ms": "inf", "retry-after": "3"}, 60, 3.0),
        ({"retry-after-ms": "soon", "retry-after": "3"}, 60, 3.0),
        ({"retry-after": " 3 "}, 60, 3.0),
        ({"retry-after": formatdate(NOW + 10, usegmt=True)}, 60, 10.0),
        # A wait the server asks for is capped.
        ({"retry-after": "120"}, 60, 60.0),
        ({"retry-after": "120"}, 5, 5.0),
        # Even a wait with more digits than a float can hold.
        ({"retry-after": "9" * 5000}, 60, 60.0),
        # X-RateLimit-Reset is a Unix time; up to 20% jitter is added.
        ({"x-ratelimit-reset": str(int(NOW) + 10)}, 60, 12.0),
        ({"x-ratelimit-reset": str(int(NOW) + 55)}, 60, 60.0),
        # Retry-After counts before X-RateLimit-Reset.
        ({"retry-after": "3", "x-ratelimit-reset": str(int(NOW) + 10)}, 60, 3.0),
        # A Retry-After of 0 or in the past falls through to X-RateLimit-Reset.
        ({"retry-after": "0", "x-ratelimit-reset": str(int(NOW) + 10)}, 60, 12.0),
        (
            {
                "retry-after": formatdate(NOW - 10, usegmt=True),
                "x-ratelimit-reset": str(int(NOW) + 10),
            },
            60,
            12.0,
        ),
        # Headers that ask for no valid wait leave the backoff.
        ({"retry-after": "tomorrow"}, 60, 1.1),
        ({"retry-after": "-5"}, 60, 1.1),
        ({"retry-after": "3\x1c"}, 60, 1.1),
        ({"x-ratelimit-reset": str(int(NOW) - 10)}, 60, 1.1),
        ({"x-ratelimit-reset": "1.5"}, 60, 1.1),
        # Numbers too large for a date or a float.
        ({"retry-after": "Mon, 01 Jan 99999999999999999999 00:00:00 GMT"}, 60, 1.1),
        ({"retry-after": "Wed, 21 Oct 2099 07:28:00 +99999999999999999999"}, 60, 1.1),
        ({"x-ratelimit-reset": "9" * 400}, 60, 1.1),
        ({}, 60, 1.1),
        ({}, 1, 1.0),
    ],
)
async def test_retry_wait_follows_response_headers(
    sleep, fixed_clock_and_jitter, headers, max_retry_interval_seconds, expected_wait
):
    api = FakeRerankAPI(httpx.Response(429, headers=headers), "ok")
    async with reranker_for(
        api, max_retry_interval_seconds=max_retry_interval_seconds
    ) as reranker:
        await reranker.score("query", ["a"])

    assert waits(sleep) == [pytest.approx(expected_wait)]


@pytest.mark.skipif(
    not hasattr(time, "tzset"),
    reason="tzset is POSIX-only; the process zone cannot be pinned on Windows",
)
@pytest.mark.asyncio
async def test_retry_after_date_without_time_zone_is_in_utc(
    sleep, fixed_clock_and_jitter, monkeypatch
):
    # Pinned under a non-UTC process zone, so that a local-zone reading of the
    # date can't pass by coincidence.
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        api = FakeRerankAPI(
            httpx.Response(429, headers={"retry-after": formatdate(NOW + 10)[:-6]}),
            "ok",
        )
        async with reranker_for(api) as reranker:
            await reranker.score("query", ["a"])
    finally:
        # undo() restores the variable but not libc's cached zone.
        monkeypatch.undo()
        time.tzset()

    assert waits(sleep) == [pytest.approx(10.0)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timeout_error", [httpx.ConnectTimeout, httpx.ReadTimeout, httpx.PoolTimeout]
)
async def test_timeouts_are_not_retried(sleep, timeout_error):
    api = FakeRerankAPI(timeout_error)
    async with reranker_for(api) as reranker:
        with pytest.raises(
            ExternalServiceAPIError, match="because the rerank request timed out"
        ) as exc_info:
            await reranker.score("query", ["a"])

    assert isinstance(exc_info.value.__cause__, timeout_error)
    assert len(api.requests) == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_rerank_is_logged_with_its_cause(caplog):
    async with reranker_for(FakeRerankAPI(httpx.ReadTimeout)) as reranker:
        with pytest.raises(ExternalServiceAPIError) as exc_info:
            await reranker.score("query", ["a"])

    (record,) = [
        record for record in caplog.records if record.name == CohereReranker.__module__
    ]
    assert record.levelno == logging.ERROR
    assert record.getMessage() == str(exc_info.value)
    assert record.exc_info is not None
    assert record.exc_info[0] is httpx.ReadTimeout


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [httpx.WriteError("write failed"), RuntimeError("boom")]
)
async def test_other_errors_are_wrapped_and_not_sent_again(sleep, error):
    requests: list[httpx.Request] = []

    def fail(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise error

    async with reranker_for(fail) as reranker:
        with pytest.raises(
            ExternalServiceAPIError, match=f"due to {type(error).__name__}: {error}$"
        ) as exc_info:
            await reranker.score("query", ["a"])

    assert exc_info.value.__cause__ is error
    assert len(requests) == 1
    sleep.assert_not_awaited()


class TrickleStream(httpx.AsyncByteStream):
    """Response body that sends one byte at a time, without end."""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            await asyncio.sleep(0.01)
            yield b" "


@pytest.mark.asyncio
async def test_request_timeout_bounds_the_whole_request():
    requests: list[httpx.Request] = []

    def trickle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, stream=TrickleStream())

    async with reranker_for(trickle, request_timeout_seconds=0.2) as reranker:
        with pytest.raises(
            ExternalServiceAPIError,
            match=re.escape(
                "because the rerank request timed out: request_timeout_seconds is 0.2,"
            ),
        ) as exc_info:
            await asyncio.wait_for(reranker.score("query", ["a"]), timeout=5)

    assert len(requests) == 1
    assert isinstance(exc_info.value.__cause__, TimeoutError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "error"),
    [
        (b"not json", "not valid at the body: Invalid JSON"),
        (b"", "not valid at the body: Invalid JSON"),
        (b"[]", "not valid at the body"),
        (b"{}", "not valid at results: Field required"),
        (b'{"results": null}', "not valid at results"),
        (b'{"results": [{"index": 0}]}', "results.0.relevance_score"),
        (b'{"results": [{"index": true, "relevance_score": 0.5}]}', "results.0.index"),
        (b'{"results": [{"index": "0", "relevance_score": 0.5}]}', "results.0.index"),
        (b'{"results": [{"index": 0.0, "relevance_score": 0.5}]}', "results.0.index"),
        (
            b'{"results": [{"index": 0, "relevance_score": "0.5"}]}',
            "results.0.relevance_score",
        ),
        (
            b'{"results": [{"index": 0, "relevance_score": NaN}]}',
            "results.0.relevance_score",
        ),
        # A number too large for a float reads as infinity.
        (
            b'{"results": [{"index": 0, "relevance_score": 1e400}]}',
            "results.0.relevance_score: Input should be a finite number",
        ),
        (
            b'{"results": [{"index": 2, "relevance_score": 0.5}]}',
            "has index 2 for 2 documents",
        ),
        (
            b'{"results": [{"index": -1, "relevance_score": 0.5}]}',
            "has index -1 for 2 documents",
        ),
        (
            b'{"results": [{"index": 100000000000000000000, "relevance_score": 0.5}]}',
            "has index 100000000000000000000 for 2 documents",
        ),
        (b'{"results": []}', "has no result for 2 of the 2 documents"),
        (
            (
                b'{"results": [{"index": 0, "relevance_score": 0.5},'
                b' {"index": 0, "relevance_score": 0.4}]}'
            ),
            "has index 0 more than once",
        ),
        (
            b'{"results": [{"index": 0, "relevance_score": 0.5}]}',
            "has no result for 1 of the 2 documents",
        ),
    ],
)
async def test_invalid_response_fails_and_is_not_retried(sleep, content, error):
    api = FakeRerankAPI(httpx.Response(200, content=content))
    async with reranker_for(api) as reranker:
        with pytest.raises(ExternalServiceAPIError, match=error):
            await reranker.score("query", ["a", "b"])

    assert len(api.requests) == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_response_error_does_not_repeat_the_response():
    api = FakeRerankAPI(
        ok_response([{"index": 0, "document": {"text": "Alice lives in Paris."}}])
    )
    async with reranker_for(api) as reranker:
        with pytest.raises(ExternalServiceAPIError) as exc_info:
            await reranker.score("query", ["Alice lives in Paris."])

    assert "Paris" not in str(exc_info.value)
    assert "Paris" not in str(exc_info.value.__cause__)


@pytest.mark.asyncio
async def test_any_finite_score_is_kept():
    # Some rerank APIs answer raw scores, which can be negative, whole or large.
    api = FakeRerankAPI(
        ok_response(
            [
                {"index": 2, "relevance_score": 7},
                {"index": 3, "relevance_score": 1e300},
                {"index": 1, "relevance_score": 0},
                {"index": 0, "relevance_score": -3.5},
            ]
        )
    )
    async with reranker_for(api) as reranker:
        scores = await reranker.score("query", ["a", "b", "c", "d"])

    assert scores == [-3.5, 0.0, 7.0, 1e300]
    assert all(type(score) is float for score in scores)


@pytest.mark.asyncio
async def test_unicode_query_and_documents_are_sent_unchanged():
    api = FakeRerankAPI()
    async with reranker_for(api) as reranker:
        await reranker.score("Où vit Alice ? 🙂", ["Alice vit à Paris.", "東京に住む"])

    assert api.bodies[0]["query"] == "Où vit Alice ? 🙂"
    assert api.bodies[0]["documents"] == ["Alice vit à Paris.", "東京に住む"]


@pytest.mark.asyncio
async def test_blank_document_may_have_no_result():
    api = FakeRerankAPI(ok_response([{"index": 0, "relevance_score": 0.7}]))
    async with reranker_for(api) as reranker:
        assert await reranker.score("query", ["a", " "]) == [0.7, 0.0]


@pytest.mark.asyncio
async def test_blank_candidate_sent_with_a_document_template_needs_a_result():
    # The template's own text makes the document that is sent not blank.
    api = FakeRerankAPI(ok_response([{"index": 0, "relevance_score": 0.7}]))
    async with reranker_for(api, document_template="Memory: {document}") as reranker:
        with pytest.raises(
            ExternalServiceAPIError, match="has no result for 1 of the 2 documents"
        ):
            await reranker.score("query", ["a", " "])


@pytest.mark.asyncio
async def test_extra_response_fields_are_ignored():
    # vLLM's response also has an id, the model, the usage and the documents.
    api = FakeRerankAPI(
        ok_response(
            [
                {"index": 1, "document": {"text": "b"}, "relevance_score": 0.9},
                {"index": 0, "document": {"text": "a"}, "relevance_score": 0.1},
            ],
            id="rerank-1",
            model="Qwen/Qwen3-Reranker-8B",
            usage={"total_tokens": 12},
        )
    )
    async with reranker_for(api) as reranker:
        assert await reranker.score("query", ["a", "b"]) == [0.1, 0.9]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body_length", "expected_end"),
    [
        (500, f"answered 400: {'x' * 500}"),
        (501, f"answered 400: {'x' * 500}..."),
        (600, f"answered 400: {'x' * 500}..."),
    ],
)
async def test_error_message_carries_only_the_start_of_the_body(
    body_length, expected_end
):
    api = FakeRerankAPI(httpx.Response(400, text="x" * body_length))
    async with reranker_for(api) as reranker:
        with pytest.raises(ExternalServiceAPIError) as exc_info:
            await reranker.score("query", ["a"])

    assert str(exc_info.value).endswith(expected_end)


@pytest.mark.asyncio
async def test_cancellation_is_not_sent_again_or_wrapped():
    requests: list[httpx.Request] = []

    def cancel(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise asyncio.CancelledError

    async with reranker_for(cancel) as reranker:
        with pytest.raises(asyncio.CancelledError):
            await reranker.score("query", ["a"])

    assert len(requests) == 1


@pytest.mark.asyncio
async def test_cancelling_a_score_that_waits_for_the_answer_is_not_wrapped():
    requests: list[httpx.Request] = []
    request_sent = asyncio.Event()

    async def answer_late(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        request_sent.set()
        await asyncio.sleep(60)
        return ok_response([{"index": 0, "relevance_score": 1.0}])

    async with reranker_for(answer_late) as reranker:
        score = asyncio.create_task(reranker.score("query", ["a"]))
        await request_sent.wait()
        score.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(score, timeout=5)

    assert len(requests) == 1


@pytest.mark.asyncio
async def test_concurrent_scores_are_in_flight_simultaneously():
    num_calls = 64
    in_flight = 0
    all_in_flight = asyncio.Event()

    async def rerank(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight
        in_flight += 1
        if in_flight == num_calls:
            all_in_flight.set()
        # Deadlocks (and times out) if requests are serialized instead of
        # running concurrently.
        await all_in_flight.wait()
        return ok_response([{"index": 0, "relevance_score": 1.0}])

    async with reranker_for(rerank) as reranker:
        await asyncio.wait_for(
            asyncio.gather(*(reranker.score("query", ["a"]) for _ in range(num_calls))),
            timeout=5,
        )
