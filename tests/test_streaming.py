from __future__ import annotations

from typing import Any, AsyncIterator, Iterator, List

import pytest

from portkey_ai.api_resources.base_client import (
    APIClient,
    AsyncAPIClient,
    MissingStreamClassError,
)
from portkey_ai.api_resources.streaming import (
    AsyncStream,
    SSEDecoder,
    ServerSentEvent,
    Stream,
)
from portkey_ai.api_resources.utils import Options, create_model_instance


SSE_BODY = 'data: {"v": 1}\n\ndata: {"v": 2}'
SSE_BODY_WITH_DONE = SSE_BODY + "\n\ndata: [DONE]"


class FakeChunk:
    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


class FakeResponse:
    """Minimal stand-in for an httpx streamed response."""

    def __init__(self, text: str) -> None:
        self._lines = text.split("\n")
        self.sync_close_count = 0
        self.async_close_count = 0
        self.headers = {"content-type": "text/event-stream"}
        self.request = None
        self.status_code = 200

    def iter_lines(self) -> Iterator[str]:
        for line in self._lines:
            yield line

    def raise_for_status(self) -> None:
        return None

    def close(self) -> None:
        self.sync_close_count += 1

    async def aiter_lines(self) -> AsyncIterator[str]:
        for line in self._lines:
            yield line

    async def aclose(self) -> None:
        self.async_close_count += 1


# ---------------------------------------------------------------------------
# SSEDecoder: tail frame without a terminating blank line must still flush
# ---------------------------------------------------------------------------


def test_decoder_flushes_tail_frame_without_trailing_blank_line() -> None:
    decoder = SSEDecoder()

    events = list(decoder.iter(iter(SSE_BODY.split("\n"))))

    assert len(events) == 2
    assert [event.data for event in events] == ['{"v": 1}', '{"v": 2}']
    assert all(isinstance(event, ServerSentEvent) for event in events)


def test_decoder_does_not_synthesize_empty_event() -> None:
    assert list(SSEDecoder().iter(iter([]))) == []
    # A stream ending on a blank line dispatches its event once; the end-of-input
    # flush must not manufacture a second, empty event.
    lines = ['data: {"v": 1}', ""]
    events = list(SSEDecoder().iter(iter(lines)))
    assert len(events) == 1
    assert events[0].data == '{"v": 1}'


@pytest.mark.asyncio
async def test_async_decoder_flushes_tail_frame_without_trailing_blank_line() -> None:
    async def lines() -> AsyncIterator[str]:
        for line in SSE_BODY.split("\n"):
            yield line

    events = [event async for event in SSEDecoder().aiter(lines())]

    assert [event.data for event in events] == ['{"v": 1}', '{"v": 2}']


# ---------------------------------------------------------------------------
# Stream: connection release across exhaustion, DONE, early stop and errors
# ---------------------------------------------------------------------------


def test_sync_stream_closes_response_once_on_full_consumption() -> None:
    response = FakeResponse(SSE_BODY_WITH_DONE)
    stream = Stream(response=response, cast_to=FakeChunk)

    chunks: List[FakeChunk] = list(stream)

    assert len(chunks) == 2
    assert response.sync_close_count == 1
    # Explicitly closing after a completed read must not double-close.
    stream.close()
    assert response.sync_close_count == 1


def test_sync_stream_releases_handle_immediately_on_early_stop() -> None:
    response = FakeResponse(SSE_BODY)
    stream = Stream(response=response, cast_to=FakeChunk)

    for _chunk in stream:
        break

    assert response.sync_close_count == 1
    stream.close()
    assert response.sync_close_count == 1


def test_sync_stream_context_manager_closes_even_when_iteration_breaks() -> None:
    response = FakeResponse(SSE_BODY)

    with Stream(response=response, cast_to=FakeChunk) as stream:
        for _chunk in stream:
            break

    assert response.sync_close_count == 1


def test_sync_stream_closes_response_when_error_event_is_raised() -> None:
    body = 'data: {"v": 1}\n\nevent: error\ndata: boom'
    response = FakeResponse(body)
    stream = Stream(response=response, cast_to=FakeChunk)

    with pytest.raises(Exception):
        list(stream)

    assert response.sync_close_count == 1


@pytest.mark.asyncio
async def test_async_stream_closes_response_once_on_full_consumption() -> None:
    response = FakeResponse(SSE_BODY_WITH_DONE)
    stream = AsyncStream(response=response, cast_to=FakeChunk)

    chunks = [chunk async for chunk in stream]

    assert len(chunks) == 2
    assert response.async_close_count == 1
    await stream.close()
    assert response.async_close_count == 1


@pytest.mark.asyncio
async def test_async_stream_context_manager_releases_handle_on_early_stop() -> None:
    response = FakeResponse(SSE_BODY)

    async with AsyncStream(response=response, cast_to=FakeChunk) as stream:
        async for _chunk in stream:
            break

    assert response.async_close_count == 1


@pytest.mark.asyncio
async def test_async_stream_explicit_close_releases_handle_after_early_stop() -> None:
    response = FakeResponse(SSE_BODY)
    stream = AsyncStream(response=response, cast_to=FakeChunk)

    async for _chunk in stream:
        break
    # The async generator is only finalized when explicitly closed; stopping
    # must therefore return the connection as soon as close() is awaited.
    await stream.close()

    assert response.async_close_count == 1
    await stream.close()
    assert response.async_close_count == 1


@pytest.mark.asyncio
async def test_async_stream_closes_response_when_error_event_is_raised() -> None:
    body = 'data: {"v": 1}\n\nevent: error\ndata: boom'
    response = FakeResponse(body)
    stream = AsyncStream(response=response, cast_to=FakeChunk)

    with pytest.raises(Exception):
        async for _chunk in stream:
            pass

    assert response.async_close_count == 1


# ---------------------------------------------------------------------------
# _request: streamed responses are released when the wrapper cannot be built
# ---------------------------------------------------------------------------


def _options() -> Options:
    options = create_model_instance(Options)
    options.method = "POST"
    options.url = "http://localhost/v1/chat/completions"
    return options


def test_sync_request_closes_response_when_stream_cls_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = APIClient(api_key="test-key")
    response = FakeResponse(SSE_BODY)

    def fake_send(*args: Any, **kwargs: Any) -> FakeResponse:
        return response

    monkeypatch.setattr(client._client, "send", fake_send)

    with pytest.raises(MissingStreamClassError):
        client._request(
            options=_options(),
            stream=True,
            cast_to=FakeChunk,
            stream_cls=None,
        )

    assert response.sync_close_count == 1
    client.close()


def test_sync_request_closes_response_when_wrapper_construction_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = APIClient(api_key="test-key")
    response = FakeResponse(SSE_BODY)

    def fake_send(*args: Any, **kwargs: Any) -> FakeResponse:
        return response

    def broken_stream_cls(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("wrapper boom")

    monkeypatch.setattr(client._client, "send", fake_send)
    monkeypatch.setattr(
        client, "_extract_stream_chunk_type", lambda stream_cls: FakeChunk
    )

    with pytest.raises(RuntimeError, match="wrapper boom"):
        client._request(
            options=_options(),
            stream=True,
            cast_to=FakeChunk,
            stream_cls=broken_stream_cls,  # type: ignore[arg-type]
        )

    assert response.sync_close_count == 1
    client.close()


@pytest.mark.asyncio
async def test_async_request_closes_response_when_stream_cls_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = AsyncAPIClient(api_key="test-key")
    response = FakeResponse(SSE_BODY)

    async def fake_send(*args: Any, **kwargs: Any) -> FakeResponse:
        return response

    monkeypatch.setattr(client._client, "send", fake_send)

    with pytest.raises(MissingStreamClassError):
        await client._request(
            options=_options(),
            stream=True,
            cast_to=FakeChunk,
            stream_cls=None,
        )

    assert response.async_close_count == 1
    await client.close()


@pytest.mark.asyncio
async def test_async_request_closes_response_when_wrapper_construction_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = AsyncAPIClient(api_key="test-key")
    response = FakeResponse(SSE_BODY)

    async def fake_send(*args: Any, **kwargs: Any) -> FakeResponse:
        return response

    def broken_stream_cls(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("wrapper boom")

    monkeypatch.setattr(client._client, "send", fake_send)
    monkeypatch.setattr(
        client, "_extract_stream_chunk_type", lambda stream_cls: FakeChunk
    )

    with pytest.raises(RuntimeError, match="wrapper boom"):
        await client._request(
            options=_options(),
            stream=True,
            cast_to=FakeChunk,
            stream_cls=broken_stream_cls,  # type: ignore[arg-type]
        )

    assert response.async_close_count == 1
    await client.close()
