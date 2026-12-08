"""Classify transport failures at the SDK boundary without a live provider."""

import httpx
import pytest
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI

from cognee.infrastructure.llm.overload_policy import overload_evidence
from cognee.infrastructure.llm.retry_config import should_retry_llm_exception


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transport_error", "sdk_error", "expected_evidence"),
    [
        (httpx.ReadTimeout, APITimeoutError, "APITimeoutError"),
        (httpx.RemoteProtocolError, APIConnectionError, None),
        (httpx.ConnectError, APIConnectionError, None),
    ],
)
async def test_provider_retryability_and_overload_evidence(
    transport_error, sdk_error, expected_evidence
):
    """A retryable connection error alone does not prove upstream saturation."""

    def fail_request(request: httpx.Request) -> httpx.Response:
        raise transport_error("Synthetic transport error", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_request)) as transport:
        client = AsyncOpenAI(
            api_key="fixture-only",
            base_url="https://fixture.invalid/v1",
            http_client=transport,
            max_retries=0,
        )
        with pytest.raises(sdk_error) as outcome:
            await client.chat.completions.create(
                model="fixture", messages=[{"role": "user", "content": "fixture"}]
            )

    error = outcome.value
    assert type(error) is sdk_error
    assert isinstance(error.__cause__, transport_error)
    assert should_retry_llm_exception(error)
    assert overload_evidence(error) == expected_evidence
