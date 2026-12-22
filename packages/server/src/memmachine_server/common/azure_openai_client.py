"""OpenAI clients for models deployed on Azure OpenAI."""

import asyncio

import openai

from memmachine_server.common.configuration.mixin_confs import AzureOpenAIMixin
from memmachine_server.common.optional_dependencies import requires_extra

AZURE_OPENAI_TOKEN_SCOPE = "https://cognitiveservices.azure.com/.default"


def build_azure_openai_client(
    conf: AzureOpenAIMixin, provider: str
) -> openai.AsyncOpenAI:
    """Return a client for the OpenAI v1 API of the Azure resource in `conf`.

    The client sends `conf.api_key` when it is set, and otherwise a Microsoft
    Entra ID token from `DefaultAzureCredential`, which it refreshes before
    the token expires. `provider` names the model in the error raised when the
    `azure` extra is missing.
    """
    base_url = f"{conf.endpoint.rstrip('/')}/openai/v1/"
    if conf.api_key is not None:
        return openai.AsyncOpenAI(
            api_key=conf.api_key.get_secret_value(),
            base_url=base_url,
        )

    with requires_extra("azure", provider):
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider

    # The synchronous credential holds no session that must be closed and is
    # not bound to an event loop, so the client can live as long as the model.
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(), AZURE_OPENAI_TOKEN_SCOPE
    )

    async def get_token() -> str:
        # Most calls return the cached token, but a refresh makes a blocking
        # request, so the provider runs off the event loop.
        return await asyncio.to_thread(token_provider)

    return openai.AsyncOpenAI(api_key=get_token, base_url=base_url)
