"""Errors for providers whose libraries come from an optional extra.

A provider outside the default configuration imports its libraries only when
it is built. When one is missing, `requires_extra` replaces the bare
`ModuleNotFoundError` with an error naming the extra to install.
"""

from collections.abc import Iterator
from contextlib import contextmanager

EXTRA_MODULES: dict[str, frozenset[str]] = {
    "bedrock": frozenset({"boto3", "botocore", "instructor", "langchain_aws"}),
    "cohere": frozenset({"cohere"}),
    "gpu": frozenset({"sentence_transformers"}),
    "hnswlib": frozenset({"hnswlib"}),
    "litellm": frozenset({"litellm"}),
    "milvus": frozenset({"pymilvus", "grpc"}),
    "nebula": frozenset({"nebulagraph_python"}),
    "postgres": frozenset({"asyncpg", "pgvector"}),
    "qdrant": frozenset({"qdrant_client", "grpc"}),
    "sqlite-vec": frozenset({"sqlite_vec"}),
}
"""The top-level modules each extra of memmachine-server installs."""


class MissingExtraError(ImportError):
    """A provider's library is missing because its extra is not installed."""

    def __init__(self, *, extra: str, provider: str, module: str) -> None:
        """Name the missing module, the provider needing it, and its extra."""
        super().__init__(
            f"{module} is required for {provider}. "
            f'Install it with: pip install "memmachine-server[{extra}]"',
            name=module,
        )
        self.extra = extra
        self.provider = provider


@contextmanager
def requires_extra(extra: str, provider: str) -> Iterator[None]:
    """Name `extra` when an import in the block misses one of its modules.

    A missing module that `extra` does not install is re-raised unchanged,
    so a broken import elsewhere is not mistaken for a missing extra.
    """
    try:
        yield
    except ModuleNotFoundError as e:
        module = (e.name or "").partition(".")[0]
        if module not in EXTRA_MODULES[extra]:
            raise
        raise MissingExtraError(extra=extra, provider=provider, module=module) from e
