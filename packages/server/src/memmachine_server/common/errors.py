"""Custom exceptions for MemMachine."""

from collections.abc import Awaitable, Mapping

from pydantic import JsonValue


class MemMachineError(RuntimeError):
    """Base class for MemMachine errors."""


class InvalidArgumentError(MemMachineError):
    """Error for invalid arguments."""


class ResourceNotFoundError(InvalidArgumentError):
    """Error when a specified resource is not found."""


class RerankerNotFoundError(ResourceNotFoundError):
    """Error when a specified reranker is not found."""

    def __init__(self, reranker_name: str) -> None:
        """Initialize with the name of the missing reranker."""
        self.reranker_name = reranker_name
        super().__init__(
            f"Reranker '{reranker_name}' is not defined in the configuration."
        )


class EmbedderNotFoundError(ResourceNotFoundError):
    """Error when a specified embedder is not found."""

    def __init__(self, embedder_name: str) -> None:
        """Initialize with the name of the missing embedder."""
        self.embedder_name = embedder_name
        super().__init__(
            f"Embedder '{embedder_name}' is not defined in the configuration."
        )


class LanguageModelNotFoundError(ResourceNotFoundError):
    """Error when a specified language model is not found."""

    def __init__(self, llm_model_name: str) -> None:
        """Initialize with the name of the missing language model."""
        self.llm_model_name = llm_model_name
        super().__init__(
            f"Language model '{llm_model_name}' is not defined in the configuration."
        )


class ConfigurationError(MemMachineError):
    """Error related to system configuration."""


class NotPreparedError(ConfigurationError):
    """Error when a durable resource `prepare` creates is missing, or is not what its store needs."""


class NotPreparedReport:
    """The stores a check of a configuration found not prepared, each with what it raised."""

    def __init__(self) -> None:
        """Start with no store found not prepared."""
        self.stores: list[tuple[str, NotPreparedError]] = []

    async def validate(self, store: str, validation: Awaitable[None]) -> bool:
        """
        Await a store's validation, recording the store if it raises `NotPreparedError`.

        Caught by exactly this type: only `NotPreparedError` means running
        `prepare` is the answer, and its base class, `ConfigurationError`, is
        also raised for a database that cannot be reached. Any other error
        propagates and ends the check, whose answer would otherwise leave out
        what that store would have said.

        Returns:
            bool: Whether the store validated.
        """
        try:
            await validation
        except NotPreparedError as error:
            self.add(store, error)
            return False
        return True

    def add(self, store: str, error: NotPreparedError) -> None:
        """Record a store as not prepared."""
        self.stores.append((store, error))


class DefaultRerankerNotConfiguredError(ConfigurationError):
    """Error when default reranker is missing."""

    def __init__(self) -> None:
        """Initialize the error."""
        super().__init__("No default reranker is configured.")


class DefaultEmbedderNotConfiguredError(ConfigurationError):
    """Error when default embedder is missing."""

    def __init__(self) -> None:
        """Initialize the error."""
        super().__init__("No default embedder is configured.")


class DefaultLLMModelNotConfiguredError(ConfigurationError):
    """Error when default language model is missing."""

    def __init__(self) -> None:
        """Initialize the error."""
        super().__init__("No default language model is configured.")


class SessionAlreadyExistsError(MemMachineError):
    """Error when trying to create a session that already exists."""

    def __init__(self, session_key: str) -> None:
        """Initialize with the session key that already exists."""
        self.session_key = session_key
        super().__init__(f"Session '{session_key}' already exists.")

    def __repr__(self) -> str:
        """Return a helpful debug representation."""
        return f"SessionAlreadyExistsError('{self.session_key}')"


class SessionNotFoundError(MemMachineError):
    """Error when trying to retrieve a session."""

    def __init__(self, session_key: str) -> None:
        """Initialize with the session key that does not exist."""
        self.session_key = session_key
        super().__init__(f"Session '{session_key}' does not exist.")

    def __repr__(self) -> str:
        """Return a helpful debug representation."""
        return f"SessionNotFoundError('{self.session_key}')"


class SessionInUseError(MemMachineError):
    """Error when trying to delete a session that is currently in use."""

    def __init__(self, session_key: str, ref_count: int = 0) -> None:
        """Initialize with the session key that is in use."""
        self.session_key = session_key
        msg = f"Session '{session_key}' is in use and can't be deleted."
        if ref_count > 0:
            msg += f" Reference count: {ref_count}."
        super().__init__(msg)

    def __repr__(self) -> str:
        """Return a helpful debug representation."""
        return f"SessionInUseError('{self.session_key}')"


class SessionDeletedError(MemMachineError):
    """Error when trying to retrieve a deleted session."""

    def __init__(self, session_key: str) -> None:
        """Initialize with the session key that has been deleted."""
        self.session_key = session_key
        super().__init__(f"Session '{session_key}' has been deleted.")

    def __repr__(self) -> str:
        """Return a helpful debug representation."""
        return f"SessionDeletedError('{self.session_key}')"


class ShortTermMemoryClosedError(MemMachineError):
    """Error when trying to access closed short-term memory."""

    def __init__(self, session_key: str) -> None:
        """Initialize with the session key of the closed short-term memory."""
        self.session_key = session_key
        super().__init__(f"Short-term memory for session '{session_key}' is closed.")


class InvalidPasswordError(MemMachineError):
    """Error for invalid password scenarios."""


class Neo4JConfigurationError(MemMachineError):
    """Error related to Neo4J configuration."""


class SQLConfigurationError(MemMachineError):
    """Error related to SQL configuration."""


class QdrantConfigurationError(MemMachineError):
    """Error related to Qdrant configuration."""


class MilvusConfigurationError(MemMachineError):
    """Error related to Milvus configuration."""


class VectorStoreConfigurationError(MemMachineError):
    """Error related to VectorStore configuration."""


class InvalidLanguageModelError(MemMachineError):
    """Exception raised for invalid language model."""


class InvalidEmbedderError(MemMachineError):
    """Exception raised for invalid embedder."""


class InvalidRerankerError(MemMachineError):
    """Exception raised for invalid reranker."""


class InvalidSetIdConfigurationError(MemMachineError):
    """Exception raised for invalid set id configuration."""

    def __init__(self, set_id: str) -> None:
        """Initialize with the invalid set id."""
        self.set_id = set_id

        super().__init__(f"Invalid set id: {self.set_id}")

    def __repr__(self) -> str:
        """Return a helpful debug representation."""
        return f"InvalidSetIdConfigurationError('{self.set_id}')"


class SetIdNotEnabledError(MemMachineError):
    """Exception raised for invalid set id."""

    def __init__(
        self,
        org_id: str,
        project_id: str,
        is_org_level: bool,
        metadata: Mapping[str, JsonValue],
    ) -> None:
        """Initialize with the org/project ids and metadata."""
        self.org_id = org_id
        self.project_id = project_id
        self.metadata = metadata
        self.is_org_level = is_org_level

        super().__init__(
            f"Passed metadata combination not enabled for org '{self.org_id}', project '{self.project_id}', as {'org' if is_org_level else 'project'} level, and metadata '{self.metadata}'"
        )

    def __repr__(self) -> str:
        """Return a helpful debug representation."""
        return f"SetIdNotEnabledError('{self.org_id}', '{self.project_id}', {'ORG_LEVEL' if self.is_org_level else 'PROJ_LEVEL'}, {self.metadata})"


class ResourceNotReadyError(MemMachineError):
    """
    Raised when an operation requires a resource that is not ready.

    This typically occurs when a resource (embedder, language model, reranker)
    failed to initialize during startup but is required for an API operation.
    """

    def __init__(self, message: str, resource_name: str | None = None) -> None:
        """Initialize with message and optional resource name."""
        self.resource_name = resource_name
        super().__init__(message)


class EpisodicMemoryManagerClosedError(MemMachineError):
    """Exception raised when operating on a closed EpisodicMemory instance."""

    def __init__(self) -> None:
        """Initialize the error."""
        super().__init__("The EpisodicMemoryManager is closed and cannot be used.")

    def __repr__(self) -> str:
        """Return a helpful debug representation."""
        return "EpisodicMemoryManagerClosedError()"


class CategoryNotFoundError(MemMachineError):
    """Exception raised when a category does not exist for a set_id."""

    def __init__(self, set_id: str, category_name: str) -> None:
        """Initialize with the set_id and category name."""
        self.set_id = set_id
        self.category_name = category_name
        super().__init__(
            f"Category '{category_name}' does not exist for set_id '{set_id}'. "
            f"Please create the category before adding features to it."
        )

    def __repr__(self) -> str:
        """Return a helpful debug representation."""
        return f"CategoryNotFoundError('{self.set_id}', '{self.category_name}')"
