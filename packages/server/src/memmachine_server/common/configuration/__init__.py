"""Configuration models and helpers for MemMachine runtime."""

from __future__ import annotations

import logging
import os
from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeGuard, cast

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from memmachine_server.common.configuration.database_conf import DatabasesConf
from memmachine_server.common.configuration.embedder_conf import EmbeddersConf
from memmachine_server.common.configuration.episodic_config import (
    EpisodicMemoryConfPartial,
    LongTermMemoryConfPartial,
)
from memmachine_server.common.configuration.language_model_conf import (
    LanguageModelsConf,
)
from memmachine_server.common.configuration.log_conf import LogConf
from memmachine_server.common.configuration.mixin_confs import (
    ApiKeyMixin,
    YamlSerializableMixin,
)
from memmachine_server.common.configuration.reranker_conf import RerankersConf
from memmachine_server.common.configuration.retrieval_config import RetrievalAgentConf
from memmachine_server.common.data_types import SimilarityMetric
from memmachine_server.common.errors import (
    DefaultEmbedderNotConfiguredError,
    DefaultLLMModelNotConfiguredError,
    DefaultRerankerNotConfiguredError,
    EmbedderNotFoundError,
    LanguageModelNotFoundError,
    RerankerNotFoundError,
)
from memmachine_server.semantic_memory.semantic_model import SemanticCategory
from memmachine_server.semantic_memory.semantic_session_manager import (
    SemanticSessionManager,
)
from memmachine_server.server.prompt.default_prompts import (
    PREDEFINED_SEMANTIC_CATEGORIES,
)

YamlValue = dict[str, "YamlValue"] | list["YamlValue"] | str | int | float | bool | None


logger = logging.getLogger(__name__)


def _warn_unknown_config_fields(
    data: dict[str, YamlValue], model: BaseModel, path: str = ""
) -> None:
    """Report ignored YAML keys against the models selected during validation."""
    if isinstance(
        model, (DatabasesConf, EmbeddersConf, LanguageModelsConf, RerankersConf)
    ):
        _warn_unknown_resource_fields(data, model, path)
        return

    for key, value in data.items():
        field_path = f"{path}.{key}" if path else key
        if key not in type(model).model_fields:
            logger.warning("Unknown configuration field '%s' is ignored", field_path)
            continue
        field_value = getattr(model, key)
        if isinstance(value, dict) and isinstance(field_value, BaseModel):
            _warn_unknown_config_fields(value, field_value, field_path)


def _warn_unknown_resource_fields(
    data: dict[str, YamlValue],
    model: DatabasesConf | EmbeddersConf | LanguageModelsConf | RerankersConf,
    path: str,
) -> None:
    """Match YAML resource IDs to their parsed provider configuration models."""
    # Resource parsers group configurations by provider, while YAML keys them by ID.
    configurations: dict[str, BaseModel] = {
        resource_id: configuration
        for field_name in type(model).model_fields
        for resource_id, configuration in getattr(model, field_name).items()
    }
    for resource_id, definition in data.items():
        if not isinstance(definition, dict):
            continue
        resource_path = f"{path}.{resource_id}"
        for key in definition:
            if key not in {"provider", "config"}:
                logger.warning(
                    "Unknown configuration field '%s' is ignored",
                    f"{resource_path}.{key}",
                )
        config_data = definition.get("config")
        if isinstance(config_data, dict):
            _warn_unknown_config_fields(
                config_data, configurations[resource_id], f"{resource_path}.config"
            )


# The floor of event memory's tombstone retention on a remote vector store: a
# write in flight when its partition is deleted lands within its client's
# request timeout plus the server's delay, so the floor is the request
# timeout times this factor, plus these extra seconds.
_RETENTION_FLOOR_TIMEOUT_FACTOR = 10
_RETENTION_FLOOR_EXTRA_SECONDS = 300


def _is_openai_incomplete(conf: ApiKeyMixin) -> bool:
    """Check if an OpenAI-based config has empty credentials and no base_url."""
    api_key = getattr(conf, "api_key", None)
    base_url = getattr(conf, "base_url", None)
    if api_key is None:
        return False
    try:
        api_key_value = api_key.get_secret_value()
    except Exception:
        return False
    if api_key_value != "":
        return False
    return base_url is None or (isinstance(base_url, str) and not base_url)


class SessionManagerConf(YamlSerializableMixin):
    """Configuration for the session database connection."""

    database: str = Field(
        default="",
        description="The database ID to use for session manager",
    )
    instance_cache_size: int = Field(
        default=0,
        ge=0,
        description="Maximum number of episodic memory instances to cache; 0 disables idle caching",
    )
    tombstone_retention_seconds: int = Field(
        default=86400,
        gt=0,
        description=(
            "Seconds between a session's deletion and the start of its purge. "
            "It must be longer than any request takes to finish its writes"
        ),
    )


class EpisodeStoreConf(YamlSerializableMixin):
    """Configuration for the episode storage."""

    database: str = Field(
        default="",
        description="The database ID to use for episode storage",
    )
    with_count_cache: bool = Field(
        default=False,
        description=(
            "Enable the in-memory cache for session message counts only when a "
            "single server process uses the episode store. Other processes' "
            "writes do not invalidate the cache."
        ),
    )


class SemanticMemoryStorageBackend(StrEnum):
    """Supported semantic memory storage backends."""

    AUTO = "auto"
    PGVECTOR = "pgvector"
    NEO4J = "neo4j"
    VECTOR_STORE = "vector_store"


class SemanticMemoryConf(YamlSerializableMixin):
    """Configuration for semantic memory defaults."""

    enabled: bool = Field(
        default=True,
        description="Whether semantic memory is enabled. "
        "Auto-disabled when required backend, config_database, llm_model, "
        "or embedding_model fields are empty. Deleting a project or its "
        "episodes still removes its stored semantic data while database "
        "(or feature_store and vector_collection) remains set.",
    )
    database: str | None = Field(
        default=None,
        description="The database to use for semantic memory",
    )
    storage_backend: SemanticMemoryStorageBackend = Field(
        default=SemanticMemoryStorageBackend.AUTO,
        description=(
            "Semantic storage backend. 'auto' preserves legacy database provider "
            "detection; 'vector_store' uses a relational database plus VectorStore."
        ),
    )
    feature_store: str | None = Field(
        default=None,
        description=(
            "The relational database resource id used to store semantic feature data "
            "when storage_backend is 'vector_store'."
        ),
    )
    vector_collection: str | None = Field(
        default=None,
        description=(
            "The VectorStore resource id used to store semantic feature embeddings "
            "when storage_backend is 'vector_store'."
        ),
    )
    vector_dimensions: int | None = Field(
        default=None,
        description=(
            "Vector dimensions for semantic memory embeddings. If omitted for "
            "vector_store storage, the configured embedder dimensions are used."
        ),
        gt=0,
    )
    vector_similarity_metric: SimilarityMetric = Field(
        default=SimilarityMetric.COSINE,
        description="Similarity metric for vector_store semantic memory search.",
    )
    config_database: str | None = Field(
        default=None,
        description="The config database to use for semantic memory",
    )
    with_config_cache: bool = Field(
        default=True,
        description="Whether to use a in memory cache for semantic memory config.",
    )
    llm_model: str | None = Field(
        default=None,
        description="The default language model to use for semantic memory",
    )
    embedding_model: str | None = Field(
        default=None,
        description="The embedding model to use for semantic memory",
    )

    ingestion_trigger_messages: int = Field(
        default=5,
        description="The amount of uningested messages to trigger an ingestion.",
    )
    ingestion_trigger_age: timedelta = Field(
        default=timedelta(minutes=5),
        description="The amount of time a message is uningested before triggering an ingestion.",
    )
    missing_episode_grace_period_sec: float = Field(
        default=30.0,
        ge=0,
        description="Seconds to retry a semantic history row while its episode is missing.",
    )
    max_features_per_update: int = Field(
        default=50,
        description=(
            "Maximum number of existing features passed to the LLM per ingestion update call. "
            "Limits the LLM response size to prevent token-budget overflow when the profile "
            "has grown very large."
        ),
        gt=0,
    )

    @model_validator(mode="after")
    def _auto_disable_when_incomplete(self) -> SemanticMemoryConf:
        """Auto-disable semantic memory when required fields are missing."""
        self.auto_disable_when_incomplete()
        return self

    def storage_configured(self) -> bool:
        """Whether the selected storage backend has its storage set."""
        if self.storage_backend == SemanticMemoryStorageBackend.VECTOR_STORE:
            return bool(self.feature_store and self.vector_collection)
        return bool(self.database)

    def missing_required_fields(self) -> list[str]:
        """Names of the fields that must be set for semantic memory to run."""
        missing: list[str] = []
        if not self.storage_configured():
            if self.storage_backend == SemanticMemoryStorageBackend.VECTOR_STORE:
                missing.extend(
                    name
                    for name in ("feature_store", "vector_collection")
                    if not getattr(self, name)
                )
            else:
                missing.append("database")
        missing.extend(
            name
            for name in ("config_database", "llm_model", "embedding_model")
            if not getattr(self, name)
        )
        return missing

    def auto_disable_when_incomplete(self) -> list[str]:
        """Disable semantic memory if a required field is missing.

        Runs at validation time and again after in-place updates (the runtime
        config API assigns fields without re-validating). Returns the missing
        field names when this call flipped ``enabled`` to False, else ``[]``.
        """
        if not self.enabled:
            return []
        missing = self.missing_required_fields()
        if not missing:
            return []
        logger.warning(
            "Semantic memory auto-disabled: missing required fields (%s).",
            ", ".join(missing),
        )
        self.enabled = False
        return missing


def _read_txt(filename: str) -> str:
    """Read a text file into a string, resolving relative paths from CWD."""
    path = Path(filename)
    if not path.is_absolute():
        path = Path.cwd() / path

    with path.open("r", encoding="utf-8") as f:
        return f.read()


class PromptConf(YamlSerializableMixin):
    """Prompt configuration for semantic memory contexts."""

    default_org_categories: list[str] = Field(
        default=[],
        description="The default prompts to use for semantic organization memory",
    )
    default_project_categories: list[str] = Field(
        default=["profile_prompt"],
        description="The default prompts to use for semantic project memory",
    )
    default_user_categories: list[str] = Field(
        default=[],
        description="The default prompts to use for semantic user memory",
    )
    episode_summary_system_prompt_path: str = Field(
        default="",
        description="The prompt template to use for episode summary generation - system part",
    )
    episode_summary_user_prompt_path: str = Field(
        default="",
        description="The prompt template to use for episode summary generation - user part",
    )

    @classmethod
    def prompt_exists(cls, prompt_name: str) -> bool:
        """Return True if the prompt name is known."""
        return prompt_name in PREDEFINED_SEMANTIC_CATEGORIES

    @field_validator(
        "default_project_categories",
        "default_org_categories",
        "default_user_categories",
        check_fields=True,
    )
    @classmethod
    def validate_profile(cls, v: list[str]) -> list[str]:
        """Validate that provided prompts exist."""
        for prompt_name in v:
            if not cls.prompt_exists(prompt_name):
                raise ValueError(f"Prompt {prompt_name} does not exist")
        return v

    @property
    def episode_summary_system_prompt(self) -> str:
        """Load the system portion of the episode summary prompt."""
        file_path = self.episode_summary_system_prompt_path
        if not file_path:
            txt = "default_episode_summary_system_prompt.txt"
            file_path = str(Path(__file__).parent / txt)
        return _read_txt(file_path)

    @property
    def episode_summary_user_prompt(self) -> str:
        """Load the user portion of the episode summary prompt."""
        file_path = self.episode_summary_user_prompt_path
        if not file_path:
            txt = "default_episode_summary_user_prompt.txt"
            file_path = str(Path(__file__).parent / txt)
        return _read_txt(file_path)

    @property
    def default_semantic_categories(
        self,
    ) -> dict[SemanticSessionManager.SetType, list[SemanticCategory]]:
        """Build the default semantic categories for each isolation type."""
        semantic_categories = PREDEFINED_SEMANTIC_CATEGORIES

        return {
            SemanticSessionManager.SetType.OrgSet: [
                semantic_categories[s_name] for s_name in self.default_org_categories
            ],
            SemanticSessionManager.SetType.ProjectSet: [
                semantic_categories[s_name]
                for s_name in self.default_project_categories
            ],
            SemanticSessionManager.SetType.UserSet: [
                semantic_categories[s_name] for s_name in self.default_user_categories
            ],
            SemanticSessionManager.SetType.OtherSet: [],
        }


class ResourcesConf(BaseModel):
    """Configuration for MemMachine common resources."""

    embedders: EmbeddersConf
    language_models: LanguageModelsConf
    rerankers: RerankersConf
    databases: DatabasesConf

    def to_yaml_dict(self) -> dict:
        return {
            "embedders": self.embedders.to_yaml_dict(),
            "language_models": self.language_models.to_yaml_dict(),
            "rerankers": self.rerankers.to_yaml_dict(),
            "databases": self.databases.to_yaml_dict(),
        }

    def to_yaml(self) -> str:
        """Serialize the resources configuration to a YAML string."""
        data = self.to_yaml_dict()
        return yaml.safe_dump(data, sort_keys=True)

    @model_validator(mode="before")
    @classmethod
    def parse(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data

        embedders = EmbeddersConf.parse(data)
        language_models = LanguageModelsConf.parse(data)
        rerankers = RerankersConf.parse(data)
        databases = DatabasesConf.parse(data)

        return {
            "embedders": embedders,
            "language_models": language_models,
            "rerankers": rerankers,
            "databases": databases,
        }


class ServerConf(YamlSerializableMixin):
    """Configuration for MemMachine API server settings."""

    host: str = Field(
        default="localhost",
        description="The host address for the MemMachine API server",
    )
    port: int = Field(
        default=8080,
        description="The port number for the MemMachine API server",
        gt=0,
        lt=65536,
    )
    metrics_port: int | None = Field(
        default=None,
        description=(
            "The port number for a Prometheus metrics endpoint served from its "
            "own thread, apart from the MemMachine API server"
        ),
        gt=0,
        lt=65536,
    )

    @model_validator(mode="before")
    @classmethod
    def _overwrite_with_env_variable(cls, data: dict) -> dict:
        data = dict(data or {})

        host = os.getenv("HOST")
        if host:
            data["host"] = host

        port = os.getenv("PORT")
        if port:
            data["port"] = port

        return data


class EventMemoryIds(NamedTuple):
    """The ids of the stores and the embedder that every project's event memory uses."""

    vector_store: str
    segment_store: str
    partition_registry: str
    embedder: str


class Configuration(BaseModel):
    """Aggregate configuration for MemMachine services."""

    episodic_memory: EpisodicMemoryConfPartial
    retrieval_agent: RetrievalAgentConf = RetrievalAgentConf()
    semantic_memory: SemanticMemoryConf = Field(
        default_factory=lambda: SemanticMemoryConf(enabled=False),
        description="Semantic memory configuration. Omitting the section disables semantic memory.",
    )
    logging: LogConf
    prompt: PromptConf = PromptConf()
    session_manager: SessionManagerConf
    resources: ResourcesConf
    episode_store: EpisodeStoreConf
    server: ServerConf = ServerConf()

    # Path to the configuration file (set when loaded from file)
    _config_file_path: str | None = None

    @field_validator("semantic_memory", mode="before")
    @classmethod
    def _empty_semantic_section_disables(cls, value: object) -> object:
        """Treat a bare ``semantic_memory:`` key (YAML null or ``{}``) as disabled."""
        if value is None or value == {}:
            return {"enabled": False}
        return value

    def auto_disable_semantic_memory(self) -> str | None:
        """Re-run the load-time semantic memory checks after an in-place update.

        The runtime config API assigns fields without re-validating, so both
        load-time guards (required fields, OpenAI credentials) are re-applied
        here. Returns the reason when this call disabled semantic memory.
        """
        missing = self.semantic_memory.auto_disable_when_incomplete()
        if missing:
            return "missing required fields: " + ", ".join(missing)
        was_enabled = self.semantic_memory.enabled
        self._maybe_disable_semantic_memory()
        if was_enabled and not self.semantic_memory.enabled:
            return "an OpenAI resource has empty credentials and no base_url"
        return None

    @model_validator(mode="after")
    def _validate_event_memory_retention(self) -> Configuration:
        """Refuse an event memory retention below the floor its remote vector store's request timeout sets."""
        long_term_memory = self.episodic_memory.long_term_memory
        if long_term_memory is None or long_term_memory.vector_store is None:
            return self
        databases = self.resources.databases
        vector_store_conf = databases.qdrant_confs.get(
            long_term_memory.vector_store
        ) or databases.milvus_confs.get(long_term_memory.vector_store)
        if vector_store_conf is None:
            return self
        floor = (
            _RETENTION_FLOOR_TIMEOUT_FACTOR * vector_store_conf.request_timeout_seconds
            + _RETENTION_FLOOR_EXTRA_SECONDS
        )
        if long_term_memory.tombstone_retention_seconds < floor:
            raise ValueError(
                "episodic_memory.long_term_memory.tombstone_retention_seconds "
                f"({long_term_memory.tombstone_retention_seconds}) must be at "
                f"least {_RETENTION_FLOOR_TIMEOUT_FACTOR} x the request_timeout_seconds "
                f"of vector store {long_term_memory.vector_store!r} "
                f"+ {_RETENTION_FLOOR_EXTRA_SECONDS}, {floor}"
            )
        return self

    @model_validator(mode="after")
    def _auto_disable_when_openai_incomplete(self) -> Configuration:
        """Auto-disable memory subsystems when OpenAI configs are empty."""
        self._maybe_disable_semantic_memory()
        self._maybe_disable_episodic_memory()
        return self

    def _maybe_disable_semantic_memory(self) -> None:
        """Disable semantic memory if its OpenAI resources have empty credentials."""
        if not self.semantic_memory.enabled:
            return

        embedder_id = self.semantic_memory.embedding_model
        if (
            embedder_id
            and embedder_id in self.resources.embedders.openai
            and _is_openai_incomplete(self.resources.embedders.openai[embedder_id])
        ):
            logger.warning(
                "Semantic memory auto-disabled: embedding model '%s' has empty "
                "OpenAI credentials and no base_url.",
                embedder_id,
            )
            self.semantic_memory.enabled = False

        lm_id = self.semantic_memory.llm_model
        if not (self.semantic_memory.enabled and lm_id):
            return

        lms = self.resources.language_models
        if lm_id in lms.openai_responses_language_model_confs and _is_openai_incomplete(
            lms.openai_responses_language_model_confs[lm_id]
        ):
            logger.warning(
                "Semantic memory auto-disabled: language model '%s' has empty "
                "OpenAI credentials and no base_url.",
                lm_id,
            )
            self.semantic_memory.enabled = False
        if (
            self.semantic_memory.enabled
            and lm_id in lms.openai_chat_completions_language_model_confs
            and _is_openai_incomplete(
                lms.openai_chat_completions_language_model_confs[lm_id]
            )
        ):
            logger.warning(
                "Semantic memory auto-disabled: language model '%s' has empty "
                "OpenAI credentials and no base_url.",
                lm_id,
            )
            self.semantic_memory.enabled = False

    def _maybe_disable_episodic_memory(self) -> None:
        """Disable episodic memory subsystems if their OpenAI resources have empty credentials."""
        em = self.episodic_memory
        lms = self.resources.language_models

        if (
            em.long_term_memory_enabled is not False
            and em.long_term_memory
            and em.long_term_memory.embedder
        ):
            embedder_id = em.long_term_memory.embedder
            if embedder_id in self.resources.embedders.openai and _is_openai_incomplete(
                self.resources.embedders.openai[embedder_id]
            ):
                logger.warning(
                    "Episodic long-term memory auto-disabled: embedder '%s' has empty "
                    "OpenAI credentials and no base_url.",
                    embedder_id,
                )
                em.long_term_memory_enabled = False

        if (
            em.short_term_memory_enabled is not False
            and em.short_term_memory
            and em.short_term_memory.llm_model
        ):
            lm_id = em.short_term_memory.llm_model
            if (
                lm_id in lms.openai_responses_language_model_confs
                and _is_openai_incomplete(
                    lms.openai_responses_language_model_confs[lm_id]
                )
            ):
                logger.warning(
                    "Episodic short-term memory auto-disabled: language model '%s' has "
                    "empty OpenAI credentials and no base_url.",
                    lm_id,
                )
                em.short_term_memory_enabled = False
            if (
                lm_id in lms.openai_chat_completions_language_model_confs
                and _is_openai_incomplete(
                    lms.openai_chat_completions_language_model_confs[lm_id]
                )
            ):
                logger.warning(
                    "Episodic short-term memory auto-disabled: language model '%s' has "
                    "empty OpenAI credentials and no base_url.",
                    lm_id,
                )
                em.short_term_memory_enabled = False

        if (
            em.long_term_memory_enabled is False
            and em.short_term_memory_enabled is False
        ):
            em.enabled = False

    def check_reranker(self, reranker_name: str) -> None:
        long_term_memory = self.episodic_memory.long_term_memory
        if not reranker_name or not long_term_memory:
            raise DefaultRerankerNotConfiguredError
        if not self.resources.rerankers.contains_reranker(reranker_name):
            raise RerankerNotFoundError(reranker_name)

    @property
    def default_long_term_memory_embedder(self) -> str:
        long_term_memory = self.episodic_memory.long_term_memory
        if not long_term_memory or not long_term_memory.embedder:
            raise DefaultEmbedderNotConfiguredError
        return long_term_memory.embedder

    def check_embedder(self, embedder_name: str) -> None:
        long_term_memory = self.episodic_memory.long_term_memory
        if not embedder_name or not long_term_memory:
            raise DefaultEmbedderNotConfiguredError
        if not self.resources.embedders.contains_embedder(embedder_name):
            raise EmbedderNotFoundError(embedder_name)

    @property
    def default_long_term_memory_reranker(self) -> str:
        long_term_memory = self.episodic_memory.long_term_memory
        if not long_term_memory or not long_term_memory.reranker:
            raise DefaultRerankerNotConfiguredError
        return long_term_memory.reranker

    def check_llm_model(self, llm_model_name: str) -> None:
        if not llm_model_name:
            raise DefaultLLMModelNotConfiguredError
        if not self.resources.language_models.contains_language_model(llm_model_name):
            raise LanguageModelNotFoundError(llm_model_name)

    def required_database_ids(self) -> set[str]:
        """
        Return the ids of the databases a default request on a new project reaches.

        A default request is an add or a search that names no memory types.
        It reaches the session and episode store databases; the stores of the
        deployment's long-term memory backend while episodic memory and
        long-term memory are enabled; event memory's stores whenever the
        deployment configures event memory, because the add creates the
        project, even when it then refuses the request, and creating a
        project creates its event memory partition; and semantic memory's
        storage and config database while semantic memory is enabled. Every replica
        shares these stores, so an outage of one fails such requests on every
        replica alike.

        It reflects the configuration as it stands. MemMachine resolves the
        configuration once, at startup: it turns long-term memory off when it
        lacks an embedder, a declarative reranker, or an event store, and
        names the declarative backend's default graph store. A later change
        through the configuration API is not resolved again, and what was
        built from the old values, such as semantic storage, keeps serving.

        A database listed under `resources.databases` that no memory section
        names is in neither set. A field that a memory section gains to name a
        database or store must be added to this set or to
        `optional_database_ids()`.
        """
        ids = {self.session_manager.database, self.episode_store.database}
        long_term_memory = self.episodic_memory.long_term_memory
        if long_term_memory is not None and self._default_long_term_memory_runs():
            ids.update(
                self._long_term_memory_store_ids(
                    long_term_memory, self._default_long_term_memory_backend()
                )
            )
        event_memory_ids = self.event_memory_ids()
        if event_memory_ids is not None:
            ids.update(
                (
                    event_memory_ids.vector_store,
                    event_memory_ids.segment_store,
                    event_memory_ids.partition_registry,
                )
            )
        semantic_memory = self.semantic_memory
        if semantic_memory.enabled:
            ids.update(self._semantic_storage_ids())
            ids.add(semantic_memory.config_database)
        return {database_id for database_id in ids if database_id}

    def optional_database_ids(self) -> set[str]:
        """
        Return the ids of the databases the memory configuration names that a default request does not reach.

        These are the stores of the long-term memory backend that is not the
        deployment's, which a project that selects it uses; the default
        backend's stores while episodic memory or long-term memory is
        disabled; and semantic memory's storage and config database while
        semantic memory is disabled. Event memory's stores are never among
        them while the deployment configures event memory, since every new
        project then reaches them. Only some requests reach them, so their
        outage fails only those requests. They are still checked and reported;
        deleting a project still uses semantic memory's storage while semantic
        memory is disabled, though not its `config_database`.

        An id that a required store also uses is listed here too when an
        optional store names it; required wins wherever the two are compared.
        """
        ids: set[str | None] = set()
        long_term_memory = self.episodic_memory.long_term_memory
        if long_term_memory is not None:
            default_backend = self._default_long_term_memory_backend()
            other_backend: Literal["declarative", "event"] = (
                "event" if default_backend == "declarative" else "declarative"
            )
            backends = {other_backend}
            if not self._default_long_term_memory_runs():
                backends.add(default_backend)
            if self.event_memory_ids() is not None:
                backends.discard("event")
            for backend in backends:
                ids.update(self._long_term_memory_store_ids(long_term_memory, backend))
        semantic_memory = self.semantic_memory
        if not semantic_memory.enabled:
            ids.update(self._semantic_storage_ids())
            ids.add(semantic_memory.config_database)
        return {database_id for database_id in ids if database_id}

    def event_memory_ids(self) -> EventMemoryIds | None:
        """
        Return the ids every project's event memory uses, or None if the deployment configures no event memory.

        The deployment configures event memory when its long-term memory
        section sets the vector store, segment store, partition registry, and
        embedder.
        """
        deployment = self.episodic_memory.long_term_memory
        if (
            deployment is None
            or deployment.vector_store is None
            or deployment.segment_store is None
            or deployment.partition_registry is None
            or deployment.embedder is None
        ):
            return None
        return EventMemoryIds(
            vector_store=deployment.vector_store,
            segment_store=deployment.segment_store,
            partition_registry=deployment.partition_registry,
            embedder=deployment.embedder,
        )

    def _default_long_term_memory_backend(self) -> Literal["declarative", "event"]:
        """The backend a new project's long-term memory uses: the deployment's, `declarative` when unset."""
        long_term_memory = self.episodic_memory.long_term_memory
        if long_term_memory is None or long_term_memory.backend is None:
            return "declarative"
        return long_term_memory.backend

    def _default_long_term_memory_runs(self) -> bool:
        """
        Whether a new project's requests reach its long-term memory.

        `MemMachine` refuses episodic requests while `episodic_memory.enabled`
        is false or null; a configuration that omits it gets its default,
        true. A new project's merged configuration turns
        long-term memory on unless the deployment sets
        `long_term_memory_enabled` to false.
        """
        episodic_memory = self.episodic_memory
        return bool(episodic_memory.enabled) and (
            episodic_memory.long_term_memory_enabled is not False
        )

    @staticmethod
    def _long_term_memory_store_ids(
        long_term_memory: LongTermMemoryConfPartial,
        backend: Literal["declarative", "event"],
    ) -> set[str | None]:
        """The ids of the stores one long-term memory backend uses."""
        if backend == "declarative":
            return {long_term_memory.vector_graph_store}
        return {
            long_term_memory.vector_store,
            long_term_memory.segment_store,
            long_term_memory.partition_registry,
        }

    def _semantic_storage_ids(self) -> set[str | None]:
        """The ids of semantic memory's storage for its storage backend, when it is set."""
        semantic_memory = self.semantic_memory
        if not semantic_memory.storage_configured():
            return set()
        if semantic_memory.storage_backend == SemanticMemoryStorageBackend.VECTOR_STORE:
            return {semantic_memory.feature_store, semantic_memory.vector_collection}
        return {semantic_memory.database}

    def to_yaml(self) -> str:
        data = {
            "episodic_memory": self.episodic_memory.to_yaml_dict(),
            "retrieval_agent": self.retrieval_agent.to_yaml_dict(),
            "semantic_memory": self.semantic_memory.to_yaml_dict(),
            "logging": self.logging.to_yaml_dict(),
            "prompt": self.prompt.to_yaml_dict(),
            "session_manager": self.session_manager.to_yaml_dict(),
            "resources": self.resources.to_yaml_dict(),
            "episode_store": self.episode_store.to_yaml_dict(),
            "server": self.server.to_yaml_dict(),
        }
        return yaml.safe_dump(data, sort_keys=True)

    @property
    def config_file_path(self) -> str | None:
        """Return the path to the configuration file, if loaded from file."""
        return self._config_file_path

    @property
    def database_directory(self) -> Path:
        """
        The directory that relative SQLite paths resolve against.

        It is the configuration file's directory, or the working directory for
        a configuration not loaded from a file.
        """
        if self._config_file_path is None:
            return Path()
        return Path(self._config_file_path).parent

    def save(self, path: str | None = None) -> None:
        """
        Save the configuration to a YAML file.

        Args:
            path: The file path to save to. If None, saves to the original
                  file path from which the configuration was loaded.

        Raises:
            ValueError: If no path is provided and the configuration was not
                        loaded from a file.

        """
        save_path = path or self._config_file_path
        if save_path is None:
            raise ValueError(
                "No path provided and configuration was not loaded from a file"
            )

        config_path = Path(save_path)
        yaml_content = self.to_yaml()
        config_path.write_text(yaml_content, encoding="utf-8")
        logger.info("Configuration saved to '%s'", save_path)

    @classmethod
    def load_yml_file(cls, config_file: str) -> Configuration:
        """Load configuration from a YAML file path."""
        config_path = Path(config_file)
        logger.info("Loading configuration from '%s'", config_file)
        try:
            yaml_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except FileNotFoundError as err:
            raise FileNotFoundError(f"Config file {config_file} not found") from err
        except yaml.YAMLError as err:
            raise ValueError(f"Config file {config_file} is not valid YAML") from err
        except Exception as err:
            raise RuntimeError(f"Failed to load config file {config_file}") from err

        def config_to_lowercase(data: YamlValue) -> YamlValue:
            """Recursively convert dictionary keys in a nested structure to lowercase."""
            if isinstance(data, dict):
                return {k.lower(): config_to_lowercase(v) for k, v in data.items()}
            if isinstance(data, list):
                return [config_to_lowercase(i) for i in data]
            return data

        yaml_config = config_to_lowercase(yaml_config)

        def is_mapping(val: YamlValue) -> TypeGuard[dict[str, YamlValue]]:
            return isinstance(val, dict)

        if not is_mapping(yaml_config):
            raise TypeError(f"Root of YAML config '{config_path}' must be a mapping")

        mapping_config = cast(dict[str, Any], yaml_config)

        config = Configuration(**mapping_config)
        _warn_unknown_config_fields(yaml_config, config)
        config._config_file_path = config_file
        return config
