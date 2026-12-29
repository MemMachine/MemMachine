import logging
import re
import types
import typing
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml
from pydantic import BaseModel, SecretStr, ValidationError
from pydantic.fields import FieldInfo

from memmachine_server.common.configuration import (
    Configuration,
    EpisodeStoreConf,
    EpisodicMemoryConfPartial,
    SemanticMemoryConf,
    SemanticMemoryStorageBackend,
    SessionManagerConf,
)
from memmachine_server.common.configuration.episodic_config import (
    DeclarativeLongTermMemoryConf,
    EpisodicMemoryConf,
    EventLongTermMemoryConf,
    LongTermMemoryConfPartial,
    PassthroughSegmenterConf,
    ShortTermMemoryConfPartial,
    WholeTextDeriverConf,
)
from memmachine_server.common.configuration.log_conf import LogLevel
from server_tests.memmachine_server.common.configuration.helm_default_configuration import (
    helm_default_configuration,
)

logger = logging.getLogger(__name__)


@pytest.fixture
def long_term_memory_conf() -> LongTermMemoryConfPartial:
    return LongTermMemoryConfPartial(
        embedder="embedder_v1",
        reranker="reranker_v1",
        vector_graph_store="store_v1",
    )


def test_update_long_term_memory_conf(long_term_memory_conf: LongTermMemoryConfPartial):
    specific = LongTermMemoryConfPartial(
        session_id="session_123",
        embedder="embedder_v2",
    )

    updated = specific.merge(long_term_memory_conf)
    assert isinstance(updated, DeclarativeLongTermMemoryConf)
    assert updated.session_id == "session_123"
    assert updated.embedder == "embedder_v2"
    assert updated.reranker == "reranker_v1"
    assert updated.vector_graph_store == "store_v1"


@pytest.fixture
def short_term_memory_conf() -> ShortTermMemoryConfPartial:
    return ShortTermMemoryConfPartial(
        llm_model="model_v1",
        message_capacity=12345,
        summary_prompt_user="Summarize the following:",
        summary_prompt_system="You are a helpful assistant.",
    )


def test_update_session_memory_conf(short_term_memory_conf: ShortTermMemoryConfPartial):
    specific = ShortTermMemoryConfPartial(
        session_key="session_123",
        message_capacity=3000,
    )

    updated = specific.merge(short_term_memory_conf)
    assert updated.session_key == "session_123"
    assert updated.llm_model == "model_v1"
    assert updated.message_capacity == 3000


def test_update_episodic_memory_conf(
    long_term_memory_conf: LongTermMemoryConfPartial,
    short_term_memory_conf: ShortTermMemoryConfPartial,
):
    base = EpisodicMemoryConfPartial(
        short_term_memory=short_term_memory_conf,
        long_term_memory=long_term_memory_conf,
        metrics_factory_id="metrics_factory_id",
    )
    specific = EpisodicMemoryConfPartial(
        session_key="session_123",
        long_term_memory=LongTermMemoryConfPartial(embedder="embedder_v2"),
    )

    updated = specific.merge(base)
    assert isinstance(updated.long_term_memory, DeclarativeLongTermMemoryConf)
    assert updated.short_term_memory is not None
    assert updated.long_term_memory.embedder == "embedder_v2"
    assert updated.long_term_memory.reranker == "reranker_v1"
    assert updated.short_term_memory is not None
    assert updated.short_term_memory.session_key == "session_123"
    assert updated.short_term_memory.message_capacity == 12345


def find_config_file(filename: str, start_path: Path | None = None) -> Path:
    """Search parent directories for `sample_configs/filename`."""
    if start_path is None:
        start_path = Path(__file__).resolve()

    current = start_path.parent

    while current != current.parent:  # until we reach root
        candidate = current / "sample_configs" / filename
        if candidate.is_file():
            return candidate
        current = current.parent

    raise FileNotFoundError(
        f"Could not find '{filename}' in any parent 'sample_configs' folder.",
    )


def test_episode_count_cache_is_disabled_by_default():
    assert EpisodeStoreConf().with_count_cache is False


def test_episode_count_cache_can_be_enabled_explicitly():
    assert EpisodeStoreConf(with_count_cache=True).with_count_cache is True


def test_load_sample_cpu_config():
    config_path = find_config_file("episodic_memory_config.cpu.sample")
    conf = Configuration.load_yml_file(str(config_path))
    resources_conf = conf.resources
    assert conf.logging.level == LogLevel.INFO
    assert conf.session_manager.database == "profile_storage"
    assert (
        len(resources_conf.language_models.openai_chat_completions_language_model_confs)
        > 0
    )
    assert (
        resources_conf.language_models.openai_chat_completions_language_model_confs[
            "ollama_model"
        ].model
        == "llama3"
    )
    postgres_conf = resources_conf.databases.relational_db_confs["profile_storage"]
    assert postgres_conf.password == SecretStr("<YOUR_PASSWORD_HERE>")
    assert conf.semantic_memory.database == "profile_storage"
    embedder_conf = resources_conf.embedders.openai["openai_embedder"]
    assert embedder_conf.api_key == SecretStr("<YOUR_API_KEY>")
    reranker_conf = resources_conf.rerankers.amazon_bedrock["aws_reranker_id"]
    assert reranker_conf.aws_access_key_id == SecretStr("<AWS_ACCESS_KEY_ID>")
    assert isinstance(conf.prompt.episode_summary_user_prompt, str)
    assert len(conf.prompt.episode_summary_user_prompt) > 0
    assert "concise" in conf.prompt.episode_summary_system_prompt


def test_load_sample_gpu_config():
    config_path = find_config_file("episodic_memory_config.gpu.sample")
    conf = Configuration.load_yml_file(str(config_path))
    assert conf.logging.level == LogLevel.INFO


def test_serialize_and_deserialize_configuration():
    config_path = find_config_file("episodic_memory_config.gpu.sample")
    conf = Configuration.load_yml_file(str(config_path))
    yaml_str = conf.to_yaml()
    logger.debug("configuration yaml string:\n%s", yaml_str)
    data = yaml.safe_load(yaml_str)
    conf_cp = Configuration(**data)
    # Compare YAML output since _config_file_path differs (set vs None)
    assert conf_cp.to_yaml() == yaml_str


def test_load_yml_file_sets_config_file_path():
    """Test that load_yml_file stores the file path in the configuration."""
    config_path = find_config_file("episodic_memory_config.gpu.sample")
    conf = Configuration.load_yml_file(str(config_path))
    assert conf.config_file_path == str(config_path)


def test_config_file_path_none_when_not_loaded_from_file():
    """Test that config_file_path is None when configuration is created directly."""
    config_path = find_config_file("episodic_memory_config.gpu.sample")
    conf = Configuration.load_yml_file(str(config_path))
    # Create a new configuration from the same data (not from file)
    yaml_str = conf.to_yaml()
    data = yaml.safe_load(yaml_str)
    conf_direct = Configuration(**data)
    assert conf_direct.config_file_path is None


def test_database_directory_is_the_config_file_directory():
    config_path = find_config_file("episodic_memory_config.gpu.sample")
    conf = Configuration.load_yml_file(str(config_path))
    assert conf.database_directory == config_path.parent


def test_database_directory_is_the_working_directory_without_a_file():
    config_path = find_config_file("episodic_memory_config.gpu.sample")
    data = yaml.safe_load(Configuration.load_yml_file(str(config_path)).to_yaml())
    conf_direct = Configuration(**data)
    assert conf_direct.database_directory.resolve() == Path.cwd()


def test_save_configuration_to_file(tmp_path):
    """Test that save() writes configuration to a file."""
    config_path = find_config_file("episodic_memory_config.gpu.sample")
    conf = Configuration.load_yml_file(str(config_path))

    # Save to a new file
    save_path = tmp_path / "saved_config.yml"
    conf.save(str(save_path))

    # Verify file was created and can be loaded
    assert save_path.exists()
    loaded_conf = Configuration.load_yml_file(str(save_path))
    # Compare YAML output since _config_file_path differs between instances
    assert loaded_conf.to_yaml() == conf.to_yaml()


def test_save_configuration_to_original_path(tmp_path):
    """Test that save() writes to original path when no path is provided."""
    # First, create a config file in tmp_path
    config_path = find_config_file("episodic_memory_config.gpu.sample")
    original_conf = Configuration.load_yml_file(str(config_path))

    temp_config_path = tmp_path / "test_config.yml"
    temp_config_path.write_text(original_conf.to_yaml(), encoding="utf-8")

    # Load from temp path
    conf = Configuration.load_yml_file(str(temp_config_path))
    assert conf.config_file_path == str(temp_config_path)

    # Modify something (just to ensure save works)
    conf.server.port = 9999

    # Save without providing path (should use original path)
    conf.save()

    # Reload and verify
    reloaded = Configuration.load_yml_file(str(temp_config_path))
    assert reloaded.server.port == 9999


def test_save_raises_error_when_no_path():
    """Test that save() raises ValueError when no path is available."""
    config_path = find_config_file("episodic_memory_config.gpu.sample")
    conf = Configuration.load_yml_file(str(config_path))

    # Create a new configuration without file path
    yaml_str = conf.to_yaml()
    data = yaml.safe_load(yaml_str)
    conf_no_path = Configuration(**data)

    with pytest.raises(ValueError, match="No path provided"):
        conf_no_path.save()


# --- Backwards-compat: long-term-memory backend discriminator ---


def _ltm_minimal_short_term_block() -> dict:
    return {
        "session_key": "s",
        "llm_model": "m",
        "summary_prompt_system": "x",
        "summary_prompt_user": "y",
    }


def test_old_param_data_without_backend_loads_as_declarative():
    """Old persisted session param_data (no `backend`) round-trips as declarative.

    Reproduces the historical session_data_manager_sql_impl.py:306 path:
    `EpisodicMemoryConf(**session.param_data)` for a row written before the
    backend discriminator existed.
    """
    old_param_data = {
        "session_key": "old_session",
        "long_term_memory": {
            "session_id": "old_session",
            "embedder": "openai_embedder",
            "reranker": "my_reranker_id",
            "vector_graph_store": "my_storage_id",
        },
        "short_term_memory": _ltm_minimal_short_term_block(),
        "long_term_memory_enabled": True,
        "short_term_memory_enabled": True,
        "enabled": True,
    }

    conf = EpisodicMemoryConf.model_validate(old_param_data)
    assert isinstance(conf.long_term_memory, DeclarativeLongTermMemoryConf)
    assert conf.long_term_memory.backend == "declarative"
    assert conf.long_term_memory.embedder == "openai_embedder"
    assert conf.long_term_memory.vector_graph_store == "my_storage_id"


def test_episodic_memory_conf_with_explicit_event_backend_loads_as_event():
    """A saved event session loads without the stores and embedder it once recorded."""
    data = {
        "session_key": "s",
        "long_term_memory": {
            "backend": "event",
            "session_id": "s",
            "vector_store": "vstore",
            "segment_store": "pg_engine",
            "embedder": "openai_embedder",
        },
        "short_term_memory": _ltm_minimal_short_term_block(),
    }

    conf = EpisodicMemoryConf.model_validate(data)
    assert isinstance(conf.long_term_memory, EventLongTermMemoryConf)
    assert not {"vector_store", "segment_store", "embedder"} & set(
        conf.long_term_memory.model_dump()
    )
    # Default sub-configs.
    assert isinstance(conf.long_term_memory.segmenter, PassthroughSegmenterConf)
    assert isinstance(conf.long_term_memory.deriver, WholeTextDeriverConf)
    # Reranker is optional on the event backend.
    assert conf.long_term_memory.reranker is None


def test_episodic_memory_conf_with_explicit_declarative_backend_loads_as_declarative():
    data = {
        "session_key": "s",
        "long_term_memory": {
            "backend": "declarative",
            "session_id": "s",
            "vector_graph_store": "g",
            "embedder": "e",
            "reranker": "r",
        },
        "short_term_memory": _ltm_minimal_short_term_block(),
    }

    conf = EpisodicMemoryConf.model_validate(data)
    assert isinstance(conf.long_term_memory, DeclarativeLongTermMemoryConf)
    assert conf.long_term_memory.vector_graph_store == "g"


def test_partial_merge_with_no_backend_resolves_to_declarative():
    """LongTermMemoryConfPartial.merge() defaults missing backend to declarative."""
    base = LongTermMemoryConfPartial(
        session_id="s",
        embedder="e",
        reranker="r",
        vector_graph_store="g",
    )
    override = LongTermMemoryConfPartial(embedder="e2")

    merged = override.merge(base)
    assert isinstance(merged, DeclarativeLongTermMemoryConf)
    assert merged.embedder == "e2"
    assert merged.reranker == "r"
    assert merged.vector_graph_store == "g"


def test_partial_merge_with_event_backend_resolves_to_event():
    base = LongTermMemoryConfPartial(
        backend="event",
        session_id="s",
        embedder="e",
        vector_store="v",
        segment_store="seg",
    )
    override = LongTermMemoryConfPartial()

    merged = override.merge(base)
    assert isinstance(merged, EventLongTermMemoryConf)
    assert merged.session_id == "s"
    assert merged.reranker is None


def test_partial_merge_explicit_declarative_backend():
    base = LongTermMemoryConfPartial(
        backend="declarative",
        session_id="s",
        embedder="e",
        reranker="r",
        vector_graph_store="g",
    )
    merged = LongTermMemoryConfPartial().merge(base)
    assert isinstance(merged, DeclarativeLongTermMemoryConf)


def test_partial_merge_primary_backend_wins_over_fallback():
    """Primary backend takes precedence over fallback."""
    primary = LongTermMemoryConfPartial(
        backend="event",
        session_id="s",
        embedder="e",
        vector_store="v",
        segment_store="seg",
    )
    fallback = LongTermMemoryConfPartial(
        backend="declarative",
        session_id="s",
        embedder="e",
        reranker="r",
        vector_graph_store="g",
    )
    merged = primary.merge(fallback)
    assert isinstance(merged, EventLongTermMemoryConf)


def test_existing_sample_yaml_loads_as_declarative_via_full_configuration():
    """Existing sample YAMLs (no `backend` field) load through Configuration."""
    config_path = find_config_file("episodic_memory_config.cpu.sample")
    conf = Configuration.load_yml_file(str(config_path))
    assert conf.episodic_memory.long_term_memory is not None
    # Configuration.episodic_memory is the partial; backend stays None on load.
    assert conf.episodic_memory.long_term_memory.backend is None
    # ...and merging the LTM partial alone resolves to declarative.
    ltm_merged = LongTermMemoryConfPartial(session_id="test_session").merge(
        conf.episodic_memory.long_term_memory
    )
    assert isinstance(ltm_merged, DeclarativeLongTermMemoryConf)
    assert ltm_merged.embedder == "openai_embedder"
    assert ltm_merged.vector_graph_store == "my_storage_id"


def _sample_config_data() -> dict:
    config_path = find_config_file("episodic_memory_config.cpu.sample")
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def test_load_yaml_warns_for_unknown_fields_with_their_paths(tmp_path, caplog):
    data = _sample_config_data()
    data["semantic_memroy"] = {"enabled": False}
    data["resources"]["databasez"] = {}
    data["episodic_memory"]["long_term_memory"]["rerankr"] = "rr"
    data["episodic_memory"]["short_term_memory"]["message_capcity"] = 20
    data["resources"]["rerankers"]["rr"] = {
        "provider": "cohere",
        "config": {"cohere_key": "unused", "modle": "rerank-v3.5"},
        "base_url": "http://localhost:8000",
    }
    path = tmp_path / "typos.yml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        conf = Configuration.load_yml_file(str(path))

    paths = {
        "semantic_memroy",
        "resources.databasez",
        "episodic_memory.long_term_memory.rerankr",
        "episodic_memory.short_term_memory.message_capcity",
        "resources.rerankers.rr.config.modle",
        "resources.rerankers.rr.base_url",
    }
    assert set(caplog.messages) == {
        f"Unknown configuration field '{field_path}' is ignored" for field_path in paths
    }
    assert conf.resources.rerankers.cohere["rr"].model == "rerank-english-v3.0"
    assert conf.resources.rerankers.cohere["rr"].base_url is None


@pytest.mark.parametrize(
    ("resource_type", "provider", "config"),
    [
        ("databases", "sqlite", {"path": "memmachine.db"}),
        ("embedders", "openai", {"api_key": "unused"}),
        ("language_models", "openai-responses", {"api_key": "unused"}),
        ("rerankers", "cohere", {"cohere_key": "unused"}),
    ],
)
def test_load_yaml_reports_unknown_keys_in_every_resource_type(
    tmp_path, caplog, resource_type, provider, config
):
    data = _sample_config_data()
    data["resources"][resource_type]["custom_resource"] = {
        "provider": provider,
        "config": {**config, "unknown_setting": "private-value", "empty_typo": None},
        "misplaced_setting": "private-wrapper-value",
    }
    path = tmp_path / "resources.yml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        Configuration.load_yml_file(str(path))

    prefix = f"resources.{resource_type}.custom_resource"
    assert set(caplog.messages) == {
        f"Unknown configuration field '{prefix}.{suffix}' is ignored"
        for suffix in (
            "config.unknown_setting",
            "config.empty_typo",
            "misplaced_setting",
        )
    }
    assert "private-value" not in caplog.text
    assert "private-wrapper-value" not in caplog.text


def test_load_yaml_checks_nested_models_and_keeps_free_form_maps(tmp_path, caplog):
    data = _sample_config_data()
    long_term = data["episodic_memory"]["long_term_memory"]
    long_term["segmenter"] = {"type": "text", "max_chunk_lenght": 123}
    data["resources"]["language_models"]["bedrock"] = {
        "provider": "amazon-bedrock",
        "config": {
            "region": "us-east-1",
            "inference_config": {"max_tokens": 12, "toknes": 13},
            "additional_model_request_fields": {"arbitrary": {"nested": [1, 2]}},
        },
    }
    data["resources"]["rerankers"]["cohere_custom"] = {
        "provider": "cohere",
        "config": {
            "cohere_key": "unused",
            "additional_body_parameters": {"custom": {"unknown": True}},
        },
    }
    path = tmp_path / "nested.yml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        conf = Configuration.load_yml_file(str(path))

    assert set(caplog.messages) == {
        "Unknown configuration field 'episodic_memory.long_term_memory.segmenter.max_chunk_lenght' is ignored",
        "Unknown configuration field 'resources.language_models.bedrock.config.inference_config.toknes' is ignored",
    }
    bedrock = conf.resources.language_models.amazon_bedrock_language_model_confs[
        "bedrock"
    ]
    assert bedrock.additional_model_request_fields == {"arbitrary": {"nested": [1, 2]}}
    assert conf.resources.rerankers.cohere[
        "cohere_custom"
    ].additional_body_parameters == {"custom": {"unknown": True}}


def test_load_valid_yaml_has_no_unknown_field_warnings(caplog):
    path = find_config_file("episodic_memory_config.cpu.sample")

    with caplog.at_level(logging.WARNING):
        Configuration.load_yml_file(str(path))

    assert caplog.messages == []


def test_configuration_loads_without_semantic_memory_section():
    data = _sample_config_data()
    data.pop("semantic_memory")

    conf = Configuration(**data)

    assert conf.semantic_memory.enabled is False
    assert conf.semantic_memory.config_database is None


def test_configuration_semantic_memory_disabled_with_enabled_false_alone():
    data = _sample_config_data()
    data["semantic_memory"] = {"enabled": False}

    conf = Configuration(**data)

    assert conf.semantic_memory.enabled is False


@pytest.mark.parametrize("section", [None, {}])
def test_configuration_empty_semantic_section_is_disabled(section, caplog):
    """A null or empty section is disabled silently, like an omitted one."""
    data = _sample_config_data()
    data["semantic_memory"] = section

    with caplog.at_level(logging.WARNING):
        conf = Configuration(**data)

    assert conf.semantic_memory.enabled is False
    assert "auto-disabled" not in caplog.text


def test_disabled_semantic_memory_round_trips_through_yaml():
    """A complete-but-disabled section keeps enabled: false across save + reload."""
    data = _sample_config_data()
    data["semantic_memory"]["enabled"] = False
    conf = Configuration(**data)

    dumped = yaml.safe_load(conf.to_yaml())
    conf_cp = Configuration(**dumped)

    assert dumped["semantic_memory"]["enabled"] is False
    assert dumped["semantic_memory"]["config_database"] == "profile_storage"
    assert conf_cp.semantic_memory.enabled is False


def test_bare_disabled_semantic_memory_round_trips_through_yaml():
    """The minimal {enabled: false} section survives the serializer's empty-value drop."""
    data = _sample_config_data()
    data["semantic_memory"] = {"enabled": False}
    conf = Configuration(**data)

    dumped = yaml.safe_load(conf.to_yaml())
    conf_cp = Configuration(**dumped)

    assert dumped["semantic_memory"]["enabled"] is False
    assert "config_database" not in dumped["semantic_memory"]
    assert conf_cp.semantic_memory.enabled is False


def test_empty_openai_key_disables_semantic_memory_but_keeps_its_storage():
    data = _sample_config_data()
    embedder = data["resources"]["embedders"]["openai_embedder"]["config"]
    embedder["api_key"] = ""
    embedder.pop("base_url")

    conf = Configuration(**data)

    assert conf.semantic_memory.enabled is False
    assert conf.semantic_memory.storage_configured() is True


@pytest.mark.parametrize("tombstone_retention_seconds", [0, 1.5])
def test_a_tombstone_retention_that_is_not_a_positive_whole_number_of_seconds_is_refused(
    tombstone_retention_seconds: float,
):
    with pytest.raises(ValidationError, match="tombstone_retention_seconds"):
        LongTermMemoryConfPartial.model_validate(
            {"tombstone_retention_seconds": tombstone_retention_seconds}
        )


@pytest.mark.parametrize("provider", ["qdrant", "milvus"])
@pytest.mark.parametrize("request_timeout_seconds", [30, 90])
@pytest.mark.parametrize("accepted", [True, False], ids=["at_floor", "below_floor"])
def test_event_memory_retention_has_a_floor_set_by_its_remote_vector_stores_timeout(
    provider: str, request_timeout_seconds: int, accepted: bool
):
    """The floor is 10 x the request timeout + 300 seconds."""
    floor = 10 * request_timeout_seconds + 300
    data = _event_memory_config_data(
        {
            "provider": provider,
            "config": {"request_timeout_seconds": request_timeout_seconds},
        },
        floor if accepted else floor - 1,
    )

    if accepted:
        Configuration(**data)
    else:
        with pytest.raises(ValueError, match="tombstone_retention_seconds"):
            Configuration(**data)


def test_event_memory_retention_below_the_remote_floor_is_accepted_on_a_sqlite_vector_store():
    """A SQLite vector store sets no floor."""
    data = _event_memory_config_data(
        {"provider": "sqlite_vector_store", "config": {"path": "event_vectors.db"}}, 1
    )

    conf = Configuration(**data)

    assert conf.episodic_memory.long_term_memory is not None
    assert conf.episodic_memory.long_term_memory.tombstone_retention_seconds == 1


def _event_memory_config_data(
    vector_store: dict, tombstone_retention_seconds: int
) -> dict:
    """The sample configuration with event memory on `vector_store`, keeping deleted partitions for `tombstone_retention_seconds`."""
    data = _sample_config_data()
    data["resources"]["databases"]["event_vector_store"] = vector_store
    data["episodic_memory"]["long_term_memory"] = {
        "backend": "event",
        "embedder": "openai_embedder",
        "vector_store": "event_vector_store",
        "segment_store": "profile_storage",
        "partition_registry": "profile_storage",
        "tombstone_retention_seconds": tombstone_retention_seconds,
    }
    return data


def _named_database_ids(configuration: Configuration) -> set[str]:
    """Every database the configuration's memory sections name, required or optional."""
    return configuration.required_database_ids() | configuration.optional_database_ids()


def test_an_event_deployment_references_its_vector_store_and_no_graph_store():
    assert _named_database_ids(helm_default_configuration("event")) == {
        "db_postgres",
        "event_vector_store",
    }


def test_a_declarative_deployment_references_its_graph_store_and_no_vector_store():
    assert _named_database_ids(helm_default_configuration("declarative")) == {
        "db_postgres",
        "db_neo4j",
    }


def test_disabled_semantic_memory_still_references_its_storage():
    configuration = Configuration.model_construct(
        session_manager=SessionManagerConf(),
        episode_store=EpisodeStoreConf(),
        episodic_memory=EpisodicMemoryConfPartial(),
        semantic_memory=SemanticMemoryConf(
            enabled=False, database="db_semantic", config_database="db_config"
        ),
    )

    assert _named_database_ids(configuration) == {"db_semantic", "db_config"}


def test_disabled_long_term_memory_still_references_its_stores():
    configuration = Configuration.model_construct(
        session_manager=SessionManagerConf(),
        episode_store=EpisodeStoreConf(),
        episodic_memory=EpisodicMemoryConfPartial(
            enabled=False,
            long_term_memory_enabled=False,
            long_term_memory=LongTermMemoryConfPartial(
                backend="event",
                vector_store="db_vectors",
                segment_store="db_segments",
                partition_registry="db_registry",
            ),
        ),
        semantic_memory=SemanticMemoryConf(enabled=False),
    )

    assert _named_database_ids(configuration) == {
        "db_vectors",
        "db_segments",
        "db_registry",
    }


def test_vector_store_semantic_storage_references_its_feature_store_and_collection():
    configuration = Configuration.model_construct(
        session_manager=SessionManagerConf(),
        episode_store=EpisodeStoreConf(),
        episodic_memory=EpisodicMemoryConfPartial(),
        semantic_memory=SemanticMemoryConf(
            storage_backend=SemanticMemoryStorageBackend.VECTOR_STORE,
            database="db_unused",
            feature_store="db_features",
            vector_collection="db_vectors",
        ),
    )

    assert _named_database_ids(configuration) == {"db_features", "db_vectors"}


# A string field whose description says it names a database, a store, or a
# registry holds the id of an entry under `resources.databases`.
_NAMES_A_DATABASE = re.compile("database|store|registry", re.IGNORECASE)


def _is_string_field(field: FieldInfo) -> bool:
    annotation = field.annotation
    if annotation is str:
        return True
    return typing.get_origin(annotation) in (typing.Union, types.UnionType) and (
        str in typing.get_args(annotation)
    )


def _set_every_database_id(model: BaseModel, path: str, paths: set[str]) -> None:
    """Set each database id field under `model` to its own path, collecting the paths."""
    for name, field in type(model).model_fields.items():
        # `resources` lists the configured databases; it is where ids point.
        if not path and name == "resources":
            continue
        field_path = f"{path}.{name}" if path else name
        value = getattr(model, name, None)
        if isinstance(value, BaseModel):
            _set_every_database_id(value, field_path, paths)
        elif _is_string_field(field) and _NAMES_A_DATABASE.search(
            field.description or ""
        ):
            setattr(model, name, field_path)
            paths.add(field_path)


def test_every_database_id_field_of_the_configuration_is_required_or_optional():
    configuration = Configuration.model_construct(
        session_manager=SessionManagerConf(),
        episode_store=EpisodeStoreConf(),
        episodic_memory=EpisodicMemoryConfPartial(
            long_term_memory=LongTermMemoryConfPartial(),
            short_term_memory=ShortTermMemoryConfPartial(),
        ),
        semantic_memory=SemanticMemoryConf(),
    )
    paths: set[str] = set()
    _set_every_database_id(configuration, "", paths)
    long_term_memory = configuration.episodic_memory.long_term_memory
    assert long_term_memory is not None

    # Each semantic storage backend uses its own fields, and the sets differ
    # by long-term memory backend and by which sections are enabled, so every
    # combination is asked in turn.
    named: set[str] = set()
    for storage_backend in SemanticMemoryStorageBackend:
        for backend in ("declarative", "event"):
            for semantic_enabled in (True, False):
                configuration.semantic_memory.storage_backend = storage_backend
                configuration.semantic_memory.enabled = semantic_enabled
                long_term_memory.backend = backend
                required = configuration.required_database_ids()
                optional = configuration.optional_database_ids()
                named |= required | optional

    assert {
        "session_manager.database",
        "episode_store.database",
        "episodic_memory.long_term_memory.vector_store",
        "semantic_memory.config_database",
    } <= paths
    assert paths - named == set()


def _configuration(
    *,
    episodic_memory: EpisodicMemoryConfPartial | None = None,
    semantic_memory: SemanticMemoryConf | None = None,
) -> Configuration:
    return Configuration.model_construct(
        session_manager=SessionManagerConf(database="db_sessions"),
        episode_store=EpisodeStoreConf(database="db_episodes"),
        episodic_memory=episodic_memory or EpisodicMemoryConfPartial(),
        semantic_memory=semantic_memory or SemanticMemoryConf(enabled=False),
    )


def _both_backends(
    backend: Literal["declarative", "event"] | None,
    embedder: str | None = None,
) -> LongTermMemoryConfPartial:
    """A long-term memory section that names both backends' stores; without an embedder, the deployment configures no event memory."""
    return LongTermMemoryConfPartial(
        backend=backend,
        embedder=embedder,
        vector_graph_store="db_graph",
        vector_store="db_vectors",
        segment_store="db_segments",
        partition_registry="db_registry",
    )


_EVENT_STORES = {"db_vectors", "db_segments", "db_registry"}


def _enabled_semantic_memory(**storage: Any) -> SemanticMemoryConf:
    return SemanticMemoryConf(
        llm_model="model",
        embedding_model="embedder",
        config_database="db_semantic_config",
        **storage,
    )


def test_the_helm_defaults_require_every_store_they_name():
    for backend, backend_store in (
        ("event", "event_vector_store"),
        ("declarative", "db_neo4j"),
    ):
        configuration = helm_default_configuration(backend)
        assert configuration.required_database_ids() == {"db_postgres", backend_store}
        assert configuration.optional_database_ids() == set()


@pytest.mark.parametrize(
    ("backend", "required_stores", "optional_stores"),
    [
        ("event", _EVENT_STORES, {"db_graph"}),
        ("declarative", {"db_graph"}, _EVENT_STORES),
        # An unset backend is declarative, as a new project's merge resolves it.
        (None, {"db_graph"}, _EVENT_STORES),
    ],
)
def test_only_the_default_backends_stores_are_required(
    backend, required_stores, optional_stores
):
    configuration = _configuration(
        episodic_memory=EpisodicMemoryConfPartial(
            long_term_memory=_both_backends(backend)
        )
    )

    assert configuration.required_database_ids() == {
        "db_sessions",
        "db_episodes",
        *required_stores,
    }
    assert configuration.optional_database_ids() == optional_stores


@pytest.mark.parametrize(
    ("enabled", "long_term_memory_enabled"),
    [(False, None), (None, None), (True, False)],
)
def test_long_term_stores_are_optional_while_episodic_or_long_term_memory_is_off(
    enabled, long_term_memory_enabled
):
    configuration = _configuration(
        episodic_memory=EpisodicMemoryConfPartial(
            enabled=enabled,
            long_term_memory_enabled=long_term_memory_enabled,
            long_term_memory=_both_backends("event"),
        )
    )

    assert configuration.required_database_ids() == {"db_sessions", "db_episodes"}
    assert configuration.optional_database_ids() == {"db_graph", *_EVENT_STORES}


@pytest.mark.parametrize(
    ("backend", "enabled", "long_term_memory_enabled", "backend_stores"),
    [
        ("event", True, None, _EVENT_STORES),
        ("declarative", True, None, {"db_graph"}),
        ("declarative", True, False, set()),
        ("event", True, False, set()),
        ("event", False, None, set()),
        ("event", None, None, set()),
    ],
)
def test_event_stores_are_required_whenever_the_deployment_configures_event_memory(
    backend, enabled, long_term_memory_enabled, backend_stores
):
    """A default add creates the project, even one it refuses, and creating a project creates its event memory partition."""
    configuration = _configuration(
        episodic_memory=EpisodicMemoryConfPartial(
            enabled=enabled,
            long_term_memory_enabled=long_term_memory_enabled,
            long_term_memory=_both_backends(backend, embedder="embedder"),
        )
    )

    required = {"db_sessions", "db_episodes", *_EVENT_STORES, *backend_stores}
    assert configuration.required_database_ids() == required
    assert configuration.optional_database_ids() == {"db_graph"} - required


def test_unset_long_term_memory_enabled_counts_as_on():
    configuration = _configuration(
        episodic_memory=EpisodicMemoryConfPartial(
            long_term_memory_enabled=None, long_term_memory=_both_backends("event")
        )
    )

    assert configuration.required_database_ids() >= _EVENT_STORES


@pytest.mark.parametrize(
    ("storage", "storage_ids"),
    [
        ({"database": "db_semantic"}, {"db_semantic"}),
        (
            {
                "storage_backend": SemanticMemoryStorageBackend.VECTOR_STORE,
                "database": "db_unused",
                "feature_store": "db_features",
                "vector_collection": "db_collection",
            },
            {"db_features", "db_collection"},
        ),
    ],
)
def test_semantic_storage_is_required_only_while_semantic_memory_is_enabled(
    storage, storage_ids
):
    semantic_memory = _enabled_semantic_memory(**storage)
    assert semantic_memory.enabled
    enabled = _configuration(semantic_memory=semantic_memory)

    assert enabled.required_database_ids() == {
        "db_sessions",
        "db_episodes",
        "db_semantic_config",
        *storage_ids,
    }
    assert enabled.optional_database_ids() == set()

    disabled = _configuration(
        semantic_memory=_enabled_semantic_memory(**storage).model_copy(
            update={"enabled": False}
        )
    )

    assert disabled.required_database_ids() == {"db_sessions", "db_episodes"}
    assert disabled.optional_database_ids() == {"db_semantic_config", *storage_ids}


def test_an_id_shared_by_a_required_and_an_optional_store_is_in_both_sets():
    configuration = _configuration(
        semantic_memory=_enabled_semantic_memory(database="db_sessions").model_copy(
            update={"enabled": False}
        )
    )

    assert "db_sessions" in configuration.required_database_ids()
    assert "db_sessions" in configuration.optional_database_ids()
