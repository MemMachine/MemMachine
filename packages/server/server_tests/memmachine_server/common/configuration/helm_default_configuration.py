from typing import Literal

from memmachine_server.common.configuration import (
    Configuration,
    EpisodeStoreConf,
    EpisodicMemoryConfPartial,
    SemanticMemoryConf,
    SessionManagerConf,
)


def helm_default_configuration(
    backend: Literal["event", "declarative"],
) -> Configuration:
    """
    The memory sections the Helm chart's default configuration writes for a backend.

    Mirrors the memory sections of
    deployments/helm/templates/memmachine-configmaps.yaml; a change to the
    database ids that template writes belongs here too.
    """
    if backend == "event":
        episodic_memory = EpisodicMemoryConfPartial(
            backend="event",
            vector_store="event_vector_store",
            segment_store="db_postgres",
            partition_registry="db_postgres",
        )
    else:
        episodic_memory = EpisodicMemoryConfPartial(
            backend="declarative", vector_graph_store="db_neo4j"
        )
    return Configuration.model_construct(
        session_manager=SessionManagerConf(database="db_postgres"),
        episode_store=EpisodeStoreConf(database="db_postgres"),
        episodic_memory=episodic_memory,
        semantic_memory=SemanticMemoryConf(
            llm_model="default_model",
            embedding_model="default_embedder",
            database="db_postgres",
            config_database="db_postgres",
        ),
    )
