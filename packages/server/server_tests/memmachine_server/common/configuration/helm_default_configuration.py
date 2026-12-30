from memmachine_server.common.configuration import (
    Configuration,
    EpisodeStoreConf,
    EpisodicMemoryConfPartial,
    SemanticMemoryConf,
    SessionManagerConf,
)
from memmachine_server.common.configuration.episodic_config import (
    LongTermMemoryConfPartial,
)


def helm_default_configuration() -> Configuration:
    """
    The memory sections the Helm chart's default configuration writes.

    Mirrors the memory sections of
    deployments/helm/templates/memmachine-configmaps.yaml; a change to the
    database ids that template writes belongs here too.
    """
    return Configuration.model_construct(
        session_manager=SessionManagerConf(database="db_postgres"),
        episode_store=EpisodeStoreConf(database="db_postgres"),
        episodic_memory=EpisodicMemoryConfPartial(
            long_term_memory=LongTermMemoryConfPartial(
                backend="event",
                vector_store="event_vector_store",
                segment_store="db_postgres",
                partition_registry="db_postgres",
            )
        ),
        semantic_memory=SemanticMemoryConf(
            llm_model="default_model",
            embedding_model="default_embedder",
            database="db_postgres",
            config_database="db_postgres",
        ),
    )
