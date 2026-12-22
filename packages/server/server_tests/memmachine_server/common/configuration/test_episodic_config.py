from typing import Any

import pytest
import yaml

from memmachine_server.common.configuration.episodic_config import (
    EpisodicMemoryConfPartial,
)


@pytest.fixture
def episodic_memory_conf() -> dict[str, Any]:
    return {
        "long_term_memory": {
            "embedder": "my_embedder",
            "reranker": "my_reranker",
            "vector_store": "my_qdrant",
            "segment_store": "my_postgres",
            "partition_registry": "my_postgres",
        },
    }


def test_episodic_config_to_yaml(episodic_memory_conf):
    conf = EpisodicMemoryConfPartial(**episodic_memory_conf)
    yaml_str = conf.to_yaml()
    conf_cp = EpisodicMemoryConfPartial(**yaml.safe_load(yaml_str))
    assert conf_cp == conf
    assert conf_cp.long_term_memory == conf.long_term_memory
