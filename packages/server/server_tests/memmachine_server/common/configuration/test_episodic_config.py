from typing import Any

import pytest
import yaml

from memmachine_server.common.configuration.episodic_config import (
    EpisodicMemoryConfPartial,
)


@pytest.fixture
def episodic_memory_conf() -> dict[str, Any]:
    return {
        "embedder": "my_embedder",
        "reranker": "my_reranker",
        "vector_graph_store": "my_neo4j",
    }


def test_episodic_config_to_yaml(episodic_memory_conf):
    conf = EpisodicMemoryConfPartial(**episodic_memory_conf)
    yaml_str = conf.to_yaml()
    conf_cp = EpisodicMemoryConfPartial(**yaml.safe_load(yaml_str))
    assert conf_cp == conf
    assert conf_cp.embedder == conf.embedder
    assert conf_cp.reranker == conf.reranker
    assert conf_cp.vector_graph_store == conf.vector_graph_store
