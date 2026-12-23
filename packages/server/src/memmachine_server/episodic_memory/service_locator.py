"""Factory helpers for wiring episodic memory components."""

from pydantic import InstanceOf

from memmachine_server.common.configuration.episodic_config import EpisodicMemoryConf
from memmachine_server.common.resource_manager import CommonResourceManager

from .episodic_memory import EpisodicMemoryParams
from .long_term_memory.long_term_memory import LongTermMemory
from .long_term_memory.service_locator import long_term_memory_from_config


async def episodic_memory_params_from_config(
    config: EpisodicMemoryConf,
    resource_manager: InstanceOf[CommonResourceManager],
) -> EpisodicMemoryParams:
    """Create EpisodicMemoryParams from configuration and resource manager."""
    long_term_memory: LongTermMemory | None = None
    if config.long_term_memory and config.long_term_memory_enabled:
        long_term_memory = await long_term_memory_from_config(
            config.long_term_memory,
            resource_manager,
        )

    metrics_factory_id = config.metrics_factory_id or "prometheus"

    return EpisodicMemoryParams(
        session_key=config.session_key,
        metrics_factory=await resource_manager.get_metrics_factory(
            metrics_factory_id,
        ),
        long_term_memory=long_term_memory,
        enabled=config.enabled,
    )
