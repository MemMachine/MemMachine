"""Abstract interface for persisting clustering state."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from memmachine_server.semantic_memory.cluster_manager import ClusterState
from memmachine_server.semantic_memory.semantic_model import SetIdT


@runtime_checkable
class ClusterStateStorage(Protocol):
    """Contract for persisting clustering state per semantic set."""

    async def prepare(self) -> None:
        """
        Create the storage's durable resources, starting from none.

        The caller runs it before `startup`, while no other process uses the
        storage. Run again on what it created, it changes nothing.
        """
        ...

    async def validate_prepared(self) -> None:
        """
        Validate that what `prepare` creates is there, and is what the storage needs.

        It changes nothing, and can be called without `startup`.

        Raises:
            NotPreparedError:
                If a durable resource is missing, or is not what the storage
                needs.
        """
        ...

    async def startup(self) -> None:
        """
        Start the storage on the durable resources `prepare` created, creating none.

        Raises:
            NotPreparedError:
                If `validate_prepared` refuses them.
        """
        ...

    async def delete_all(self) -> None: ...

    async def get_state(self, *, set_id: SetIdT) -> ClusterState | None: ...

    async def save_state(self, *, set_id: SetIdT, state: ClusterState) -> None: ...

    async def delete_state(self, *, set_id: SetIdT) -> None: ...
