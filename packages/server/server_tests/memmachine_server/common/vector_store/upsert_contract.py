"""
The contract of `upsert` that every vector store partition satisfies.

Each store's test module mixes `UpsertContract` into a test class and
supplies the `partition` fixture: a partition of a store of 3-dimensional
vectors that declares the property `name: str`.
"""

from uuid import uuid4

import pytest

from memmachine_server.common.vector_store import Record


class UpsertContract:
    """Mixed into a store's test class, which supplies an async `partition` fixture and the `settle` hook."""

    @staticmethod
    async def settle(partition) -> None:
        """Return once the store's reads reflect every upsert made so far."""
        raise NotImplementedError

    @pytest.mark.asyncio
    async def test_upsert_rejects_two_records_with_one_uuid(self, partition):
        repeated_uuid = uuid4()
        records = [
            Record(uuid=uuid4(), vector=[1.0, 0.0, 0.0], properties={"name": "other"}),
            Record(uuid=repeated_uuid, vector=[1.0, 0.0, 0.0], properties={}),
            Record(uuid=repeated_uuid, vector=[0.0, 1.0, 0.0], properties={}),
        ]

        with pytest.raises(ValueError, match=str(repeated_uuid)):
            await partition.upsert(records=records)

        # The call stored nothing, the record with a UUID of its own included.
        await self.settle(partition)
        [result] = await partition.query(query_vectors=[[1.0, 0.0, 0.0]], limit=10)
        assert result.matches == []
