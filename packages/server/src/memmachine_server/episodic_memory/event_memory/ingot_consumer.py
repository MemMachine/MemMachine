"""Event memory as an ingot store's consumer."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import override
from uuid import UUID

from memmachine_server.common.ingot_store import DeleteJob, IngotConsumer, IngotRecord
from memmachine_server.common.partition_registry import PartitionDeletedError

from .data_types import Event
from .event_memory import EventMemory, EventMemoryPartition


class EventMemoryIngotConsumer(IngotConsumer):
    """
    Event memory as an ingot store's consumer: each ingot is one event, under the ingot's incarnation.

    An ingot store's partition is event memory's partition named by the
    string of the partition's UUID. A record becomes an event through the
    decoder the consumer is built with, and the event takes the record's
    incarnation UUID, so an ingot added again under its UUID is another
    event, and its deletion forgets that event alone. A partition event
    memory no longer holds keeps nothing of the ingots: their jobs end with
    nothing written or deleted.
    """

    def __init__(
        self,
        event_memory: EventMemory,
        event_from_record: Callable[[IngotRecord], Event],
    ) -> None:
        """Initialize with event memory and the decoder that turns a record into an event; the decoder raises for a record it cannot decode."""
        self._event_memory = event_memory
        self._event_from_record = event_from_record

    @override
    async def add(
        self,
        partition_uuid: UUID,
        records: Sequence[IngotRecord],
        renew: Callable[[], Awaitable[set[UUID]]],
    ) -> Mapping[UUID, Exception]:
        failures: dict[UUID, Exception] = {}
        events: list[Event] = []
        for record in records:
            try:
                event = self._event_from_record(record)
            except Exception as error:
                failures[record.incarnation_uuid] = error
                continue
            events.append(event.model_copy(update={"uuid": record.incarnation_uuid}))
        if not events:
            return failures

        partition = await self._event_memory.get_partition(str(partition_uuid))
        if partition is None:
            return failures
        try:
            await partition.encode_events(events, before_write=renew)
        except PartitionDeletedError:
            return failures
        except ValueError:
            # An event's illegal properties refuse the whole call before any
            # work, so each event is encoded alone to fail only its own job.
            failures.update(await _encode_each(partition, events, renew))
        return failures

    @override
    async def delete(
        self, partition_uuid: UUID, jobs: Sequence[DeleteJob]
    ) -> Mapping[UUID, Exception]:
        partition = await self._event_memory.get_partition(str(partition_uuid))
        if partition is None:
            return {}
        first_passes = [job.incarnation_uuid for job in jobs if not job.second_pass]
        second_passes = [job.incarnation_uuid for job in jobs if job.second_pass]
        try:
            if first_passes:
                await partition.forget_events(first_passes, final=False)
            if second_passes:
                await partition.forget_events(second_passes, final=True)
        except PartitionDeletedError:
            return {}
        return {}


async def _encode_each(
    partition: EventMemoryPartition,
    events: list[Event],
    renew: Callable[[], Awaitable[set[UUID]]],
) -> dict[UUID, Exception]:
    """Encode each event alone, and return what refused each event that failed."""
    failures: dict[UUID, Exception] = {}
    for event in events:
        try:
            await partition.encode_events([event], before_write=renew)
        except PartitionDeletedError:
            return failures
        except ValueError as error:
            failures[event.uuid] = error
    return failures
