"""Segmenter ABC for segmenting events into segments."""

from abc import ABC, abstractmethod

from memmachine_server.episodic_memory.event_memory.data_types import (
    Event,
    FormatOptions,
    Segment,
)


class Segmenter(ABC):
    """Segmenter ABC for segmenting events into segments."""

    @abstractmethod
    async def segment(
        self,
        event: Event,
        *,
        format_options: FormatOptions | None = None,
    ) -> list[Segment]:
        """
        Segment an event into segments.

        The same event, with the same options, gives the same segments, and no
        two segments of an event share both their index and their offset:
        event memory names each segment by its event's UUID, index, and
        offset, so encoding an event again stores nothing twice.

        Args:
            event (Event): The event to segment.
            format_options (FormatOptions | None):
                Options for formatting.
                (default: None).
        """
        raise NotImplementedError
