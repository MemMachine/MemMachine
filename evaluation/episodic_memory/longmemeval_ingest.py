import argparse
import asyncio
import os
from datetime import datetime
from uuid import uuid4

import openai
from dotenv import load_dotenv
from longmemeval_memory import DEFAULT_DATABASE_DIRECTORY, open_event_memory
from longmemeval_models import (
    LongMemEvalItem,
    load_longmemeval_dataset,
)
from memmachine_server.episodic_memory.event_memory.data_types import (
    Event,
    ProducerContext,
    TextBlock,
)
from memmachine_server.episodic_memory.event_memory.event_memory import EventMemory


async def ingest_question(event_memory: EventMemory, question: LongMemEvalItem) -> None:
    """Ingest a question's conversations into a partition named after the question."""
    await event_memory.create_partition(question.question_id)
    partition = await event_memory.get_partition(question.question_id)
    if partition is None:
        raise RuntimeError(f"Partition {question.question_id!r} was deleted")

    session_tasks = []
    for session_id in question.session_id_map:
        events = [
            Event(
                uuid=uuid4(),
                timestamp=datetime.fromisoformat(turn.timestamp),
                context=ProducerContext(
                    producer="Assistant" if turn.role == "assistant" else "User"
                ),
                blocks=[TextBlock(text=turn.content.strip())],
                properties={
                    "longmemeval_session_id": session_id,
                    "has_answer": turn.has_answer,
                    "turn_id": turn.index,
                },
            )
            for turn in question.get_session(session_id)
        ]
        session_tasks.append(partition.encode_events(events))

    await asyncio.gather(*session_tasks)


async def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-path", required=True, help="Path to the data file")
    parser.add_argument(
        "--database-directory",
        default=DEFAULT_DATABASE_DIRECTORY,
        help="Directory for the SQLite databases",
    )

    args = parser.parse_args()

    all_questions = load_longmemeval_dataset(args.data_path)
    print(f"{len(all_questions)} total questions")

    openai_client = openai.AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    async with open_event_memory(
        args.database_directory, openai_client
    ) as event_memory:
        for question in all_questions:
            await ingest_question(event_memory, question)


if __name__ == "__main__":
    load_dotenv()
    asyncio.run(main())
