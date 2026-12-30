import argparse
import asyncio
import json
import os
import time

from dotenv import load_dotenv
from longmemeval_memory import DEFAULT_DATABASE_DIRECTORY, open_event_memory
from longmemeval_models import (
    LongMemEvalItem,
    get_datetime_from_timestamp,
    load_longmemeval_dataset,
)
from memmachine_server.common.utils import async_with
from memmachine_server.episodic_memory.event_memory.event_memory import EventMemory
from openai import AsyncOpenAI

MAX_TURN_COUNT = 100
"""The most turns given to the answer model."""

VECTOR_SEARCH_LIMIT = 200
"""The sentences the vector search returns, more than the turns because a turn can match several times."""

# Parts of prompt borrowed from Mastra's OM.
# https://github.com/mastra-ai/mastra/blob/977b49e23d8b050a2c6a6a91c0aa38b28d6388ee/packages/memory/src/processors/observational-memory/observational-memory.ts#L312-L318
ANSWER_PROMPT = """
You are a helpful assistant with access to extensive conversation history.
When answering questions, carefully review the conversation history to identify and use any relevant user preferences, interests, or specific details they have mentioned.

<history>
{memories}
</history>

IMPORTANT: When responding, reference specific details from these observations. Do not give generic advice - personalize your response based on what you know about this user's experiences, preferences, and interests. If the user asks for recommendations, connect them to their past experiences mentioned above.

KNOWLEDGE UPDATES: When asked about current state (e.g., "where do I currently...", "what is my current..."), always prefer the MOST RECENT information. Observations include dates - if you see conflicting information, the newer observation supersedes the older one. Look for phrases like "will start", "is switching", "changed to", "moved to" as indicators that previous information has been updated.

PLANNED ACTIONS: If the user stated they planned to do something (e.g., "I'm going to...", "I'm looking forward to...", "I will...") and the date they planned to do it is now in the past (check the relative time like "3 weeks ago"), assume they completed the action unless there's evidence they didn't. For example, if someone said "I'll start my new diet on Monday" and that was 2 weeks ago, assume they started the diet.

Current date: {question_timestamp}
Question: {question}
"""


async def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-path", required=True, help="Path to the source data file"
    )
    parser.add_argument(
        "--target-path", required=True, help="Path to the target data file"
    )
    parser.add_argument(
        "--database-directory",
        default=DEFAULT_DATABASE_DIRECTORY,
        help="Directory of the SQLite databases that longmemeval_ingest.py wrote",
    )

    args = parser.parse_args()

    data_path = args.data_path
    target_path = args.target_path

    all_questions = load_longmemeval_dataset(data_path)

    openai_client = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    async def qa_eval(
        memories,
        question_timestamp,
        question: str,
        model: str = "gpt-5-mini",
    ):
        start_time = time.monotonic()
        response = await openai_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": ANSWER_PROMPT.format(
                        memories=memories,
                        question_timestamp=question_timestamp,
                        question=question,
                    ),
                },
            ],
        )
        end_time = time.monotonic()

        latency = end_time - start_time

        return {
            "response": response.choices[0].message.content.strip(),
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
            "latency": latency,
        }

    async def process_question(
        event_memory: EventMemory,
        question: LongMemEvalItem,
    ):
        partition = await event_memory.get_partition(question.question_id)
        if partition is None:
            raise RuntimeError(
                f"Question {question.question_id!r} has not been ingested into "
                f"{args.database_directory!r}"
            )

        search_query = f"User: {question.question}"

        total_start = time.monotonic()
        memory_start = time.monotonic()
        query_result = await partition.query(
            search_query, vector_search_limit=VECTOR_SEARCH_LIMIT
        )
        memory_end = time.monotonic()
        memory_latency = memory_end - memory_start

        formatted_context = EventMemory.string_from_segment_context(
            EventMemory.build_query_result_context(query_result, MAX_TURN_COUNT)
        )

        response = await qa_eval(
            formatted_context,
            get_datetime_from_timestamp(question.question_date).strftime(
                "%A, %B %d, %Y at %I:%M %p"
            ),
            question.question,
        )
        total_end = time.monotonic()
        total_latency = total_end - total_start

        print(
            f"Question ID: {question.question_id}\n"
            f"Question: {question.question}\n"
            f"Question Date: {question.question_date}\n"
            f"Question Type: {question.question_type}\n"
            f"Answer: {question.answer}\n"
            f"Response: {response['response']}\n"
            f"Memory retrieval time: {memory_latency:.2f} seconds\n"
            f"LLM response time: {response['latency']:.2f} seconds\n"
            f"Total processing time: {total_latency:.2f} seconds\n"
            f"MEMORIES_START\n{formatted_context}\nMEMORIES_END\n"
        )

        return {
            "question_id": question.question_id,
            "question_date": question.question_date,
            "question": question.question,
            "answer": question.answer,
            "response": response["response"],
            "question_type": question.question_type.value,
            "abstention": question.abstention_question,
            "total_latency": total_latency,
            "memory_latency": memory_latency,
            "llm_latency": response["latency"],
            "episodes_text": formatted_context,
        }

    semaphore = asyncio.Semaphore(5)
    async with open_event_memory(
        args.database_directory, openai_client
    ) as event_memory:
        results = await asyncio.gather(
            *(
                async_with(semaphore, process_question(event_memory, question))
                for question in all_questions
            )
        )

    with open(target_path, "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    load_dotenv()
    asyncio.run(main())
