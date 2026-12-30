# LoCoMo

## Tool-Specific Prerequisites

- Please ensure your `cfg.yml` file has been copied into your `episodic_memory` directory (`/memmachine/evaluation/episodic_memory/`) and renamed to `locomo_config.yaml`.
- Install the MemMachine server with the `bedrock` extra, which the sample `locomo_config.yaml` uses for its AWS Bedrock reranker: `pip install -e "../../packages/server[bedrock]"` from this directory. Add the extra of any other provider your configuration uses.


## Running the Benchmark

Ready to go? Follow these simple steps:

**A.** All commands should be run from their respective tool directory (default `evaluation/episodic_memory/`).

**B.** Download `locomo10.json` as described in [Datasets](../README.md#datasets), and update `path/to/locomo10.json` in the commands below to match its location.

**C.** Once you have performed step 1 below, you can repeat the benchmark run by performing steps 2-4.  Once are you finished performing the benchmark, run step 5.

**Note:** For the recommended retrieval-agent benchmark workflow and
cross-benchmark command references, see `evaluation/README.md`.

### Step 1: Ingest a Conversation

First, prepare the databases that `locomo_config.yaml` names.
```sh
MEMORY_CONFIG=locomo_config.yaml memmachine-server prepare
```

Then add conversation data to MemMachine. This only needs to be done once per test run.
```sh
python locomo_ingest.py --data-path path/to/locomo10.json
```

### Step 2: Search the Conversation

Let's search through the data you just added.
```sh
python locomo_search.py --data-path path/to/locomo10.json --target-path results.json
```

### Step 3: Evaluate the Responses

Next, run a LoCoMo evaluation against the search results.
```sh
python locomo_evaluate.py --data-path results.json --target-path evaluation_metrics.json
```

### Step 4: Generate Your Final Score

Once the evaluation is complete, you can generate the final scores.
```sh
python generate_scores.py
```

The output will be a table in your shell showing the mean scores for each category and an overall score, like the example below:
```sh
Mean Scores Per Category:
          llm_score  count         type
category
1            0.8050    282    multi_hop
2            0.7259    321     temporal
3            0.6458     96  open_domain
4            0.9334    841   single_hop

Overall Mean Scores:
llm_score    0.8487
dtype: float64
```

### Step 5: Clean Up Your Data

When you're finished, you may want to delete the test data.
```sh
python locomo_delete.py --data-path path/to/locomo10.json
```

Searches stop finding a deleted conversation at once. Its rows and vectors stay in the databases for at least the configuration's `episodic_memory.long_term_memory.tombstone_retention_seconds`, one day by default, and are then deleted in the background while a benchmark script or a server is using the same databases.

# LongMemEval

## Compatibility Note

The scripts use lower-level MemMachine server episodic memory directly without the same metadata and data structuring as the full MemMachine server.
As such, the data ingested will not be compatible with the full MemMachine server, and no config file is needed.

## Running the Benchmark

We evaluate on `longmemeval_s_cleaned.json`.

Get the LongMemEval dataset:
https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/main

No config file is needed.

The scripts keep the ingested data in SQLite databases, in the directory `longmemeval_databases`. Pass `--database-directory` to both the ingest and the search script to use another one. They install with the server's `bedrock` and `sqlite-vec` extras: `pip install -e "../../packages/server[bedrock,sqlite-vec]"` from this directory.

To start over, or after an ingestion that did not finish, delete the directory. Ingesting a question a second time fails.

Each sentence gets its own embedding. To use less disk space and time, replace `SentenceTextDeriver` with `WholeTextDeriver` in `longmemeval_memory.py`, which gives each turn one embedding.

Enable Cohere 3.5 reranker for your AWS account.

The evaluation scripts use Cohere 3.5 Reranker from AWS Bedrock.
The reranker can be switched in `longmemeval_memory.py` by importing and setting a different reranker.

Set the following environment variables:

- `AWS_ACCESS_KEY_ID`: for reranker

- `AWS_SECRET_ACCESS_KEY`: for reranker

- `OPENAI_API_KEY`: for embeddings, answer generation, and LLM-as-a-judge scoring

### Step 1: Ingest LongMemEval

```sh
python longmemeval_ingest.py --data-path path/to/longmemeval_s_cleaned.json
```

### Step 2: Query the Memory and Generate Responses to Questions

```sh
python longmemeval_search.py --data-path path/to/longmemeval_s_cleaned.json --target-path search.json
```

It may be useful to direct the stdout output to a file e.g.

```sh
python longmemeval_search.py --data-path path/to/longmemeval_s_cleaned.json --target-path search.json > search.out
```

### Step 3: Evaluate the Responses

```sh
python longmemeval_evaluate.py --data-path search.json --target-path eval.json
```

### Step 4: Print Scores

```sh
python lme_generate.py --data-path eval.json
```

These scores were measured with declarative memory on Neo4j, which the scripts used before event memory:

```sh
overall: 0.9580
multi-session: 0.9323
temporal-reasoning: 0.9624
knowledge-update: 0.9359
single-session-user: 0.9857
single-session-assistant: 1.0000
single-session-preference: 0.9667
```
