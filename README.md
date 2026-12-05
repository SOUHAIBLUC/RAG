# RAG Machine

A local retrieval-augmented generation (RAG) command-line application for
searching source code and documentation. It indexes text into source-aware
chunks, ranks those chunks with BM25, and can pass retrieved context to a local
Qwen model to generate an answer.

## Requirements and installation

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- Network access on first use to download dependencies and the model

Install the locked project dependencies from the repository root:

```bash
uv sync
```

The generator runs on CPU. The default model is downloaded from Hugging Face
the first time `answer` or `answer_dataset` is used. To put the model cache on
a filesystem with more space, set `HF_HOME`, for example:

```bash
HF_HOME=/path/with/free-space/huggingface uv run python -m src answer \
  "How does the scheduler work?"
```

## System architecture

The pipeline has four stages:

1. **Indexing:** `Indexer` recursively finds `.py`, `.md`, and `.txt` files.
   The Python and Markdown chunkers create `Chunk` Pydantic models containing
   the source path, inclusive character offsets, and chunk text. The chunks are
   serialized to JSON.
2. **Retrieval:** `Retriever` loads and validates the chunk JSON, builds a
   BM25 index in memory, and ranks chunks for a query.
3. **Answering:** `Generator` maps retrieved source offsets back to their
   chunk text, constructs a chat prompt with the selected context, and runs
   `Qwen/Qwen3-0.6B` on CPU.
4. **Output:** Dataset commands serialize results using the Pydantic
   `StudentSearchResults` or `StudentSearchResultsAndAnswer` model. A source
   entry preserves its path and character offsets so retrieved context can be
   traced back to the original file.

The index is rebuilt by `index`; retrieval commands load the saved chunks and
build an in-memory BM25 index when they start. Dataset retrieval reuses that
index for all questions in the dataset.

## Chunking strategy

The default maximum chunk size is **2,000 characters**. It can be changed with
`--max_chunk_size`. Chunks do not exceed the configured size; when a natural
boundary is unavailable, the chunker falls back to a nearby newline or the
size limit. Offsets are zero-based and inclusive.

- **Python:** `PythonChunker` parses the module with `ast` and prefers
  boundaries between top-level statements. Decorated definitions begin at
  their decorator. If a file has a syntax error, it falls back to line
  boundaries.
- **Markdown and text:** `MarkdownChunker` prefers headings, blank-line
  separated blocks, and fenced-code-block boundaries. It tracks fenced code
  blocks so it does not choose an interior line as a boundary when a complete
  block fits in a chunk.

Smaller chunks can make retrieval more precise, but may split context needed
to understand an answer and increase the number of indexed documents. Larger
chunks preserve more surrounding context, but can dilute BM25 matches and use
more of the model's prompt budget. The 2,000-character default balances these
effects; the prompt builder also limits encoded input to 4,096 tokens.

## Retrieval method

Retrieval uses **BM25**, a lexical ranking method. Text is lowercased and
split into alphanumeric tokens; camel-case transitions are separated so
identifiers such as `fusedMoE` can match their component words. The index
stores each term's document frequency and its frequency in each chunk.

For each query term, BM25 combines inverse document frequency with
term-frequency saturation and document-length normalization. This
implementation uses `k1=1.5` and `b=0.75`; scores for query terms are summed,
then chunks are sorted by descending score and limited to the requested `k`.
Queries with no matching terms return no results.

BM25 is deterministic, fast to build for this corpus, and effective for exact
technical terms, API names, and code identifiers. Unlike embedding-based
retrieval, it does not inherently match synonyms or paraphrases. The project
uses lexical retrieval rather than adding an embedding model and its CPU,
storage, and dependency costs.

## Commands and examples

Run commands from the repository root with `uv run python -m src`:

| Command | Purpose |
| --- | --- |
| `index` | Chunk the corpus and save the index |
| `search` | Print the top matching sources for one query |
| `search_dataset` | Save retrieved sources for every dataset question |
| `answer` | Retrieve context and generate an answer to one query |
| `answer_dataset` | Generate answers from saved dataset search results |
| `evaluate` | Calculate recall against an answered dataset |

Build the default index from `data/raw`:

```bash
uv run python -m src index
```

Choose a corpus, output directory, or chunk size:

```bash
uv run python -m src index \
  --corpus_folder data/raw \
  --output_folder data/processed \
  --max_chunk_size 2000
```

Search and answer a single question:

```bash
uv run python -m src search "How to configure the OpenAI server?" --k 10
uv run python -m src answer "How to configure the OpenAI server?" --k 10
```

Run retrieval and evaluation on a dataset:

```bash
uv run python -m src search_dataset \
  data/datasets/AnsweredQuestions/dataset_code_public.json --k 10
uv run python -m src evaluate \
  data/output/search_results/AnsweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json
```

Generate answers from saved search results:

```bash
uv run python -m src answer_dataset \
  data/output/search_results/AnsweredQuestions/dataset_code_public.json \
  data/output/answers
```

`search` and `answer` default to `k=5`; `search_dataset` defaults to `k=10`.
The default index is `data/processed/chunks.json`. Dataset search saves to
`data/output/search_results/<dataset-parent>/<dataset-filename>` by default.
`answer_dataset` saves a file with the same name as its input in the specified
output directory.

## Generation and output

`Qwen/Qwen3-0.6B` is the default generation model. It is loaded in float32 on
CPU. The prompt instructs the model to answer only from retrieved context and
to say when the context does not contain the answer. Prompt construction
checks the tokenized context against a 4,096-token input limit;
`max_new_tokens` defaults to 256, and generation is deterministic
(`do_sample=False`).

`search_dataset` writes a `StudentSearchResults` JSON object containing `k`
and one result per question. `answer_dataset` writes a
`StudentSearchResultsAndAnswer` object with the retrieved sources and answer
for each question. Single-query `search` prints source paths and offsets;
single-query `answer` prints the generated answer.

## Performance and retrieval results

The following are observed results on the bundled **public answered
datasets**, measured with the supplied `moulinette` evaluator. They are
reference measurements, not results from the corrector-only private datasets;
private-dataset scores may differ.

| Public dataset | Questions with sources | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Code (`dataset_code_public.json`) | 99 | 69.7% | 76.8% |
| Docs (`dataset_docs_public.json`) | 100 | 85.0% | 89.0% |

The subject thresholds are 50% Recall@5 for code and 80% Recall@5 for docs.
Both public-dataset measurements exceed their corresponding thresholds.

Observed local command timings:

| Operation | Measured time | Scope |
| --- | ---: | --- |
| Full indexing | 2.39 s | 1,965 source files; 12,868 chunks |
| Code dataset search at `k=10` | 6.33 s | 99 questions; includes CLI startup and BM25 construction |
| Docs dataset search at `k=10` | 4.18 s | 100 questions; includes CLI startup and BM25 construction |

These are local observations, not a substitute for the evaluator's private
dataset indexing and throughput measurements. The `evaluate` command uses
same-file inclusive source-range overlap and counts unanswered retrievals as
zero recall; the table above reports the supplied `moulinette` scores.

## Design decisions and trade-offs

- **Source-aware chunks:** Keeping file paths and character offsets makes
  retrieval results traceable and lets the answer pipeline recover the exact
  indexed text. The trade-off is that changing files requires rebuilding the
  full index; incremental indexing is not implemented.
- **BM25 instead of embeddings:** This keeps retrieval local and relatively
  lightweight, with no embedding model download or vector database. It favors
  literal terminology and may miss semantically related wording.
- **Local CPU generation:** The default model does not require a hosted
  inference service or GPU. CPU inference is slower, and the 0.6B model can
  produce incomplete answers; retrieved sources and grounding remain central
  to the result.
- **Bounded context:** The input token limit protects the model context window,
  but means not all retrieved text is necessarily included when the selected
  chunks exceed the limit.

## Development checks

```bash
make lint
make lint-strict
```