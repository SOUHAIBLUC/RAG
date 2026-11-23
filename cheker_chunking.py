
import json
import time
from pathlib import Path
from typing import Any

from src.BM25 import BM25
from src.models import Chunk
from src.indexer import load_chunks


PROJECT_ROOT = Path(__file__).resolve().parent

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.json"

DATASET_PATHS = [
    PROJECT_ROOT / "data" / "datasets" / "AnsweredQuestions" / "dataset_code_public.json",
    PROJECT_ROOT / "data" / "datasets" / "UnansweredQuestions" / "dataset_code_public.json",
]


def extract_questions(data: Any) -> list[str]:
    """Extract questions from a dataset containing lists or dictionaries."""
    questions = []

    if isinstance(data, list):
        items = data

    elif isinstance(data, dict):
        # Look for common dataset container keys
        items = None

        for key in ("questions", "data", "examples", "items", "samples"):
            if isinstance(data.get(key), list):
                items = data[key]
                break

        if items is None:
            items = [data]

    else:
        return questions

    for item in items:
        if isinstance(item, str) and item.strip():
            questions.append(item.strip())

        elif isinstance(item, dict):
            for key in ("query", "question", "prompt", "input"):
                value = item.get(key)

                if isinstance(value, str) and value.strip():
                    questions.append(value.strip())
                    break

    return questions


def print_results(
    bm25: BM25,
    chunks: list[Chunk],
    query: str,
    k: int = 5
) -> None:
    """Print the top-k BM25 results."""
    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    results = bm25.search(query, k)

    if not results:
        print("No results found.")
        return

    for rank, (doc_id, score) in enumerate(results, start=1):
        chunk = chunks[doc_id]

        print(f"\nResult #{rank}")
        print(f"Score: {score:.4f}")
        print(f"File: {chunk.file_path}")
        print(
            f"Offsets: {chunk.first_character_index}"
            f" - {chunk.last_character_index}"
        )
        print(f"Text: {chunk.text[:200]}")

        if "openai_compatible_server.md" in chunk.file_path:
            print(">>> MATCH: openai_compatible_server.md")

        if "api_server.py" in chunk.file_path:
            print(">>> MATCH: api_server.py")


def main() -> None:
    # 1. Load chunks
    print("Loading chunks...")

    if not CHUNKS_PATH.is_file():
        print(f"Chunks file not found: {CHUNKS_PATH}")
        return

    try:
        chunks = load_chunks(CHUNKS_PATH)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Could not load chunks: {error}")
        return

    print(f"Loaded {len(chunks)} chunks.")

    # 2. Build BM25 and measure construction time
    print("\nBuilding BM25 index...")

    start = time.perf_counter()
    bm25 = BM25(chunks)
    elapsed = time.perf_counter() - start

    print(f"BM25 build time: {elapsed:.4f} seconds")

    # 3. Prepare the questions
    queries = [
        "How to configure the OpenAI server?"
    ]

    # Load two additional questions from each dataset
    for dataset_path in DATASET_PATHS:
        print(f"\nLoading dataset: {dataset_path.name}")

        if not dataset_path.is_file():
            print(f"Dataset not found: {dataset_path}")
            continue

        try:
            with open(dataset_path, encoding="utf-8") as file:
                dataset = json.load(file)

            dataset_questions = extract_questions(dataset)

            print(f"Found {len(dataset_questions)} questions.")

            queries.extend(dataset_questions[:2])

        except json.JSONDecodeError as error:
            print(f"Invalid JSON in {dataset_path}: {error}")

        except OSError as error:
            print(f"Could not read {dataset_path}: {error}")

    # 4. Run the BM25 searches
    for query in queries:
        print_results(bm25, chunks, query, k=5)


if __name__ == "__main__":
    main()
