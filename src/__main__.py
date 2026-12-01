
import json
import sys
from pathlib import Path

import fire

from src.indexer import Indexer, save_chunks
from src.retriever import Retriever


def index_command(
    corpus_folder: str = "data/raw",
    output_folder: str = "data/processed",
    max_chunk_size: int = 2000,
) -> None:
    """Index the corpus and save the resulting chunks."""

    corpus_path = Path(corpus_folder)

    if not corpus_path.is_dir():
        print(
            f"Error: corpus folder does not exist: {corpus_path}",
            file=sys.stderr,
        )
        return

    if max_chunk_size <= 0:
        print(
            "Error: max_chunk_size must be greater than 0.",
            file=sys.stderr,
        )
        return

    try:
        indexer = Indexer(
            corpus_folder=corpus_folder,
            max_chunk_size=max_chunk_size,
        )

        chunks = indexer.build()

        save_chunks(chunks, output_folder)

        print(f"Index saved to: {output_folder}/chunks.json")

    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Indexing error: {error}", file=sys.stderr)


def search_command(chunks: str, query: str, k: int = 5) -> None:
    """Search indexed chunks using BM25."""
    query = query.strip()

    if k < 0:
        print("Error: k must be greater than or equal to 0.", file=sys.stderr)
        return

    if not query:
        print("Empty query. Please provide search terms.")
        return

    if k == 0:
        print("No results requested because k = 0.")
        return

    chunks_path = Path(chunks)

    if not chunks_path.is_file():
        print(f"Error: chunks file not found: {chunks_path}", file=sys.stderr)
        return

    try:
        retriever = Retriever(chunks_path)
        results = retriever.search(query, k)

        if not results:
            print("No matching results found.")
            return

        for index, source in enumerate(results, start=1):
            print(f"\nResult {index}")
            print(f"File: {source.file_path}")
            print(
                f"Characters: {source.first_character_index}"
                f"-{source.last_character_index}"
            )

    except json.JSONDecodeError as error:
        print(f"Invalid JSON in chunks file: {error}", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"Search error: {error}", file=sys.stderr)


def search_dataset_command(
    dataset: str,
    chunks: str,
    k: int = 5,
) -> None:
    """Search using queries from a dataset."""
    dataset_path = Path(dataset)
    chunks_path = Path(chunks)

    if k < 0:
        print("Error: k must be greater than or equal to 0.", file=sys.stderr)
        return

    if not dataset_path.is_file():
        print(f"Error: dataset file not found: {dataset_path}", file=sys.stderr)
        return

    if not chunks_path.is_file():
        print(f"Error: chunks file not found: {chunks_path}", file=sys.stderr)
        return

    if k == 0:
        print("No results requested because k = 0.")
        return

    try:
        with open(dataset_path, encoding="utf-8") as file:
            dataset_data = json.load(file)

        if not isinstance(dataset_data, list):
            raise ValueError("Dataset must contain a JSON list.")

        retriever = Retriever(chunks_path)

        for index, item in enumerate(dataset_data, start=1):
            if not isinstance(item, dict):
                print(f"Skipping dataset item {index}: expected an object.")
                continue

            query = item.get("query", "")

            if not isinstance(query, str) or not query.strip():
                print(f"Skipping dataset item {index}: empty or invalid query.")
                continue

            results = retriever.search(query, k)

            print(f"\nQuery {index}: {query}")

            if not results:
                print("No matching results found.")
                continue

            for rank, source in enumerate(results, start=1):
                print(f"  Result {rank}: {source.file_path}")
                print(
                    f"  Characters: {source.first_character_index}"
                    f"-{source.last_character_index}"
                )

    except json.JSONDecodeError as error:
        print(f"Invalid dataset JSON: {error}", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"Dataset search error: {error}", file=sys.stderr)


def main() -> None:
    fire.Fire({
        "index": index_command,
        "search": search_command,
        "search_dataset": search_dataset_command,
    })


if __name__ == "__main__":
    main()
