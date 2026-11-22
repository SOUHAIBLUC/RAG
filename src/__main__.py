
import argparse
import json
import sys
from pathlib import Path

from src.indexer import Indexer
from src.retriever import Retriever


def index_command(args: argparse.Namespace) -> None:
    """Index files and save the resulting chunks."""
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: input path does not exist: {input_path}", file=sys.stderr)
        return

    try:
        indexer = Indexer()
        indexer.index(input_path, output_path)
        print(f"Index saved to: {output_path}")

    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Indexing error: {error}", file=sys.stderr)


def search_command(args: argparse.Namespace) -> None:
    """Search indexed chunks using BM25."""
    query = args.query.strip()

    if not query:
        print("Empty query. Please provide search terms.")
        return

    if args.k == 0:
        print("No results requested because k = 0.")
        return

    chunks_path = Path(args.chunks)

    if not chunks_path.is_file():
        print(f"Error: chunks file not found: {chunks_path}", file=sys.stderr)
        return

    try:
        retriever = Retriever(chunks_path)
        results = retriever.search(query, args.k)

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


def search_dataset_command(args: argparse.Namespace) -> None:
    """Search using queries from a dataset."""
    dataset_path = Path(args.dataset)
    chunks_path = Path(args.chunks)

    if not dataset_path.is_file():
        print(f"Error: dataset file not found: {dataset_path}", file=sys.stderr)
        return

    if not chunks_path.is_file():
        print(f"Error: chunks file not found: {chunks_path}", file=sys.stderr)
        return

    if args.k == 0:
        print("No results requested because k = 0.")
        return

    try:
        with open(dataset_path, encoding="utf-8") as file:
            dataset = json.load(file)

        if not isinstance(dataset, list):
            raise ValueError("Dataset must contain a JSON list.")

        retriever = Retriever(chunks_path)

        for index, item in enumerate(dataset, start=1):
            if not isinstance(item, dict):
                print(f"Skipping dataset item {index}: expected an object.")
                continue

            query = item.get("query", "")

            if not isinstance(query, str) or not query.strip():
                print(f"Skipping dataset item {index}: empty or invalid query.")
                continue

            results = retriever.search(query, args.k)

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
    parser = argparse.ArgumentParser(
        description="RAG indexing and retrieval CLI."
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # INDEX
    index_parser = subparsers.add_parser(
        "index",
        help="Index files and save chunks."
    )
    index_parser.add_argument(
        "--input",
        required=True,
        help="Input file or directory."
    )
    index_parser.add_argument(
        "--output",
        required=True,
        help="Output JSON file for chunks."
    )
    index_parser.set_defaults(func=index_command)

    # SEARCH
    search_parser = subparsers.add_parser(
        "search",
        help="Search indexed chunks."
    )
    search_parser.add_argument(
        "--chunks",
        required=True,
        help="Path to the indexed chunks JSON file."
    )
    search_parser.add_argument(
        "--query",
        required=True,
        help="Search query."
    )
    search_parser.add_argument(
        "-k",
        type=int,
        default=5,
        help="Number of results to return."
    )
    search_parser.set_defaults(func=search_command)

    # SEARCH DATASET
    dataset_parser = subparsers.add_parser(
        "search_dataset",
        help="Search queries from a JSON dataset."
    )
    dataset_parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the dataset JSON file."
    )
    dataset_parser.add_argument(
        "--chunks",
        required=True,
        help="Path to the indexed chunks JSON file."
    )
    dataset_parser.add_argument(
        "-k",
        type=int,
        default=5,
        help="Number of results per query."
    )
    dataset_parser.set_defaults(func=search_dataset_command)

    args = parser.parse_args()

    if hasattr(args, "k") and args.k < 0:
        parser.error("-k must be greater than or equal to 0")

    args.func(args)


if __name__ == "__main__":
    main()
