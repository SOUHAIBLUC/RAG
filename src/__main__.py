
import json
import sys
from pathlib import Path

import fire
from pydantic import ValidationError

from src.indexer import Indexer, save_chunks
from src.retriever import Retriever
from src.generator import Generator, answer_dataset as generate_dataset_answers
from src.models import (
    RagDataset,
    MinimalSearchResults,
    StudentSearchResults,
)


DEFAULT_CHUNKS = "data/processed/chunks.json"


def index_command(
    corpus_folder: str = "data/raw",
    output_folder: str = "data/processed",
    max_chunk_size: int = 2000,
) -> None:
    """Index the corpus and save the resulting chunks."""

    corpus_path = Path(corpus_folder)

    if not corpus_path.is_dir():
        print(f"Error: corpus folder not found: {corpus_path}",
              file=sys.stderr)
        return

    if max_chunk_size <= 0:
        print("Error: max_chunk_size must be positive.", file=sys.stderr)
        return

    try:
        indexer = Indexer(corpus_folder, max_chunk_size)
        chunks = indexer.build()
        save_chunks(chunks, output_folder)

        print(f"Index saved to: {output_folder}/chunks.json")

    except (OSError, ValueError) as error:
        print(f"Indexing error: {error}", file=sys.stderr)


def search_command(
    query: str,
    k: int = 5,
    chunks_path: str = DEFAULT_CHUNKS,
) -> None:
    """Search indexed chunks using BM25."""

    if not isinstance(query, str) or not query.strip():
        print("Error: query cannot be empty.", file=sys.stderr)
        return

    if k < 0:
        print("Error: k must be greater than or equal to 0.", file=sys.stderr)
        return

    if k == 0:
        print("No results requested because k = 0.")
        return

    path = Path(chunks_path)

    if not path.is_file():
        print(f"Error: chunks file not found: {path}", file=sys.stderr)
        return

    try:
        retriever = Retriever(path)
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

    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Search error: {error}", file=sys.stderr)


def search_dataset_command(
    dataset_path: str,
    k: int = 10,
    save_directory: str = "data/output/search_results",
    chunks_path: str = DEFAULT_CHUNKS,
) -> None:
    """Run retrieval for every question in a dataset and save the results."""

    if not isinstance(dataset_path, str) or not dataset_path.strip():
        print("Error: you must provide a valid dataset path.", file=sys.stderr)
        return

    if not isinstance(k, int) or isinstance(k, bool) or k < 0:
        print("Error: k must be a non-negative integer.", file=sys.stderr)
        return

    dataset_file = Path(dataset_path)

    if not dataset_file.is_file():
        print(f"Error: dataset file not found: {dataset_file}",
              file=sys.stderr)
        return

    try:
        data = json.loads(dataset_file.read_text(encoding="utf-8"))
        dataset = RagDataset.model_validate(data)

        retriever = Retriever(chunks_path) if k else None
        search_results = []

        for question in dataset.rag_questions:
            if retriever is not None:
                sources = retriever.search(question.question, k)
            else:
                sources = []

            result = MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources,
            )
            search_results.append(result)

        student_results = StudentSearchResults(
            search_results=search_results,
            k=k,
        )

        # Use the dataset's parent folder as its scope.
        scope = dataset_file.parent.name

        output_directory = Path(save_directory) / scope
        output_directory.mkdir(parents=True, exist_ok=True)

        output_file = output_directory / dataset_file.name

        output_file.write_text(
            student_results.model_dump_json(indent=4),
            encoding="utf-8",
        )
        print(f"Search results saved to: {output_file}")
    except json.JSONDecodeError as error:
        print(f"Invalid dataset JSON: {error}", file=sys.stderr)
    except ValidationError as error:
        print(f"Invalid dataset structure: {error}", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"Dataset search error: {error}", file=sys.stderr)


def answer_command(
    query: str,
    k: int = 5,
    chunks_path: str = DEFAULT_CHUNKS,
) -> None:
    """Retrieve relevant sources and generate an answer."""

    if not isinstance(query, str) or not query.strip():
        print("Error: query cannot be empty.", file=sys.stderr)
        return

    if k < 0:
        print("Error: k must be greater than or equal to 0.", file=sys.stderr)
        return

    if k == 0:
        print("No results requested because k = 0.")
        return

    if not Path(chunks_path).is_file():
        print(f"Error: chunks file not found: {chunks_path}", file=sys.stderr)
        return

    try:
        generator = Generator(chunks_path)
        answer = generator.answer(query, k)
        print(answer)

    except (OSError, ValueError, RuntimeError) as error:
        print(f"Answer error: {error}", file=sys.stderr)


def answer_dataset_command(
    student_search_results_path: str,
    save_directory: str,
    chunks_path: str = DEFAULT_CHUNKS,
) -> None:
    """Generate answers using previously saved retrieval results."""

    input_path = Path(student_search_results_path)

    if not input_path.is_file():
        print(f"Error: search results file not found: {input_path}",
              file=sys.stderr)
        return

    if not Path(chunks_path).is_file():
        print(f"Error: chunks file not found: {chunks_path}", file=sys.stderr)
        return

    try:
        results_data = json.loads(input_path.read_text(encoding="utf-8"))
        StudentSearchResults.model_validate(results_data)
    except json.JSONDecodeError as error:
        print(f"Invalid search results JSON: {error}", file=sys.stderr)
        return
    except ValidationError as error:
        print(f"Invalid search results structure: {error}", file=sys.stderr)
        return

    try:
        generator = Generator(chunks_path)
        generate_dataset_answers(generator, input_path, save_directory)
        print(f"Answers saved to: {save_directory}")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Dataset answer error: {error}", file=sys.stderr)


def evaluate_command(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    """Evaluate retrieval using recall@k."""

    results_path = Path(student_search_results_path)
    dataset_file = Path(dataset_path)

    if not results_path.is_file():
        print(f"Error: search results file not found: {results_path}",
              file=sys.stderr)
        return

    if not dataset_file.is_file():
        print(f"Error: dataset file not found: {dataset_file}",
              file=sys.stderr)
        return

    try:
        results_data = json.loads(results_path.read_text(encoding="utf-8"))
        dataset_data = json.loads(dataset_file.read_text(encoding="utf-8"))

        student_results = StudentSearchResults.model_validate(results_data)
        dataset = RagDataset.model_validate(dataset_data)

        results_by_id = {
            result.question_id: result
            for result in student_results.search_results
        }

        total_recall = 0.0
        evaluated_questions = 0

        for question in dataset.rag_questions:
            if not hasattr(question, "sources"):
                continue

            relevant = question.sources

            if not relevant:
                continue

            result = results_by_id.get(question.question_id)
            retrieved = (
                result.retrieved_sources[:student_results.k]
                if result
                else []
            )

            matched_sources = sum(
                any(
                    source.file_path == retrieved_source.file_path
                    and max(
                        source.first_character_index,
                        retrieved_source.first_character_index,
                    )
                    <= min(
                        source.last_character_index,
                        retrieved_source.last_character_index,
                    )
                    for retrieved_source in retrieved
                )
                for source in relevant
            )

            recall = matched_sources / len(relevant)
            total_recall += recall
            evaluated_questions += 1

        if evaluated_questions == 0:
            print("No questions with relevant sources could be evaluated.")
            return

        recall_at_k = total_recall / evaluated_questions

        print(f"Recall@{student_results.k}: {recall_at_k:.4f}")
        print(f"Evaluated questions: {evaluated_questions}")

    except json.JSONDecodeError as error:
        print(f"Invalid JSON: {error}", file=sys.stderr)
    except ValidationError as error:
        print(f"Invalid data structure: {error}", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"Evaluation error: {error}", file=sys.stderr)


def main() -> None:
    fire.Fire({
        "index": index_command,
        "search": search_command,
        "search_dataset": search_dataset_command,
        "answer": answer_command,
        "answer_dataset": answer_dataset_command,
        "evaluate": evaluate_command,
    })


if __name__ == "__main__":
    main()
