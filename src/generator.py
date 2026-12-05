
import json
from pathlib import Path
from typing import Protocol, cast

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.tokenization_utils_base import BatchEncoding

from src.models import (
    Chunk,
    MinimalAnswer,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .retriever import Retriever


MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_INPUT_TOKENS = 4096


class CausalLanguageModel(Protocol):
    def to(self, device: str) -> "CausalLanguageModel": ...

    def eval(self) -> "CausalLanguageModel": ...

    def generate(
        self,
        input_ids: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor: ...


class Generator:
    def __init__(
        self,
        chunks_path: str | Path,
        model_name: str = MODEL_NAME,
        max_new_tokens: int = 256,
    ) -> None:
        self.retriever = Retriever(chunks_path)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = cast(
            CausalLanguageModel,
            AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch.float32,
            ),
        )

        self.model.to("cpu")
        self.model.eval()

        self.max_new_tokens = max_new_tokens

        # Build the chunk lookup once.
        self.chunks_by_source = {
            (
                chunk.file_path,
                chunk.first_character_index,
                chunk.last_character_index,
            ): chunk
            for chunk in self.retriever.chunks
        }

    def get_chunks(
        self,
        sources: list[MinimalSource],
    ) -> list[Chunk]:
        chunks = []

        for source in sources:
            key = (
                source.file_path,
                source.first_character_index,
                source.last_character_index,
            )

            chunk = self.chunks_by_source.get(key)

            if chunk is not None:
                chunks.append(chunk)

        return chunks

    def build_prompt(
        self,
        question: str,
        chunks: list[Chunk],
    ) -> torch.Tensor:
        system_message = (
            "You are a technical documentation assistant. "
            "Answer using only the provided context. "
            "Do not invent information. "
            "If the answer is not in the context, say so."
        )

        context_parts: list[str] = []

        for chunk in chunks:
            part = (
                f"Source: {chunk.file_path}\n"
                f"Content:\n{chunk.text}"
            )

            candidate_context = "\n\n---\n\n".join(
                context_parts + [part]
            )

            messages = [
                {"role": "system", "content": system_message},
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{candidate_context}\n\n"
                        f"Question:\n{question}"
                    ),
                },
            ]

            candidate_encoding = cast(
                BatchEncoding,
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_tensors="pt",
                ),
            )
            candidate_ids = candidate_encoding["input_ids"]

            if not isinstance(candidate_ids, torch.Tensor):
                raise TypeError(
                    "Chat template did not return tensor input IDs."
                )

            if candidate_ids.shape[1] > MAX_INPUT_TOKENS:
                break

            context_parts.append(part)

        context = "\n\n---\n\n".join(context_parts)

        messages = [
            {"role": "system", "content": system_message},
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question:\n{question}"
                ),
            },
        ]

        encoding = cast(
            BatchEncoding,
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
            ),
        )
        input_ids = encoding["input_ids"]
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("Chat template did not return tensor input IDs.")
        return input_ids

    def generate(
        self,
        question: str,
        chunks: list[Chunk],
    ) -> str:
        input_ids = self.build_prompt(question, chunks)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        answer_tokens = outputs[0][input_ids.shape[1]:]

        answer = self.tokenizer.decode(
            answer_tokens,
            skip_special_tokens=True,
        )
        if not isinstance(answer, str):
            raise TypeError("Tokenizer returned a non-string answer.")
        return answer.strip()

    def answer(
        self,
        query: str,
        k: int = 5,
    ) -> str:
        results = self.retriever.bm25.search(query, k)

        chunks = [
            self.retriever.chunks[doc_id]
            for doc_id, score in results
        ]

        if not chunks:
            return "No relevant documentation was found."

        return self.generate(query, chunks)


def answer_dataset(
    generator: Generator,
    student_search_results_path: str | Path,
    save_directory: str | Path,
) -> StudentSearchResultsAndAnswer:
    input_path = Path(student_search_results_path)

    with input_path.open(encoding="utf-8") as file:
        data = json.load(file)

    student_results = StudentSearchResults.model_validate(data)

    answers = []

    for result in tqdm(
        student_results.search_results,
        desc="Generating answers",
    ):
        chunks = generator.get_chunks(result.retrieved_sources)

        if chunks:
            answer = generator.generate(result.question, chunks)
        else:
            answer = "No retrieved source content was found."

        answers.append(
            MinimalAnswer(
                question_id=result.question_id,
                question=result.question,
                retrieved_sources=result.retrieved_sources,
                answer=answer,
            )
        )

    output = StudentSearchResultsAndAnswer(
        search_results=answers,
        k=student_results.k,
    )

    save_directory = Path(save_directory)
    save_directory.mkdir(parents=True, exist_ok=True)

    output_path = save_directory / input_path.name

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            output.model_dump(mode="json"),
            file,
            indent=4,
            ensure_ascii=False,
        )

    return output
