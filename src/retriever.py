
import json
import time
from pathlib import Path

from src.models import Chunk, MinimalSource
from src.BM25 import BM25


class Retriever:
    def __init__(self, chunks_path: str | Path) -> None:
        self.chunks_path = Path(chunks_path)

        # Load saved chunks
        with open(self.chunks_path, encoding="utf-8") as file:
            data = json.load(file)

        # Rebuild Chunk objects from the JSON data
        self.chunks = [
            Chunk.model_validate(item)
            for item in data
        ]

        # Build BM25 index
        start = time.perf_counter()
        self.bm25 = BM25(self.chunks)
        elapsed = time.perf_counter() - start

        print(f"BM25 built in {elapsed:.4f} seconds")

    def search(
        self,
        query: str,
        k: int
    ) -> list[MinimalSource]:

        # Get the top-k matching chunks
        results = self.bm25.search(query, k)

        sources = []

        for doc_id, score in results:
            chunk = self.chunks[doc_id]

            # Keep only the source metadata
            source = MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index
            )

            sources.append(source)

        return sources
