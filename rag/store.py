"""Chunk storage: in memory (tests, demos) or PostgreSQL + pgvector."""
import numpy as np

from .chunking import Chunk


class MemoryStore:
    def __init__(self):
        self._rows: dict[str, tuple[Chunk, np.ndarray]] = {}

    def replace_source(self, source: str, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self._rows = {k: v for k, v in self._rows.items() if v[0].source != source}
        for chunk, vector in zip(chunks, vectors):
            self._rows[chunk.id] = (chunk, vector)

    def all_chunks(self) -> list[Chunk]:
        return [chunk for chunk, _ in self._rows.values()]

    def vector_search(self, query: np.ndarray, limit: int) -> list[str]:
        ranked = sorted(self._rows.items(), key=lambda kv: -float(kv[1][1] @ query))
        return [key for key, _ in ranked[:limit]]


class PgStore:
    def __init__(self, url: str, dim: int):
        import psycopg

        self._connect = lambda: psycopg.connect(url)
        with self._connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS chunks (id text PRIMARY KEY, source text NOT NULL, "
                f"section text NOT NULL, body text NOT NULL, embedding vector({int(dim)}) NOT NULL)"
            )

    def replace_source(self, source: str, chunks: list[Chunk], vectors: np.ndarray) -> None:
        with self._connect() as conn:  # one transaction
            conn.execute("DELETE FROM chunks WHERE source = %s", (source,))
            for c, v in zip(chunks, vectors):
                conn.execute("INSERT INTO chunks VALUES (%s, %s, %s, %s, %s::vector)",
                             (c.id, c.source, c.section, c.text, _literal(v)))

    def all_chunks(self) -> list[Chunk]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, source, section, body FROM chunks ORDER BY id").fetchall()
        return [Chunk(*row) for row in rows]

    def vector_search(self, query: np.ndarray, limit: int) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s",
                                (_literal(query), limit)).fetchall()
        return [row[0] for row in rows]


def _literal(vector: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.7f}" for x in vector) + "]"
