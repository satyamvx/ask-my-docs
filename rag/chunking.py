"""Heading-aware semantic chunking."""
import re
from dataclasses import dataclass
from pathlib import Path

from .text import sentences


@dataclass
class Chunk:
    id: str
    source: str
    section: str
    text: str


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def split_sections(text: str) -> list[tuple[str, str]]:
    sections, title, lines = [], "General", []
    for line in text.splitlines():
        heading = re.match(r"^#{1,6}\s+(.*)", line)
        if heading:
            sections.append((title, "\n".join(lines)))
            title, lines = heading.group(1).strip(), []
        else:
            lines.append(line)
    sections.append((title, "\n".join(lines)))
    return [(t, body) for t, body in sections if body.strip()]


def chunk_document(source: str, text: str, embedder, max_chars: int = 600,
                   similarity_floor: float = 0.05) -> list[Chunk]:
    """Cut at headings, at topic shifts between sentences, and at a size limit."""
    chunks: list[Chunk] = []
    for section, body in split_sections(text):
        parts = sentences(body)
        vectors = embedder.embed(parts)
        current = [parts[0]]
        for i in range(1, len(parts)):
            size = sum(map(len, current)) + len(parts[i])
            topic_shift = float(vectors[i] @ vectors[i - 1]) < similarity_floor and size > max_chars / 2
            if size > max_chars or topic_shift:
                chunks.append(Chunk(f"{source}#{len(chunks)}", source, section, " ".join(current)))
                current = current[-1:]  # one-sentence overlap
            current.append(parts[i])
        chunks.append(Chunk(f"{source}#{len(chunks)}", source, section, " ".join(current)))
    return chunks
