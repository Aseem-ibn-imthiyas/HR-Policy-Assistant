import re
from typing import Any

import tiktoken

# Chunking configuration
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

# Approximate tokenizer for measuring chunk sizes.
# BGE-M3 uses its own tokenizer during embedding generation.
ENCODING = tiktoken.get_encoding("cl100k_base")


# English numbered headings, e.g.:
# 6.2 Annual and personal leave
ENGLISH_HEADING_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)*)(?:\.)?\s+([A-Z][^\n]*)$")

BULLET_PREFIXES = ("•", "-", "*")


def count_tokens(text: str) -> int:
    """Return the approximate number of tokens in text."""
    return len(ENCODING.encode(text))


def is_section_heading(line: str) -> bool:
    """Identify numbered English policy section headings."""

    line = line.strip()

    if not line:
        return False

    return bool(ENGLISH_HEADING_PATTERN.match(line))


def split_into_sections(text: str) -> list[dict[str, Any]]:
    """
    Split page text into numbered English policy sections.

    Text before the first numbered heading is preserved
    as an introductory section.
    """

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    sections = []
    current_lines = []
    current_heading = None

    def flush_section():
        nonlocal current_lines

        content = "\n".join(current_lines).strip()

        if content:
            sections.append(
                {
                    "heading": current_heading,
                    "text": content,
                }
            )

        current_lines = []

    for line in lines:
        line = line.strip()

        if is_section_heading(line):
            flush_section()

            current_heading = line
            current_lines.append(line)

        else:
            current_lines.append(line)

    flush_section()

    return sections


def split_into_paragraphs(text: str) -> list[str]:
    """
    Split section content into logical paragraphs.

    Blank lines and bullet boundaries identify paragraphs.
    Ordinary PDF line breaks are treated as wrapped text,
    not as sentence or paragraph boundaries.
    """

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    paragraphs = []
    current_lines = []

    def flush_paragraph():
        if current_lines:
            paragraph = " ".join(line.strip() for line in current_lines).strip()

            if paragraph:
                paragraphs.append(paragraph)

            current_lines.clear()

    for line in lines:
        line = line.strip()

        if not line:
            flush_paragraph()
            continue

        # Keep bullet items as separate logical paragraphs.
        if line.startswith(BULLET_PREFIXES):
            flush_paragraph()
            current_lines.append(line)
            flush_paragraph()
            continue

        current_lines.append(line)

    flush_paragraph()

    return paragraphs


def split_long_paragraph(
    paragraph: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split exceptionally long paragraphs into token-based parts."""

    tokens = ENCODING.encode(paragraph)

    parts = []
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))

        part = ENCODING.decode(tokens[start:end]).strip()

        if part:
            parts.append(part)

        if end == len(tokens):
            break

        start = end - chunk_overlap

    return parts


def get_overlap_paragraphs(
    paragraphs: list[str],
    chunk_overlap: int,
) -> list[str]:
    """Retain recent complete paragraphs within the overlap limit."""

    overlap = []
    total_tokens = 0

    for paragraph in reversed(paragraphs):
        paragraph_tokens = count_tokens(paragraph)

        if total_tokens + paragraph_tokens > chunk_overlap:
            break

        overlap.insert(0, paragraph)
        total_tokens += paragraph_tokens

    return overlap


def create_section_chunks(
    paragraphs: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """
    Group related paragraphs into section-aware chunks.

    Chunks are filled up to the configured token limit.
    Paragraph-level overlap preserves nearby context.
    """

    chunks = []
    current_paragraphs = []
    current_tokens = 0

    def flush_chunk():
        nonlocal current_paragraphs, current_tokens

        if current_paragraphs:
            chunks.append(" ".join(current_paragraphs).strip())

        current_paragraphs = []
        current_tokens = 0

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        paragraph_tokens = count_tokens(paragraph)

        # Handle paragraphs that exceed the chunk size.
        if paragraph_tokens > chunk_size:
            flush_chunk()

            chunks.extend(
                split_long_paragraph(
                    paragraph,
                    chunk_size,
                    chunk_overlap,
                )
            )

            continue

        required_tokens = paragraph_tokens

        if current_paragraphs:
            required_tokens += 1

        if current_tokens + required_tokens <= chunk_size:
            current_paragraphs.append(paragraph)
            current_tokens += required_tokens
            continue

        previous_paragraphs = current_paragraphs.copy()
        flush_chunk()

        # Retain complete trailing paragraphs as overlap.
        current_paragraphs = get_overlap_paragraphs(
            previous_paragraphs,
            chunk_overlap,
        )

        current_tokens = count_tokens(" ".join(current_paragraphs))

        while current_paragraphs and current_tokens + paragraph_tokens + 1 > chunk_size:
            current_paragraphs.pop(0)
            current_tokens = count_tokens(" ".join(current_paragraphs))

        current_paragraphs.append(paragraph)
        current_tokens = count_tokens(" ".join(current_paragraphs))

    flush_chunk()

    return chunks


def chunk_text(
    pages: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """
    Create English section-aware and paragraph-aware PDF chunks.

    Preserves document name and original physical PDF page numbers.
    Chunks never cross PDF page boundaries.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    chunks = []
    chunk_number = 1

    for page in pages:
        text = page["text"].strip()

        if not text:
            continue

        # Step 1: Identify English policy sections.
        sections = split_into_sections(text)

        # Step 2: Process each section independently.
        for section in sections:
            paragraphs = split_into_paragraphs(section["text"])

            section_chunks = create_section_chunks(
                paragraphs,
                chunk_size,
                chunk_overlap,
            )

            # Step 3: Preserve original document metadata.
            for content in section_chunks:
                chunks.append(
                    {
                        "chunk_id": f"chunk_{chunk_number:04d}",
                        "document_name": page["document_name"],
                        "page_number": page["page_number"],
                        "text": content,
                        "token_count": count_tokens(content),
                    }
                )

                chunk_number += 1

    return chunks
