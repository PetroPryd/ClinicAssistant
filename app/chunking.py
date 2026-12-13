from dataclasses import dataclass


@dataclass
class Chunk:
    source: str
    heading: str
    text: str


def _split_title(markdown: str) -> tuple[str, list[str]]:
    """Return the '# Title' line (without '# ') and the remaining lines."""
    lines = markdown.strip().splitlines()
    if lines and lines[0].startswith("# "):
        return lines[0][2:].strip(), lines[1:]
    return "", lines


def chunk_by_heading(source: str, markdown: str) -> list[Chunk]:
    """One chunk per '## ' section. Text before the first section becomes 'Introduction'."""
    title, lines = _split_title(markdown)

    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for line in lines:
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)

    chunks = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if body:  # skip empty sections
            text = f"{title}\n## {heading}\n{body}"
            chunks.append(Chunk(source=source, heading=heading, text=text))
    return chunks


def chunk_fixed(source: str, markdown: str, size: int = 80, overlap: int = 20) -> list[Chunk]:
    """Windows of `size` words; each window repeats the last `overlap` words of the previous one."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    title, lines = _split_title(markdown)
    words = " ".join(lines).split()

    chunks = []
    step = size - overlap
    for start in range(0, len(words), step):
        window = words[start:start + size]
        chunks.append(Chunk(source=source, heading="", text=f"{title}\n{' '.join(window)}"))
        if start + size >= len(words):
            break
    return chunks
