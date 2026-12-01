from pathlib import Path

from src.chunking import load_document, split_text
from src.store import add_chunks, reset_collection


def ingest_file(path: Path, *, replace_index: bool = False) -> dict:
    if replace_index:
        reset_collection()

    text = load_document(path)
    if not text.strip():
        raise ValueError(f"No text could be extracted from {path.name}")

    chunks = split_text(text, source=path.name)
    n = add_chunks(chunks)
    return {"source": path.name, "chunks": n}


def ingest_files(paths: list[Path], *, replace_index: bool = False) -> list[dict]:
    results = []
    for i, path in enumerate(paths):
        results.append(ingest_file(path, replace_index=replace_index and i == 0))
    return results
