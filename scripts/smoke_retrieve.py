"""Ingest the sample file and print retrieved chunks (no LLM)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ingest import ingest_file
from src.retrieve import retrieve_chunks
from src.store import reset_collection

sample = ROOT / "data" / "sample" / "rag_overview.txt"
reset_collection()
info = ingest_file(sample, replace_index=True)
print("ingested", info)

chunks = retrieve_chunks("What is query rewriting in this prototype?", k=3)
for i, chunk in enumerate(chunks, start=1):
    print(f"\n--- chunk {i} score={chunk.get('score')} source={chunk['metadata'].get('source')} ---")
    print(chunk["text"][:400])
