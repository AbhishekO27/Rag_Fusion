from src.llm import chat


ANSWER_SYSTEM = """You are a careful research assistant.
Answer ONLY using the provided source chunks.
If the chunks do not contain enough information, say so clearly.
Cite sources inline like [source, chunk N].
Do not invent facts that are not in the chunks."""


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata") or {}
        source = meta.get("source", "unknown")
        idx = meta.get("chunk_index", i - 1)
        blocks.append(f"[Chunk {i} | {source} | chunk {idx}]\n{chunk['text']}")
    return "\n\n".join(blocks)


def generate_answer(query: str, chunks: list[dict]) -> str:
    if not chunks:
        return "No documents are indexed yet, so I cannot retrieve any chunks to answer from."

    user = (
        f"Question:\n{query}\n\n"
        f"Source chunks:\n{format_context(chunks)}\n\n"
        "Write a concise, grounded answer."
    )
    return chat(ANSWER_SYSTEM, user, temperature=0.1)
