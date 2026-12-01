from src.generate import generate_answer
from src.retrieve import retrieve_chunks
from src.rewrite import generate_queries


def answer_query(query: str, k: int = 5) -> dict:
    """Single-query RAG: retrieve chunks, then generate an answer from them."""
    chunks = retrieve_chunks(query, k=k)
    answer = generate_answer(query, chunks)
    return {"query": query, "chunks": chunks, "answer": answer}


def expand_query(query: str, n: int = 4) -> dict:
    """Generate N alternative queries. Does not retrieve or answer."""
    variants = generate_queries(query, n=n)
    return {"query": query, "rewrites": variants}
