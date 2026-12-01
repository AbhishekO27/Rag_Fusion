from src.config import TOP_K
from src.store import get_collection


def retrieve_chunks(query: str, k: int = TOP_K) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []

    result = collection.query(
        query_texts=[query],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    documents = result["documents"][0] if result["documents"] else []
    metadatas = result["metadatas"][0] if result["metadatas"] else []
    distances = result["distances"][0] if result["distances"] else []
    ids = result["ids"][0] if result["ids"] else []

    for i, text in enumerate(documents):
        distance = distances[i] if i < len(distances) else None
        chunks.append(
            {
                "id": ids[i] if i < len(ids) else f"chunk-{i}",
                "text": text,
                "metadata": metadatas[i] if i < len(metadatas) else {},
                "distance": distance,
                "score": None if distance is None else 1 - distance,
            }
        )
    return chunks
