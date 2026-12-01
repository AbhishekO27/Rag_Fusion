import json
import re

from src.config import REWRITE_COUNT
from src.llm import chat


REWRITE_SYSTEM = """You rewrite search queries for document retrieval.
Return ONLY a JSON array of strings.
Each string must be a distinct search query: different wording, synonyms, or a more specific angle.
Do not number them. Do not add explanations."""


def generate_queries(user_query: str, n: int = REWRITE_COUNT) -> list[str]:
    user = (
        f"Original question:\n{user_query}\n\n"
        f"Generate exactly {n} alternative search queries that could retrieve useful passages."
    )
    raw = chat(REWRITE_SYSTEM, user, temperature=0.4)
    queries = _parse_query_list(raw, n)
    if len(queries) < n:
        raise RuntimeError(f"Expected {n} queries, got {len(queries)}: {raw}")
    return queries[:n]


def _parse_query_list(raw: str, n: int) -> list[str]:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except json.JSONDecodeError:
        pass

    lines = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip().strip('"')
        if cleaned:
            lines.append(cleaned)
    return lines[:n]
