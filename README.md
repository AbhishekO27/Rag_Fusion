# Document RAG

Single-query retrieval-augmented generation over uploaded PDFs and text files, plus a separate step that rewrites the user question into **4 search variants**. Those variants are generated only — they are not used for retrieval yet.

## Setup

```powershell
cd C:\Rag_Fusion
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `OPENAI_API_KEY`. Any OpenAI-compatible endpoint works (`OPENAI_BASE_URL` + `OPENAI_MODEL`), including Groq or a local Ollama server.

## Run

```powershell
streamlit run app/streamlit_app.py
```

1. Upload a PDF/TXT (or start with `data/sample/rag_overview.txt`).
2. Click **Ingest**.
3. **Retrieve and answer** — embeds the original question, pulls similar chunks, answers from those chunks.
4. **Generate 4 queries** — LLM paraphrases of the question only. No extra searches.

## Layout

- `src/ingest.py` — load, chunk, embed, store in Chroma
- `src/retrieve.py` — top-k cosine search
- `src/generate.py` — answer grounded in retrieved chunks
- `src/rewrite.py` — produce 4 query variants
- `src/pipeline.py` — `answer_query` and `expand_query`
- `app/streamlit_app.py` — UI
