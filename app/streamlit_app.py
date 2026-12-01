import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.config import TOP_K, UPLOAD_DIR
from src.ingest import ingest_file, ingest_files
from src.pipeline import answer_query, expand_query
from src.store import collection_count

st.set_page_config(page_title="Document RAG", page_icon="◈", layout="wide")

_CSS = (Path(__file__).parent / "styles.css").read_text(encoding="utf-8")
st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)


def _esc(text: str) -> str:
    return html.escape(text).replace("\n", "<br>")


def _chunks_html(chunks: list[dict]) -> str:
    cards = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata") or {}
        source = meta.get("source", "unknown")
        index = meta.get("chunk_index", "?")
        score = chunk.get("score")
        score_label = f"{score:.0%}" if isinstance(score, float) else "—"
        bar = ""
        if isinstance(score, float):
            width = max(6, min(100, round(score * 100)))
            bar = f'<div class="bar"><span style="--w:{width}%"></span></div>'
        cards.append(
            f'<article class="chunk" style="animation-delay:{i * 70}ms">'
            f'<div class="meta"><span>{_esc(str(source))} · chunk {_esc(str(index))}</span>'
            f'<span>{score_label} match</span></div>'
            f'<p>{_esc(chunk.get("text") or "")}</p>{bar}</article>'
        )
    return f'<div class="chunk-grid">{"".join(cards)}</div>'


def _rewrites_html(rewrites: list[str]) -> str:
    cards = []
    for i, rewrite in enumerate(rewrites, start=1):
        cards.append(
            f'<article class="rewrite" style="animation-delay:{i * 80}ms">'
            f'<div class="idx">0{i}</div><p>{_esc(rewrite)}</p></article>'
        )
    return f'<div class="rewrite-row">{"".join(cards)}</div>'


with st.sidebar:
    st.markdown("### Library")
    st.caption("Add PDFs or text, then ask against the local index.")
    uploaded = st.file_uploader(
        "Upload PDF or text",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    replace = st.checkbox("Replace existing index", value=False)
    if st.button("Ingest files", type="primary", disabled=not uploaded, use_container_width=True):
        paths = []
        for file in uploaded:
            dest = UPLOAD_DIR / file.name
            dest.write_bytes(file.getvalue())
            paths.append(dest)
        try:
            with st.spinner("Chunking and embedding…"):
                results = ingest_files(paths, replace_index=replace)
            st.toast("Index updated")
            st.success(", ".join(f"{r['source']} · {r['chunks']} chunks" for r in results))
        except Exception as exc:
            st.error(str(exc))

    if st.button("Load sample document", use_container_width=True):
        sample = ROOT / "data" / "sample" / "rag_overview.txt"
        try:
            with st.spinner("Embedding the sample…"):
                info = ingest_file(sample, replace_index=replace)
            st.toast("Sample indexed")
            st.success(f"{info['source']} · {info['chunks']} chunks")
        except Exception as exc:
            st.error(str(exc))

    st.metric("Chunks in index", collection_count())

st.markdown(
    """
    <section class="hero">
      <div>
        <p class="eyebrow">Single-query retrieval</p>
        <h1>Ground the answer<br><em>in the passage.</em></h1>
        <p class="lede">
          Search your documents with the question you typed, then read an answer written only from the chunks that came back.
          The second action drafts four alternate queries and stops there — it does not search them.
        </p>
        <div class="steps">
          <span>1 · Index a file</span>
          <span>2 · Retrieve and answer</span>
          <span>3 · Draft 4 queries, no search</span>
        </div>
      </div>
      <div class="radar" aria-hidden="true">
        <span class="ring outer"></span>
        <span class="ring"></span>
        <span class="sweep"></span>
        <span class="core"></span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

query = st.text_area(
    "Question",
    placeholder="What does this collection say about query rewriting?",
    height=110,
    label_visibility="collapsed",
    key="user_query",
)

col_a, col_b = st.columns(2)
with col_a:
    run_rag = st.button("Retrieve and answer", type="primary", disabled=not query.strip(), use_container_width=True)
with col_b:
    run_expand = st.button("Draft 4 queries", disabled=not query.strip(), use_container_width=True)

if run_rag:
    try:
        with st.spinner("Searching the index and writing an answer…"):
            result = answer_query(query.strip(), k=TOP_K)
        st.session_state.answer = result["answer"]
        st.session_state.chunks = result["chunks"]
        st.session_state.rag_error = ""
    except Exception as exc:
        st.session_state.rag_error = str(exc)

if run_expand:
    try:
        with st.spinner("Drafting four search variants…"):
            result = expand_query(query.strip(), n=4)
        st.session_state.rewrites = result["rewrites"]
        st.session_state.rewrite_error = ""
    except Exception as exc:
        st.session_state.rewrite_error = str(exc)

rag_error = st.session_state.get("rag_error") or ""
rewrite_error = st.session_state.get("rewrite_error") or ""
if rag_error:
    st.markdown(f'<div class="error-card">{_esc(rag_error)}</div>', unsafe_allow_html=True)
if rewrite_error:
    st.markdown(f'<div class="error-card">{_esc(rewrite_error)}</div>', unsafe_allow_html=True)

if st.session_state.get("answer"):
    st.markdown('<h2 class="section-title">Answer</h2>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="answer-card">{_esc(st.session_state.answer)}</div>',
        unsafe_allow_html=True,
    )
    chunks = st.session_state.get("chunks") or []
    st.markdown('<h2 class="section-title">Retrieved chunks</h2>', unsafe_allow_html=True)
    if chunks:
        st.markdown(
            '<p class="section-note">Ranked by similarity to your original question.</p>',
            unsafe_allow_html=True,
        )
        st.markdown(_chunks_html(chunks), unsafe_allow_html=True)
    else:
        st.info("The index has no matching chunks. Ingest a document first.")

if st.session_state.get("rewrites"):
    st.markdown('<h2 class="section-title">Four query drafts</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-note">Shown only. These variants are not sent to the retriever.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(_rewrites_html(st.session_state.rewrites), unsafe_allow_html=True)
