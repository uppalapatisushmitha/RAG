import streamlit as st
from app import model

st.set_page_config(page_title="RAG", layout="wide")
st.title("Ask Questions from all the PDFs")

with st.sidebar:
    st.subheader("Retrieval Settings")
    k = st.slider("Top-K after rerank", 1, 10, 5)
    score_threshold = st.slider("Min relevance (0=loose, 1=strict)", 0.0, 1.0, 0.7, 0.01)
    use_multi = st.checkbox("Multi-query expansion", True)
    n_queries = st.slider("# paraphrases", 1, 6, 3)
    use_bm25 = st.checkbox("Hybrid with BM25 (sparse)", True)
    bm25_weight = st.slider("Hybrid weight: BM25 vs Dense", 0.0, 1.0, 0.35, 0.05)
    use_reranker = st.checkbox("Cross-encoder reranking", True)
    reranker_model = st.text_input("Cross-encoder model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    max_context_chars = st.slider("Max context size (chars)", 2000, 20000, 8000, 500)
    show_sources = st.checkbox("Show retrieved sources", True)

query = st.text_input("Ask a question:")

if st.button("Answer") and query:
    with st.spinner("Searching and generating answer"):
        cfg = {
            "k": k,
            "score_threshold": score_threshold,
            "use_multi": use_multi,
            "n_queries": n_queries,
            "use_bm25": use_bm25,
            "bm25_weight": bm25_weight,
            "use_reranker": use_reranker,
            "reranker_model": reranker_model,
            "max_context_chars": max_context_chars,
        }
        result = model(query, cfg)

        st.markdown("### Answer:")
        st.success(result["answer"])

        if show_sources and result.get("sources"):
            st.markdown("### Sources:")
            for i, s in enumerate(result["sources"], 1):
                with st.expander(
                    f"S{i}: {s.get('filename', '?')} | page {s.get('page', '?')} | score={s.get('score','?'):.3f}"
                ):
                    st.write(s.get("snippet", ""))
