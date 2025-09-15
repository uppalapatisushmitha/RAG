import os
from pathlib import Path
from dotenv import load_dotenv
from typing import List, Dict, Any
import hashlib

from langchain_community.vectorstores import Qdrant
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
from qdrant_client.http import models as rest
from qdrant_client import QdrantClient
import google.generativeai as genai
from sentence_transformers import CrossEncoder


load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model_name = "BAAI/bge-large-en"
docs_path = Path("docs")



all_docs = []
for pdf_file in docs_path.glob("*.pdf"):
    try:
        loader = PyPDFLoader(str(pdf_file))
        docs = loader.load()
    except Exception:
        docs = []

    if not docs:
        print(f"[INFO] Falling back to OCR for {pdf_file.name}")
        loader = UnstructuredPDFLoader(str(pdf_file), mode="elements")
        docs = loader.load()

    for d in docs:
        d.metadata["filename"] = pdf_file.name
    all_docs.extend(docs)

print(f" Loaded {len(all_docs)} documents from {len(list(docs_path.glob('*.pdf')))} PDFs")


text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(all_docs)
print(f" After splitting: {len(texts)} chunks")
if not texts:
    raise ValueError(" No text chunks found")


embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

client = QdrantClient(url="http://localhost:6333")
collection_name = "Qdrant_collection"

collections = client.get_collections().collections
if not any(c.name == collection_name for c in collections):
    client.create_collection(
        collection_name=collection_name,
        vectors_config=rest.VectorParams(
            size=embeddings.client.get_sentence_embedding_dimension(),
            distance=rest.Distance.COSINE,
        ),
    )
    print(f"[INFO] Created new Qdrant collection: {collection_name}")
else:
    print(f"[INFO] Using existing collection: {collection_name}")

qdrant = Qdrant(
    client=client,
    collection_name=collection_name,
    embeddings=embeddings,
)

def generate_id(doc):
    key = f"{doc.metadata.get('filename','')}-{doc.metadata.get('page','')}-{doc.page_content}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()

ids = [generate_id(doc) for doc in texts]

try:
    existing = client.count(collection_name).count
except Exception:
    existing = 0

qdrant.add_documents(texts, ids=ids)

try:
    after = client.count(collection_name).count
except Exception:
    after = existing + len(texts)

new_added = max(0, after - existing)
updated = len(texts) - new_added

print(f"[INFO] Inserted {new_added} new chunks, Updated {updated} chunks, Total in {collection_name}: {after}")

bm25 = BM25Retriever.from_documents(texts)
bm25.k = 20

_cross_encoder = None


def _expand_queries(query: str, n: int) -> List[str]:
    try:
        prompt = (
            f"Generate {n} diverse paraphrases that preserve the meaning of this query.\n"
            "Return one per line, without numbering.\n\nQuery:\n" + query
        )
        out = genai.GenerativeModel("models/gemini-1.5-flash").generate_content(prompt)
        lines = [l.strip("- ") for l in out.text.splitlines() if l.strip()]
        uniq = []
        for l in lines:
            if l not in uniq:
                uniq.append(l)
            if len(uniq) >= n:
                break
        return uniq if uniq else [query]
    except Exception:
        return [query]


def _dense_search(query: str, k: int, score_threshold: float):
    results = qdrant.similarity_search_with_relevance_scores(
        query, k=k, score_threshold=score_threshold or None
    )
    return results

def _sparse_search(query: str, k: int):
    docs = bm25.get_relevant_documents(query)
    ranked = []
    for rank, d in enumerate(docs[:k], start=1):
        score = 1.0 / (rank + 1)
        ranked.append((d, score))
    return ranked

def _rrf_fuse(dense, sparse, w_sparse: float):
    def _key(doc):
        return (doc.metadata.get("source"), doc.metadata.get("page"), doc.metadata.get("filename"))

    scores = {}
    for i, (d, s) in enumerate(dense):
        scores.setdefault(_key(d), {"doc": d, "score": 0.0})
        scores[_key(d)]["score"] += (1.0 / (i + 1)) * (1 - w_sparse)
    for i, (d, s) in enumerate(sparse):
        scores.setdefault(_key(d), {"doc": d, "score": 0.0})
        scores[_key(d)]["score"] += (1.0 / (i + 1)) * w_sparse
    merged = [(v["doc"], v["score"]) for v in scores.values()]
    merged.sort(key=lambda x: x[1], reverse=True)
    return merged


def _rerank(docs_scored: list, query: str, reranker_model: str) -> list:
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(reranker_model)
    pairs = [(query, d.page_content) for d, _ in docs_scored]
    if not pairs:
        return docs_scored
    scores = _cross_encoder.predict(pairs)
    reranked = [(doc, float(score)) for (doc, _), score in zip(docs_scored, scores)]
    reranked.sort(key=lambda x: x[1], reverse=True)
    return reranked


def _answer_with_citations(query: str, context: str) -> str:

    prompt = f"""
You are given the top 5 most relevant passages retrieved for a question. 
Write a detailed, comprehensive answer. 
cite with [S1], [S2] citations.

Question:
{query}

Top 5 Sources:
{context}

Final Answer:
"""

    llm = genai.GenerativeModel("models/gemini-1.5-flash")
    resp = llm.generate_content(prompt)
    return resp.text.strip()



def model(query: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    k = 5  # always take top 5
    score_threshold = float(cfg.get("score_threshold", 0.15))
    use_multi = bool(cfg.get("use_multi", True))
    n_queries = int(cfg.get("n_queries", 3))
    use_bm25 = bool(cfg.get("use_bm25", True))
    bm25_weight = float(cfg.get("bm25_weight", 0.35))
    use_reranker = bool(cfg.get("use_reranker", True))
    reranker_model = cfg.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    subqs = [query]
    if use_multi:
        subqs = list({q for q in _expand_queries(query, n_queries) + [query]})

    dense_all, sparse_all = [], []
    for q in subqs:
        dense_all.extend(_dense_search(q, k=max(10, k * 2), score_threshold=score_threshold))
        if use_bm25:
            sparse_all.extend(_sparse_search(q, k=max(10, k * 2)))

    if use_bm25:
        fused = _rrf_fuse(dense_all, sparse_all, w_sparse=bm25_weight)
    else:
        fused = dense_all

    seen, dedup = set(), []
    for d, s in fused:
        key = (d.metadata.get("source"), d.metadata.get("page"), d.metadata.get("filename"))
        if key not in seen:
            seen.add(key)
            dedup.append((d, s))

    if use_reranker:
        dedup = _rerank(dedup, query, reranker_model)

    ranked = dedup[:k]
    answer = _answer_with_citations(query, ranked)

    sources = [
        {
            "id": f"S{i}",
            "page": d.metadata.get("page", "?"),
            "score": float(s),
            "snippet": d.page_content[:600],
            "filename": d.metadata.get("filename", "unknown"),
        }
        for i, (d, s) in enumerate(ranked, 1)
    ]

    return {"answer": answer, "sources": sources}


get_answer = lambda q: model(q, {"k": 5})
db = qdrant
