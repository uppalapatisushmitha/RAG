📘 RAG PDF QA with Qdrant, Gemini, and Streamlit

This project implements a Retrieval-Augmented Generation (RAG) system that allows you to ask questions across multiple PDFs. It combines dense retrieval (Qdrant + BGE embeddings), sparse retrieval (BM25), query expansion (Gemini), and cross-encoder reranking for high-quality answers with citations.

🚀 Features

📂 Load multiple PDFs from docs/ folder

🔎 Hybrid search: Dense (Qdrant) + Sparse (BM25)

♻️ Multi-query expansion via Google Gemini

⚖️ Reciprocal Rank Fusion (RRF) for hybrid scoring

🎯 Cross-encoder reranking with sentence-transformers

📝 Answer generation with citations [S1], [S2]

🖥️ Interactive Streamlit UI


📂 Project Structure
.
├── app.py          # Core RAG logic (retrieval + reranking + answering)
├── ui.py           # Streamlit frontend
├── requirements.txt
├── docs/           # Place your PDFs here
└── README.md

⚙️ Installation
1. Clone the repo
git clone https://github.com/your-username/rag-pdf-qa.git
cd rag-pdf-qa

2. Create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

3. Install dependencies
pip install -r requirements.txt

🔑 Environment Variables

Create a .env file in the project root:

GOOGLE_API_KEY=your_gemini_api_key


Get your API key from Google AI Studio
.

Ensure Qdrant is running locally (default: http://localhost:6333).

▶️ Running the App

Start Qdrant (Docker):

docker run -p 6333:6333 qdrant/qdrant


Launch the Streamlit app:

streamlit run ui.py


Upload your PDFs into the docs/ folder.

Open http://localhost:8501
 in your browser.

🖥️ Streamlit UI

Adjust retrieval settings in the sidebar:

Top-K after rerank

BM25 hybrid weight

Use multi-query expansion

Cross-encoder reranking model

Ask a question in the input box.

Get:

✅ Answer generated with context

📖 Sources (expandable snippets from PDFs)
