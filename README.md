# JourneyGraph — Customer Journey GraphRAG

A temporal **Customer Journey Intelligence** system that models e-commerce clickstream behavior as a heterogeneous **NetworkX** graph (`User → Session → Event → Product`) and compares **path-aware GraphRAG** side-by-side against a **Naive Vector RAG** baseline via **FastAPI** and **Streamlit**.

---

## Key Capabilities

- **Temporal Behavior Graph:** Models 5,000+ users, 800+ products, 20,000+ sessions, and 85,000+ clickstream events with `STARTED`, `CONTAINS`, `NEXT`, and `INVOLVES` edges.
- **Path-Aware GraphRAG Retrieval:** Traverses event sequences (`A → B → C`), cohort attributes (high-LTV vs. low-LTV, churned vs. converted), and category exit funnels.
- **Side-by-Side Baseline Comparison:** Evaluates GraphRAG against a **FAISS + `all-MiniLM-L6-v2`** Naive RAG pipeline on temporal order, structural aggregation, and answer quality.
- **Interactive Analytics Console:** Streamlit dashboard for running product/analytics queries, filtering by category, and inspecting retrieved graph paths vs. vector chunks.

---

## How It Works

```
Synthetic Clickstream (generate_data.py)
        │
        ├──▶ Heterogeneous Graph (build_graph.py) ──▶ Graph Traversal (retrieval.py) ──┐
        │                                                                                ├──▶ LLM / Context Synthesis (llm.py)
        └──▶ Session Text Chunks ──▶ MiniLM + FAISS (naive_rag.py) ──────────────────────┘
```

1. **Data & Graph Construction (`src/generate_data.py`, `src/build_graph.py`):** Generates realistic user segments, sessions, and clickstream events (`page_view`, `search`, `click`, `add_to_cart`, `purchase`, `exit`) and builds a serialized NetworkX graph (`graph/journey_graph.pkl`).
2. **Dual Retrieval (`src/retrieval.py`, `src/naive_rag.py`):** Routes analytical questions through graph path traversal and FAISS semantic search in parallel.
3. **Synthesis & API (`src/llm.py`, `src/api.py`, `src/app.py`):** Synthesizes product insights via Groq (`llama-3.1-8b-instant`, with a local context fallback when no API key is set) and serves both methods in Streamlit.

---

## Project Structure

```text
02_customer_journey_graphrag/
├── src/
│   ├── generate_data.py   # Synthetic e-commerce clickstream generator
│   ├── build_graph.py     # NetworkX temporal behavior graph builder
│   ├── retrieval.py       # Path-aware GraphRAG traversal queries
│   ├── naive_rag.py       # Sentence-Transformers + FAISS baseline
│   ├── llm.py             # Groq Llama 3.1 synthesis (with local fallback)
│   ├── api.py             # FastAPI REST backend
│   └── app.py             # Streamlit comparison dashboard
├── data/                  # Generated CSVs (users, products, events)
├── graph/                 # Cached graph & FAISS index (.pkl)
├── Dockerfile             # Containerized deployment
└── start.sh               # Combined API + Streamlit launcher
```

---

## Quickstart

### 1. Install Dependencies

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

### 2. Configure Environment (Optional)

Copy `.env.example` to `.env` and add your Groq API key for LLM synthesis (if omitted, the API still runs and returns retrieved journey context directly):

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Generate Data, Build Graph & Run

```bash
python -m src.generate_data
python -m src.build_graph

# Terminal 1: FastAPI backend
uvicorn src.api:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit UI
streamlit run src/app.py --server.port 7860
```

Open `http://127.0.0.1:7860` for the UI and `http://127.0.0.1:8000/docs` for the API docs.

---

## Tech Stack

- **Graph & Retrieval:** NetworkX, FAISS, Sentence-Transformers (`all-MiniLM-L6-v2`), Pandas, NumPy
- **Backend & UI:** FastAPI, Uvicorn, Pydantic, Streamlit, Groq SDK

---

## Author

- **Ayush Rathi** (M.Sc. Data Science, Manipal Academy of Higher Education)
- **GitHub:** [@Ayush-Rathi85](https://github.com/Ayush-Rathi85) · **LinkedIn:** [ayush-rathi04](https://www.linkedin.com/in/ayush-rathi04) · **Kaggle:** [ayushrathi47](https://www.kaggle.com/ayushrathi47)
