# QueryLeaf

**Intelligent Academic PDF Ingestion, Subject Classification, Multi-Mode Search, and Evidence-Grounded Q&A**

![React](https://img.shields.io/badge/React-18.3-0284C7?style=flat-square&logo=react&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-6.0-646CFF?style=flat-square&logo=vite&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-0F172A?style=flat-square&logo=flask&logoColor=white)
![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL%20%2B%20Storage-3ECF8E?style=flat-square&logo=supabase&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0284C7?style=flat-square)
![Groq](https://img.shields.io/badge/Groq-Grounded%20Q%26A-F55036?style=flat-square)

QueryLeaf is a full-stack research workspace for uploading academic PDFs (up to 20 MB), automatically classifying papers across 26 academic fields, searching across passages by meaning or exact keywords, and asking natural-language questions answered strictly from your uploaded documents with clickable page citations.

---

## Key Features

- **PDF Ingestion & Dual-Representation Chunking:** Extracts page-by-page text and metadata with PyMuPDF, detects scanned PDFs without selectable text, and splits documents into overlapping passages—preserving both original readable text and NLTK-preprocessed text for fast keyword matching.
- **Automated Academic Classification:** Classifies uploaded PDFs and pasted research abstracts into 26 academic fields across 4 domains using a TF-IDF + LinearSVC model, presenting softmax match percentages and flagging interdisciplinary or out-of-domain inputs as **Low Confidence**.
- **Three-Mode Search:**
  - **Keyword Search (BM25):** Exact term matching over NLTK-cleaned passages using `BM25Okapi`.
  - **Semantic Search (FAISS):** Meaning-based vector similarity using pretrained `intfloat/e5-small-v2` (384-dim, L2-normalized) embeddings and `faiss.IndexFlatIP`.
  - **Hybrid Search (RRF / Weighted):** Combines Semantic and Keyword rankings via Reciprocal Rank Fusion (`k=60`) or configurable weighted fusion.
- **Grounded Research Assistant:** Retrieves top-k passages via Hybrid Search, formats structured Markdown answers (tables, bold highlights, and lists) via Groq, attaches clickable inline citations (`[1]`, `[2]`) linked to exact document pages, and refuses to guess when the uploaded documents lack sufficient evidence.
- **Dashboard Analytics & Scoping:** Displays live library metrics, document category distribution, recent uploads, and single-document or full-library filtering across Search and the Research Assistant.

---

## Architecture & Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend** | React 18, Vite 6, Tailwind CSS, React Router, Chart.js, `react-markdown`, `remark-gfm`, Lucide Icons | Responsive Light Blue SaaS workspace (`LandingPage`, `Dashboard`, `My Documents`, `Search`, `Classification`, `Research Assistant`, `Settings`) |
| **Backend API** | Python, Flask 3, Flask-CORS | REST API (`backend/app/routes/*`), synchronous PDF pipeline, classification, search, and RAG orchestration |
| **Database & Storage** | Supabase PostgreSQL (`pgvector`) + Supabase Storage | Persistent storage for private PDFs (`documents` bucket), pages, chunks, 384-dim embeddings, and classification results |
| **Search & Indexing** | `sentence-transformers` (`intfloat/e5-small-v2`), `faiss-cpu`, `rank-bm25`, NLTK | Local CPU-friendly vector & keyword indexes (`backend/data/indexes/`) automatically synced from Supabase |
| **Classification** | `scikit-learn` (TF-IDF + LinearSVC) | 26-field, 4-domain OpenAlex V2 research classifier |
| **LLM Synthesis** | Groq Python SDK | Single-turn, evidence-only answer synthesis with strict citation enforcement |

---

## Project Structure

```text
Document-Classification/
├── backend/
│   ├── app/
│   │   ├── routes/          # Flask blueprints (health, documents, search, classification, openalex, assistant)
│   │   ├── services/        # Supabase, PyMuPDF, NLTK, E5 embeddings, FAISS, BM25, Hybrid RRF, OpenAlex, Groq RAG
│   │   ├── utils/           # Error handling, validators
│   │   ├── __init__.py      # create_app() factory + startup index sync
│   │   └── config.py        # Environment-driven Flask configuration
│   ├── data/                # Local FAISS/BM25 indexes and classification artifacts
│   ├── migrations/          # Supabase PostgreSQL SQL migrations (001–003)
│   ├── ml/                  # Offline dataset preparation, training, and evaluation scripts
│   ├── tests/               # Backend pytest suite (186 tests)
│   ├── .env.example
│   ├── requirements.txt
│   └── run.py               # Flask entry point (use_reloader=False)
├── frontend/
│   ├── public/              # Static assets (logo, hero slideshow imagery)
│   ├── src/
│   │   ├── components/      # Layout, common UI, document modals, search cards, classification & RAG components
│   │   ├── pages/           # LandingPage, DashboardPage, DocumentsPage, SearchPage, ClassificationPage, AssistantPage, SettingsPage
│   │   ├── services/        # API client (api.js) and domain service modules
│   │   ├── utils/           # Formatters, category colors, navigation, presentation & assistant helpers
│   │   ├── App.jsx          # Router configuration
│   │   └── main.jsx
│   ├── tests/               # Frontend Node unit tests (12 tests)
│   ├── .env.example
│   ├── package.json
│   ├── vercel.json          # SPA rewrite rules for Vercel
│   └── vite.config.js
├── QueryLeaf_Project_Report.pdf
└── README.md
```

---

## Environment Variables

### Backend (`backend/.env`)

Copy `backend/.env.example` to `backend/.env` and fill in your credentials (never commit `backend/.env`):

```env
FLASK_APP=run.py
FLASK_ENV=development
FLASK_DEBUG=1
HOST=127.0.0.1
PORT=5000

CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
MAX_UPLOAD_SIZE_MB=20
EMBEDDING_MODEL=intfloat/e5-small-v2

SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your-service-role-key-here
SUPABASE_STORAGE_BUCKET=documents
SUPABASE_SIGNED_URL_EXPIRES_IN=300

GROQ_API_KEY=your-groq-api-key-here
GROQ_MODEL=llama-3.1-8b-instant
GROQ_TIMEOUT_SECONDS=30
GROQ_MAX_TOKENS=2048
GROQ_TEMPERATURE=0.2
GROQ_REASONING_EFFORT=low
GROQ_REASONING_FORMAT=hidden

RAG_MAX_QUESTION_CHARS=2000
RAG_MAX_CONTEXT_CHARS=12000
RAG_MAX_TOP_K=10
RAG_DEFAULT_TOP_K=5

OPENALEX_ACTIVE_MODEL=v2
```

### Frontend (`frontend/.env`)

Copy `frontend/.env.example` to `frontend/.env`:

```env
VITE_API_URL=http://127.0.0.1:5000
```

---

## Local Setup & Running

### Prerequisites
- **Python 3.11**
- **Node.js 18+ & npm**
- A **Supabase** project with migrations from `backend/migrations/` applied and a private Storage bucket named `documents`
- A **Groq API key** for the Research Assistant

### 1. Windows (PowerShell)

**Backend:**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit backend\.env with your SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, and GROQ_API_KEY
python run.py
```

**Frontend (in a new terminal):**
```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

### 2. macOS / Linux

**Backend:**
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit backend/.env with your SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, and GROQ_API_KEY
python run.py
```

**Frontend (in a new terminal):**
```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Once both servers are running:
- Frontend UI: `http://localhost:5173`
- Backend Health Check: `http://127.0.0.1:5000/api/health`

### Running Tests

```powershell
# Backend tests (from backend/)
.\.venv\Scripts\python.exe -m pytest -p no:faulthandler -q

# Frontend unit tests & production build (from frontend/)
node --test tests/assistant.test.mjs tests/openalexPresentation.test.mjs
npm run build
```

---

## Deployment Notes

- **Frontend on Vercel:**
  - Set the Vercel **Root Directory** to `frontend`.
  - Set `VITE_API_URL` in Vercel Environment Variables to `https://<your-backend-domain>` (without `/api` or a trailing slash).
  - `frontend/vercel.json` is configured with SPA rewrites (`/(.*) -> /index.html`) so client-side routes work on direct loads and refreshes.
- **Backend on a Container Host:**
  - Run Flask behind Gunicorn with a single worker (`-w 1`) so the in-memory embedding model, FAISS index, and BM25 index stay consistent in one process:
    ```bash
    gunicorn -w 1 -b 0.0.0.0:$PORT "app:create_app()"
    ```
  - Set `CORS_ORIGINS` to your deployed Vercel URL (e.g., `https://your-app.vercel.app`) and keep Supabase (`SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`) and `GROQ_API_KEY` in the container host's secret environment variables.

---

## Troubleshooting

- **Missing environment variables / Retrieval Unavailable:** Confirm `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_STORAGE_BUCKET=documents`, and `GROQ_API_KEY` are set in `backend/.env`. Restart `python run.py` so startup index synchronization rebuilds the local FAISS and BM25 indexes from Supabase.
- **CORS errors in browser:** Ensure the frontend origin (e.g., `http://localhost:5173` locally or `https://your-app.vercel.app` in production) is listed in `CORS_ORIGINS` in `backend/.env` without trailing slashes.
- **VS Code Port Forwarding / Remote Demos:** If sharing `5173` via VS Code Port Forwarding, also forward port `5000`, set `VITE_API_URL` to the forwarded port `5000` URL (without `/api` or trailing slash), and add the forwarded port `5173` origin to `CORS_ORIGINS`.
#   d o c - c l a s s i f i c a t i o n  
 #   d o c - c l a s s i f i c a t i o n  
 