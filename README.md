---
title: Semantic Profile Recommendation
emoji: ✨
colorFrom: indigo
colorTo: cyan
sdk: docker
app_port: 7860
pinned: false
---

# Semantic Profile Recommendation System

An end-to-end AI/ML profile matching application that discovers compatible users across **100,000 profiles** using precomputed **Sentence Transformer embeddings**, deterministic **cosine similarity retrieval**, **Random Forest compatibility reranking**, and optional **Groq LLM** natural-language explanations.

> **Live Demo:** `[Deployment URL pending Hugging Face Spaces publish]`

---

## Key Features

- **Semantic Interest Retrieval:** Encodes multi-word user interests with `all-MiniLM-L6-v2` (384-dim L2-normalized vectors) and retrieves top matches using exact normalized dot-product search over **49,343 unique deduplicated `float16` vectors**.
- **Deterministic Tie-Breaking:** Ranks candidates by exact cosine similarity descending, breaking exact ties by `UserID` ascending for reproducible results across repeated queries.
- **Hybrid Compatibility Reranking:** Scores candidates with a Random Forest classifier using four pairwise features: `Semantic_Similarity`, `Interest_Overlap`, `Age_Difference`, and `Same_Country`.
- **Canonical Interest Parsing (0/100K Skew):** Exact taxonomy matching guarantees identical `Interest_Overlap` features between offline training and live inference.
- **Interactive Streamlit Dashboard:** Curated demo profiles, custom User ID lookup, random user picker, Top-N slider, Country & optional Age Range filters, aligned visual score bars, shared-interest badges, and an `About & Architecture` tab.
- **Resilient LLM Explanations:** Lazy Groq client initialization, per-item exception isolation, secret redaction, automatic fallback messages, and a toggle to skip LLM calls entirely.
- **REST API & Swagger Docs:** FastAPI backend with Pydantic response validation, HTTP `404`/`422` handling, and interactive `/docs`.
- **Reproducible Artifact Pipeline:** SHA-256 checksum verification via `artifact_manifest.json` and optional Hugging Face Hub download (`scripts/download_artifacts.py`).

---

## System Architecture

```text
[Offline — notebooks/data_analysis.ipynb]
SocialMediaUsersDataset.csv (100,000 profiles)
  → Clean & deduplicate interests, compute Age, drop Name/DOB
  → clean_users.csv (7.00 MB)
  → SentenceTransformer("all-MiniLM-L6-v2") → 384-dim float32 embeddings (153.60 MB)
  → Deduplicate 49,343 unique Clean_Interests & cast to float16
  → user_embeddings_dedup_f16.npz (38.30 MB, -75.1% storage)
  → Train RandomForestClassifier → random_forest_model.pkl (1.06 MB)

[Runtime — FastAPI + Streamlit in Docker]
User selects profile & filters in Streamlit (app.py, port 7860)
  → HTTP GET ${API_URL}/recommend/{user_id}?top_n=...&country=...&min_age=...&max_age=...&include_explanations=...
  → FastAPI (backend/main.py, 127.0.0.1:8000)
      → backend/recommender.py (cosine retrieval + deterministic tie-break + RF rerank >= 0.5)
      → backend/explainer.py (optional Groq LLM rationale with safe fallbacks)
  → JSON response rendered as ranked recommendation cards
```

---

## Technology Stack

| Layer | Technology | Role |
|---|---|---|
| **Frontend** | Streamlit (`1.61.1`) | Interactive dashboard, filters & architecture view |
| **Backend API** | FastAPI (`0.141.1`) + Uvicorn (`0.52.3`) | REST endpoints, Pydantic validation & Swagger docs |
| **Embeddings** | `all-MiniLM-L6-v2` *(offline)* | Precomputed 384-dim semantic interest vectors |
| **Retrieval** | NumPy (`2.5.2`) | Normalized BLAS dot-product search over dedup `float16` vectors |
| **Reranking** | Scikit-learn (`1.9.0`) Random Forest | Match probability prediction (`random_forest_model.pkl`) |
| **LLM Layer** | LangChain Groq (`1.1.3`) + Groq API | Natural-language match explanations (`qwen/qwen3.8-27b`) |
| **Artifact Mgmt** | Hugging Face Hub (`1.27.0`) + SHA-256 | Checksum-verified downloads (`artifact_manifest.json`) |
| **Deployment** | Docker (`python:3.12-slim`) | Dual-service container for Hugging Face Spaces (`port 7860`) |

---

## Local Installation & Execution

### 1. Create a virtual environment and install dependencies

```bash
python -m venv venv
# Windows PowerShell
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

*(Install `requirements-dev.txt` only if you want to run `notebooks/data_analysis.ipynb` or regenerate embeddings with `sentence-transformers`.)*

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in values as needed:

```bash
cp .env.example .env
```

| Variable | Default | Required | Description |
|---|---|---|---|
| `GROQ_API_KEY` | *(empty)* | No | Groq API key for AI explanations. Recommendations still work via graceful fallback when unset. |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | No | Active Groq chat model ID. |
| `API_URL` | `http://127.0.0.1:8000` | No | Base URL Streamlit uses to reach FastAPI. |
| `REQUEST_TIMEOUT` | `45` | No | HTTP timeout (seconds) for Streamlit → FastAPI calls. |
| `ARTIFACTS_DIR` | `artifacts` | No | Local directory holding runtime artifacts (falls back to `data/` if unset and optimized `.npz` is absent). |
| `HF_HUB_REPO_ID` | *(empty)* | Docker / fresh setup | Hugging Face Dataset repo ID holding the 3 runtime artifacts (e.g., `username/repo-name`). |
| `HF_HUB_REPO_TYPE` | `dataset` | No | Hugging Face Hub repo type. |
| `HF_HUB_REVISION` | `main` | No | Branch/tag/commit in the HF Hub repo. |
| `HF_TOKEN` | *(empty)* | Private repos only | Read-only HF token for downloading artifacts from a private Dataset repo. |

### 3. Obtain & verify runtime artifacts

Large binary artifacts are intentionally excluded from GitHub. Either:
- Download verified artifacts from Hugging Face Hub:
  ```bash
  python scripts/download_artifacts.py
  ```
- Verify existing local artifacts offline:
  ```bash
  python scripts/download_artifacts.py --verify-only
  ```
- Or rebuild optimized artifacts locally from original files in `data/`:
  ```bash
  python scripts/optimize_artifacts.py
  ```

Every artifact (`clean_users.csv`, `random_forest_model.pkl`, `user_embeddings_dedup_f16.npz` — **46.36 MB total**) is verified against its expected size and SHA-256 digest in `artifact_manifest.json`.

### 4. Run the application (two terminals)

```bash
# Terminal 1 — FastAPI backend
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — Streamlit frontend
streamlit run app.py
```

Open `http://localhost:8501` for the web UI and `http://127.0.0.1:8000/docs` for Swagger API docs.

---

## Deployment on Hugging Face Spaces (Docker)

This repository includes a production `Dockerfile` (`python:3.12-slim`, non-root UID `1000`, `EXPOSE 7860`) and `start.sh` entrypoint that verifies/downloads artifacts, launches FastAPI internally on `127.0.0.1:8000`, waits for health check, and serves Streamlit publicly on `0.0.0.0:7860`.

1. Upload only the 3 optimized runtime files from `artifacts/` to a Hugging Face **Dataset** repository:
   - `clean_users.csv`
   - `random_forest_model.pkl`
   - `user_embeddings_dedup_f16.npz`
2. Create a Hugging Face **Space** with SDK **Docker** and connect/push this repository.
3. Configure **Variables** in Space Settings:
   - `HF_HUB_REPO_ID=<your-username>/<your-dataset-repo>`
   - `HF_HUB_REPO_TYPE=dataset`
   - `GROQ_MODEL=qwen/qwen3.8-27b`
4. Configure **Secrets** in Space Settings:
   - `GROQ_API_KEY=<your-groq-api-key>`
   - `HF_TOKEN=<read-only-token>` *(only if the Dataset repo is private)*

---

## Model Transparency Note

The Random Forest reranker was trained on four pairwise features (`Semantic_Similarity`, `Interest_Overlap`, `Age_Difference`, `Same_Country`) using a **synthetic heuristic compatibility label** (`0.50 * Semantic_Similarity + 0.30 * (Interest_Overlap / 5) + 0.20 * (1 - Age_Difference / 51) >= 0.75`) generated from the same dataset rather than real user interaction logs (clicks, messages, or mutual matches). Accordingly, offline classification accuracy reflects how closely the forest approximates that heuristic rule and should **not** be interpreted as real-world recommendation accuracy. Replacing the synthetic target with genuine engagement data and offline ranking metrics (NDCG@K, Recall@K) is the recommended next step for production use.

---

## Optimization Summary

| Metric | Original (`float32`) | Optimized (`dedup_f16`) | Change |
|---|---|---|---|
| Embeddings File Size | `153.60 MB` | `38.30 MB` | **`-75.1%`** |
| Total Runtime Artifacts | `161.66 MB` | `46.36 MB` | **`-71.3%`** |
| Max Top-5 Similarity Diff | baseline | `1.53 × 10⁻⁵` | near-exact parity |
| Pure Retrieval Latency | `~232 ms/query` | `~10.6 ms/query` | **`~21.9× faster`** |
| End-to-End Request Latency | `~251–291 ms/req` | `~30–36 ms/req` | **`~7–8× faster`** |
