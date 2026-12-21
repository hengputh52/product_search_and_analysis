# Deployment Guide — Backend on Render + Frontend on Vercel

Deploy the **IR-only FastAPI backend** (`product_search_analysis/api/`) as a Docker Web Service on **Render**, and the **React + Vite frontend** (`frontend/`) on **Vercel**.

---

## Architecture

```text
Browser  ──►  Vercel (frontend/, React + Vite SPA)
                │  VITE_API_BASE_URL = https://<your-api>.onrender.com
                ▼
              Render (Docker Web Service, FastAPI /api/v1)
                ├── Positional Inverted Index (built offline in Docker from data/products_*.jsonl)
                ├── Saved IR Benchmarks (data/benchmark/benchmark_*.json)
                ├── SQLite Conversation History & IR Telemetry (data/api_store.db)
                └── Groq / OpenAI-compatible LLM API (streaming RAG answers)
```

---

## Step 1 — Push Deployment Files to GitHub

Commit and push the deployment files added to this repo:
- `Dockerfile`
- `.dockerignore`
- `requirements.prod.txt`
- `render.yaml`
- `frontend/vercel.json`

```bash
git add Dockerfile .dockerignore requirements.prod.txt render.yaml frontend/vercel.json product_search_analysis/config.py product_search_analysis/api/app.py DEPLOYMENT.md
git commit -m "Add Render and Vercel deployment configuration"
git push
```

---

## Step 2 — Deploy Backend on Render

### Option A: Blueprint (Recommended — uses `render.yaml`)
1. Go to [dashboard.render.com](https://dashboard.render.com) → **New +** → **Blueprint**.
2. Connect your GitHub repository (`product_search_and_analysis`) and select your branch (e.g., `main`).
3. Render reads [`render.yaml`](render.yaml) automatically and creates the **`shopbot-ir-api`** Docker web service (`plan: free`, health check `/api/v1/health`).
4. Fill in the prompted secret/custom environment variables:

| Environment Variable | Value | Notes |
|---|---|---|
| `OPENAI_API_KEY` | `gsk_...` *(or `sk-...`)* | Your Groq API key (or OpenAI API key) — **never commit it** |
| `LLM_PROVIDER` | `openai` | Pre-filled by `render.yaml` |
| `OPENAI_BASE_URL` | `https://api.groq.com/openai/v1` | Change to `https://api.openai.com/v1` if using OpenAI directly |
| `OPENAI_MODEL` | `openai/gpt-oss-20b` | Change to `gpt-4o-mini` if using OpenAI directly |
| `IR_DENSE` | `1` | Enables **Dense** & **Hybrid** via lightweight ONNX (`fastembed`) inside 512 MB RAM |
| `DENSE_BACKEND` | `fastembed` | Uses ONNX Runtime (~120 MB) instead of PyTorch (~1.2 GB) |
| `ONNX_THREADS` | `1` | Keeps ONNX Runtime memory flat on single-vCPU Render instances |
| `CORS_ORIGINS` | `http://localhost:5173` | Temporarily set now; update to your Vercel URL in Step 4 |
| `CORS_ORIGIN_REGEX` | `https://.*\.vercel\.app` | Optional — allows Vercel production & preview URLs automatically |

5. Click **Apply** and wait for the Docker image to build (~2–3 minutes). During the Docker build, `python -m product_search_analysis.search.index --from-jsonl` builds `data/index/inverted_index.pkl` directly from the committed `data/products_*.jsonl` files — **no PostgreSQL database is required**.

### Option B: Manual Web Service
1. **New +** → **Web Service** → select your repo.
2. **Language / Runtime**: `Docker` (`Dockerfile Path`: `./Dockerfile`).
3. **Health Check Path**: `/api/v1/health`.
4. Add the environment variables from the table above and click **Create Web Service**.

### Verify Backend
Open `https://<your-render-service>.onrender.com/api/v1/health` in a browser. You should see:
```json
{
  "status": "ok",
  "index_loaded": true,
  "total_products": 4207,
  "unique_terms": 25565,
  "dense_ready": true,
  "link_graph_ready": true,
  "available_methods": ["tfidf", "bm25", "bm25_pagerank", "bm25_hits", "dense", "hybrid", "boolean"],
  "default_method": "hybrid"
}
```

> **Note on Render Free Tier (512 MB RAM) & Measured Memory Footprint:**
> - **All 5 chatbot rankers on Free Tier**: Using `fastembed` (ONNX Runtime, `DENSE_BACKEND=fastembed`, `ONNX_THREADS=1`, zero PyTorch/`scipy`/`psycopg`) plus the committed `data/index/embeddings.npz` (6.5 MB) and `data/index/link_graph.json` (1.2 MB), **Hybrid**, **BM25**, **Dense**, **TF-IDF**, **PageRank**, **HITS**, **Boolean**, RAG guardrails, and the `/analysis` dashboard all run inside **~350–370 MB RSS** (leaving ~140+ MB headroom under 512 MB).
> - **If you ever want ultra-low RAM (~205 MB)**: Set `IR_DENSE=0` in the Render dashboard to disable Dense & Hybrid while keeping BM25, TF-IDF, and PageRank active.
> - **Persistent Conversation History**: Free tier containers have ephemeral storage and sleep after 15 minutes of inactivity. To persist SQLite conversation history across restarts on a paid plan, attach a Render Disk at `/var/data` and set `API_DB_PATH=/var/data/api_store.db`.

---

## Step 3 — Deploy Frontend on Vercel

1. Go to [vercel.com/new](https://vercel.com/new) and import the same GitHub repository.
2. Configure the project settings carefully:
   - **Root Directory**: click **Edit** and select **`frontend`** *(critical — the React app lives in `frontend/`)*
   - **Framework Preset**: `Vite` (auto-detected)
   - **Build Command**: `npm run build`
   - **Output Directory**: `dist`
3. Under **Environment Variables**, add:

| Name | Value |
|---|---|
| `VITE_API_BASE_URL` | `https://<your-render-service>.onrender.com` *(no trailing slash)* |

4. Click **Deploy**.
   - [`frontend/vercel.json`](frontend/vercel.json) rewrites all routes to `/index.html`, so reloading `/analysis` directly never returns a 404.

---

## Step 4 — Connect CORS Between Vercel & Render

1. Copy your deployed Vercel URL (e.g., `https://shopbot-ir.vercel.app`).
2. In Render → **`shopbot-ir-api`** → **Environment**, set:
   - `CORS_ORIGINS`: `https://shopbot-ir.vercel.app` *(comma-separate multiple URLs if needed)*
   - Optional `CORS_ORIGIN_REGEX`: `https://.*\.vercel\.app` *(for Vercel preview branches)*
3. Save changes (Render restarts the backend automatically in ~15 seconds).

---

## Step 5 — End-to-End Verification Checklist

1. Open your Vercel URL (`https://shopbot-ir.vercel.app`):
   - Top-right navbar pill shows **IR Online** (first request after Render free-tier sleep takes ~30–50 s to wake up).
2. Test the **Assistant** (`/`):
   - Ask `"wireless earbuds under $30"` → verify streaming Markdown bullets, `Verified` badge, and aligned recommended product cards below.
   - Ask `"how do I bake a cake?"` → verify clean refusal with **0** product cards.
   - Create a **New Conversation** and verify threads appear in the left history sidebar.
3. Open **Analysis** (`/analysis`) and refresh the page (`F5`):
   - Confirm no 404 on refresh (`frontend/vercel.json` SPA rewrite working).
   - Confirm the 38-query, 6-method benchmark (`benchmark_2026-12-21_124438.json`) and Live Method Comparator load cleanly.
