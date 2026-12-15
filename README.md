# Local Semantic Search Server

FastAPI and Streamlit reference service for embedding product text with the checked-in `all-MiniLM-L6-v2` SentenceTransformer model and ranking records by cosine similarity.

> Status: verified local reference implementation. The included model and exact NumPy index fallback run on CPU. FAISS is optional for larger indexes. This repository does not claim production-scale latency, multi-tenant authorization, or a hosted search service.

![Semantic search architecture](<semantic_search_diagram (1).png>)

## What actually runs

- FastAPI ASGI application exported as `app:app`.
- Local SentenceTransformer loading with warmup and model-dimension detection.
- FAISS index when available, otherwise an exact persisted NumPy cosine-search index.
- Bounded query length and `topk` validation.
- `/api/reindex` and `/reindex` for local product fixtures.
- `/api/search`, `/api/embeddings`, and `/api/health` endpoints.
- API operations use `X-API-Key` or `Authorization: Bearer <API_KEY>`; `/api/health` remains public for probes.
- Streamlit operator UI through `streamlit run app.py`.
- Atomic JSON/index persistence under the ignored `index/` runtime directory.
- Runtime initialization is performed for both ASGI startup and direct core calls; health reports mapping/index consistency.
- Reindexing is idempotent by `product_id`: replacing a record removes its prior vector and invalidates cached queries.

## Architecture and data flow

```mermaid
flowchart LR
    Input[Product records] --> Reindex[POST /reindex]
    Reindex --> Model[all-MiniLM-L6-v2]
    Model --> Index{FAISS if available\notherwise exact NumPy}
    Query[GET or POST /api/search] --> Model
    Model --> Similarity[Cosine ranking]
    Index --> Similarity
    Similarity --> Results[Ordered product IDs and scores]
    Results --> UI[FastAPI / Streamlit]
```

The NumPy fallback is intentionally exact and suitable for local or small indexes. It is not presented as an HNSW or distributed-search implementation.

The checked-in model export records Sentence Transformers `5.1.0`, Transformers `4.55.2`, and PyTorch `2.8.0` in `config_sentence_transformers.json`; `requirements.txt` pins those versions. At model load, the service compares the installed releases with that contract and refuses to serve the model when they differ.

## Quick start

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 9000
```

For the complete local validation suite, install the declared development dependencies instead:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check app.py tests
```

Open <http://127.0.0.1:9000/docs>. The health endpoint is <http://127.0.0.1:9000/api/health>.

If the installed model stack does not match the checked-in contract, startup fails with the exact package mismatch. The health endpoint returns HTTP `503` with `runtime_contract_ok=false` and the expected/installed versions; it never reports a mismatched model as healthy.

The Streamlit UI is optional:

```powershell
streamlit run app.py
```

## Reproducible local search

Index three local records:

```powershell
curl.exe -X POST http://127.0.0.1:9000/reindex `
  -H "X-API-Key: $env:API_KEY" `
  -H "Content-Type: application/json" `
  -d '[{"product_id":"1","text":"wireless Bluetooth headphones with noise cancellation"},{"product_id":"2","text":"gaming mechanical keyboard with RGB lighting"},{"product_id":"3","text":"smartphone with a high-resolution camera and 5G"}]'
```

Query the persisted index:

```powershell
curl.exe -H "X-API-Key: $env:API_KEY" "http://127.0.0.1:9000/api/search?q=wireless%20headphones&topk=3"
```

The reindex and search routes are intended for local fixtures. Configure a strong `API_KEY`, explicit `ALLOWED_ORIGINS`, rate limiting, tenant isolation, and a reviewed persistence store before exposing them beyond a trusted development environment. Enabling the embedded API without an API key fails closed.

## Measured local evidence

On 2026-11-23, the checked-in MiniLM model loaded on CPU with dimension `384`. A two-record local fixture was encoded through the NumPy fallback; the query `wireless headphones` ranked `p1` at cosine score `0.9394` above `p2` at `0.5778`. This is a smoke demonstration, not a benchmark or a quality evaluation over a representative corpus.

The persisted model is `model/all-MiniLM-L6-v2`. The source records used for the smoke run were local synthetic product descriptions; no customer data was involved.

On 2026-12-10, a fresh process loaded the same real model and reconciled the persisted NumPy index. The operational gate reindexed five distinct records, grew the index from 100 to 105 records, and ended with `mapping_consistent=true`, zero duplicate vectors, zero unmapped vectors, and zero missing vectors. API checks returned health `200`, unauthorized search `401`, and authorized search `200`. A five-query semantic fixture achieved `2/5` top-1 matches; this is limited local evidence only and is not a production relevance benchmark.

The exact pinned stack was subsequently validated in an isolated short-path Python 3.12 environment: Sentence Transformers `5.1.0`, Transformers `4.55.2`, and PyTorch `2.8.0+cpu` loaded the checked-in model and produced finite 384-dimensional embeddings. The same environment ran the FastAPI health path with `status=ok`, `model_loaded=true`, `index_size=105`, `mapping_consistent=true`, and zero duplicate/unmapped/missing vectors. The full test suite passed `7` tests in `74.89s`; the only warning was a Starlette deprecation warning. FAISS was not installed for this validation, so the exact NumPy fallback was exercised. These results close the environment-compatibility gap but do not establish representative retrieval quality, production latency, multi-tenant isolation, deployment, or hosted-CI qualification.

The latest revalidation is recorded in [`docs/model-runtime-audit-2026-12-14.md`](docs/model-runtime-audit-2026-12-14.md). It records that the current interpreter reports SentenceTransformers `3.4.1`, Transformers `4.57.6`, and PyTorch `2.7.1+cpu`; the runtime gate now fails closed with those exact mismatches instead of silently loading the model.

## Validation

```powershell
py -3.12 -m compileall -q app.py
py -3.12 -m pip install -r requirements-dev.txt
py -3.12 -m pytest -q
```

The tests cover deterministic NumPy-index ordering, persistence, bounded `topk` validation, and the model runtime contract. GitHub Actions repeats dependency installation, compilation, and the tests on Python 3.12.

## Configuration and security

Start from [`.env.example`](.env.example). Never commit `.env` or credentials. The current tree contains no live API key, but repository history previously contained a non-empty `API_KEY`; revoke and rotate that credential with its issuing service before any deployment. History was not rewritten.

Runtime index files, manifests, tombstones, logs, caches, and local environments are intentionally ignored. The Procfile uses the real ASGI export:

```text
web: uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1 --timeout-keep-alive 30
```
