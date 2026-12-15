# Model/runtime audit — 2026-12-14

## Fresh local evidence

- Command: `py -3.12 -m pytest -q` → `7 passed in 29.12s`.
- Command: `py -3.12 -c "import numpy as np, app; app.initialize_runtime_state(); ..."`.
- The checked-in `all-MiniLM-L6-v2` loaded on CPU from `model/all-MiniLM-L6-v2`.
- Health: `status=ok`, `model_loaded=true`, `index_size=105`, `mapping_count=105`, `mapping_consistent=true`, zero duplicate/unmapped/missing vectors.
- A fresh two-text encoding produced finite embeddings with shape `(2, 384)`.
- FAISS was unavailable, so the exact NumPy index fallback was used.

## Qualification boundary

The runtime emitted a compatibility warning: the current interpreter has SentenceTransformers `3.4.1`, while the checked-in model metadata and `requirements.txt` declare `5.1.0` (with Transformers `4.55.2` and PyTorch `2.8.0+cpu`). The model loaded and produced valid local output, but this is not current pinned-stack evidence. Re-run in a clean environment after installing the declared requirements before treating the artifact/runtime gate as current.

This run does not establish representative retrieval quality, production latency, multi-tenant isolation, deployment, or hosted-CI qualification.

## Fail-closed runtime contract — 2026-12-15

The service now reads `config_sentence_transformers.json` before constructing
`SentenceTransformer`. It compares the installed `sentence-transformers`,
`transformers`, and `torch` release numbers with the checked-in model contract.
CPU build suffixes such as `2.8.0+cpu` are accepted for the same public release,
but a different release or a missing distribution is an error.

When the contract is invalid:

- model construction is skipped;
- Streamlit startup raises the exact mismatch;
- `/api/health` returns HTTP `503`, `status=degraded`, and the expected/installed
  versions in `runtime_contract`.

This is deliberate fail-closed behavior. The current interpreter can still
load the model directly, but that is not accepted as service evidence because
it is not the declared dependency stack. Install `requirements.txt` in a clean
Python 3.12 environment and rerun the full model health/embedding gate before
claiming the service is healthy.
