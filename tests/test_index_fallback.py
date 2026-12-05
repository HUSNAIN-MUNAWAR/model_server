from pathlib import Path
import pytest

import numpy as np

from app import NumpyIndex, _normalize_topk
from fastapi.testclient import TestClient
import app as model_server


def test_numpy_index_persists_and_returns_nearest_item(tmp_path: Path) -> None:
    index = NumpyIndex(2, str(tmp_path / "products.index"))
    index.add_with_ids(
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32"),
        np.array([11, 22], dtype="int64"),
    )

    scores, ids = index.search(np.array([[0.9, 0.1]], dtype="float32"), 1)

    assert ids.tolist() == [[11]]
    assert scores[0, 0] > 0.9

    restored = NumpyIndex(2, str(tmp_path / "products.index"))
    assert restored.ntotal() == 2


def test_topk_is_bounded() -> None:
    assert _normalize_topk("5") == 5

    for value in (0, 101, "not-a-number"):
        try:
            _normalize_topk(value)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected invalid topk value: {value}")


def test_search_api_requires_configured_api_key(monkeypatch) -> None:
    monkeypatch.setattr(model_server.settings, "API_KEY", "test-secret")
    response = TestClient(model_server.app).get("/api/search?q=headphones")
    assert response.status_code == 401


def test_reindex_accepts_api_key_before_payload_validation(monkeypatch) -> None:
    monkeypatch.setattr(model_server.settings, "API_KEY", "test-secret")
    response = TestClient(model_server.app).post(
        "/api/reindex",
        headers={"X-API-Key": "test-secret"},
        json=[],
    )
    assert response.status_code == 400
    assert "non-empty list" in response.json()["error"]


def test_enabled_api_server_requires_api_key() -> None:
    config = model_server.Settings()
    config.ENABLE_API_SERVER = True
    config.API_KEY = ""
    with pytest.raises(ValueError, match="API_KEY"):
        config.validate_runtime_security()
