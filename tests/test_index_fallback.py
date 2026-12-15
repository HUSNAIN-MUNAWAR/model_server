from pathlib import Path
import json
import pytest

import numpy as np

from app import NumpyIndex, SearchResult, _normalize_topk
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


def test_reindex_replaces_existing_product_and_invalidates_cache(
    tmp_path: Path, monkeypatch
) -> None:
    class FakeModel:
        def encode(self, texts, **_kwargs):
            return np.asarray(
                [[1.0, 0.0] if "new" in text else [0.0, 1.0] for text in texts],
                dtype="float32",
            )

    index = NumpyIndex(2, str(tmp_path / "products.index"))
    index.add_with_ids(
        np.array([[0.0, 1.0]], dtype="float32"),
        np.array([5], dtype="int64"),
    )

    monkeypatch.setattr(model_server, "initialize_runtime_state", lambda: None)
    monkeypatch.setattr(model_server, "ensure_index_impl", lambda _dim: None)
    monkeypatch.setattr(model_server, "get_model_safe", lambda: FakeModel())
    monkeypatch.setattr(model_server, "_dim", 2)
    monkeypatch.setattr(model_server, "_model_meta", {"name": "fake", "dim": 2})
    monkeypatch.setattr(model_server, "_index_impl", index)
    monkeypatch.setattr(model_server, "_mapping", {5: "p1"})
    monkeypatch.setattr(model_server, "_rev_map", {"p1": 5})
    monkeypatch.setattr(model_server, "_next_id_counter", 6)
    monkeypatch.setattr(model_server, "_tombstones", {"p1"})
    monkeypatch.setattr(model_server, "MAPPING_PATH", str(tmp_path / "mapping.json"))
    monkeypatch.setattr(
        model_server, "TOMBSTONE_PATH", str(tmp_path / "tombstones.json")
    )
    monkeypatch.setattr(model_server, "MANIFEST_PATH", str(tmp_path / "manifest.json"))

    model_server._query_cache.clear()
    model_server._query_cache.put("old query", 1, [SearchResult("p1", 0.9)])

    result = model_server.reindex_items([{"product_id": "p1", "text": "new text"}])

    assert result["count"] == 1
    assert index.ids.tolist() == [6]
    assert model_server._mapping == {6: "p1"}
    assert model_server._rev_map == {"p1": 6}
    assert model_server._tombstones == set()
    assert model_server._query_cache.get("old query", 1) is None


def test_reconcile_removes_duplicate_and_unmapped_vectors(
    tmp_path: Path, monkeypatch
) -> None:
    index = NumpyIndex(2, str(tmp_path / "products.index"))
    index.add_with_ids(
        np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype="float32"),
        np.array([1, 1, 99], dtype="int64"),
    )

    monkeypatch.setattr(model_server, "_index_impl", index)
    monkeypatch.setattr(model_server, "_mapping", {1: "p1"})

    assert model_server._reconcile_index_mapping() is True
    assert index.ids.tolist() == [1]
    assert index.ntotal() == 1


def _write_runtime_metadata(path: Path) -> None:
    (path / "config_sentence_transformers.json").write_text(
        json.dumps(
            {
                "__version__": {
                    "sentence_transformers": "5.1.0",
                    "transformers": "4.55.2",
                    "pytorch": "2.8.0+cpu",
                }
            }
        ),
        encoding="utf-8",
    )


def test_runtime_contract_rejects_mismatched_installed_stack(
    tmp_path: Path, monkeypatch
) -> None:
    _write_runtime_metadata(tmp_path)
    installed = {
        "sentence-transformers": "3.4.1",
        "transformers": "4.57.6",
        "torch": "2.7.1+cpu",
    }
    monkeypatch.setattr(
        model_server.importlib_metadata,
        "version",
        lambda distribution: installed[distribution],
    )

    with pytest.raises(RuntimeError, match="sentence-transformers installed=3.4.1"):
        model_server._validate_model_runtime(str(tmp_path))

    assert model_server._runtime_contract["ok"] is False
    assert model_server._runtime_contract["installed"]["pytorch"] == "2.7.1+cpu"


def test_runtime_contract_accepts_cpu_build_suffix(tmp_path: Path, monkeypatch) -> None:
    _write_runtime_metadata(tmp_path)
    installed = {
        "sentence-transformers": "5.1.0",
        "transformers": "4.55.2",
        "torch": "2.8.0",
    }
    monkeypatch.setattr(
        model_server.importlib_metadata,
        "version",
        lambda distribution: installed[distribution],
    )

    result = model_server._validate_model_runtime(str(tmp_path))

    assert result["ok"] is True


def test_startup_fails_clearly_after_runtime_contract_failure(monkeypatch) -> None:
    monkeypatch.setattr(model_server, "initialize_runtime_state", lambda: None)
    monkeypatch.setattr(
        model_server,
        "_runtime_contract_error",
        "Model runtime contract mismatch; install requirements.txt",
    )

    with pytest.raises(RuntimeError, match="install requirements.txt"):
        model_server.startup_event()
