"""Validação e publicação offline com matrizes sintéticas pequenas."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research_atlas.dashboard import explorer_loaders
from research_atlas.dashboard.explorer_loaders import (
    BGE_EMBEDDINGS,
    BGE_METADATA,
    PROJECTION,
    PROJECTION_MANIFEST,
    ExplorerLoader,
)
from research_atlas.dashboard.loaders import (
    DATASET,
    DATASET_MANIFEST,
    ID,
    INTERPRETATION_MANIFEST,
    ArtifactIntegrityError,
    ArtifactSchemaError,
)
from research_atlas.projections import umap as projection


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_reference(processed, embeddings, metadata, articles):
    (processed / BGE_EMBEDDINGS).parent.mkdir(parents=True, exist_ok=True)
    np.save(processed / BGE_EMBEDDINGS, embeddings, allow_pickle=False)
    metadata.to_parquet(processed / BGE_METADATA, index=False)
    articles.to_parquet(processed / DATASET, index=False)
    _write_json(processed / DATASET_MANIFEST, {
        "article_count": len(embeddings),
        "embedding_dimension": embeddings.shape[1],
        "embedding_dtype": "float32",
        "embedding_file_sha256": _hash(processed / BGE_EMBEDDINGS),
        "dataset_sha256": _hash(processed / DATASET),
    })
    _write_json(processed / INTERPRETATION_MANIFEST, {
        "schema_version": 1,
        "input_sha256": {
            artifact: _hash(processed / artifact)
            for artifact in (DATASET, DATASET_MANIFEST, BGE_EMBEDDINGS, BGE_METADATA)
        },
    })


@pytest.fixture
def sources(tmp_path, monkeypatch):
    processed = tmp_path / "data" / "processed"
    embeddings = np.arange(1, 13, dtype="float32").reshape(4, 3)
    metadata = pd.DataFrame({
        ID: [f"https://openalex.org/W{number}" for number in (11, 7, 2, 33)],
        "embedding_index": np.arange(4),
    })
    articles = metadata[[ID]].iloc[::-1].assign(
        publication_year=2021, sampling_area="Biologia",
    )
    _write_reference(processed, embeddings, metadata, articles)
    monkeypatch.setattr(projection, "_EXPECTED_SHAPE", embeddings.shape)
    monkeypatch.setattr(explorer_loaders, "CORPUS_SIZE", len(metadata))
    return processed, embeddings, metadata, articles


def test_inputs_follow_embedding_indices_even_when_corpus_has_another_order(tmp_path, sources):
    _, embeddings, metadata, _ = sources
    result = projection._ProjectionSource(tmp_path).load(embeddings.shape)
    np.testing.assert_array_equal(result.embeddings, embeddings)
    pd.testing.assert_series_equal(result.ids, metadata[ID])


@pytest.mark.parametrize("artifact", [BGE_EMBEDDINGS, BGE_METADATA, DATASET_MANIFEST, DATASET])
def test_rejects_tampered_public_inputs(tmp_path, sources, artifact):
    processed, embeddings, *_ = sources
    with (processed / artifact).open("ab") as file:
        file.write(b"invalid")
    with pytest.raises(ArtifactIntegrityError, match="Checksum SHA-256 divergente") as caught:
        projection._ProjectionSource(tmp_path).load(embeddings.shape)
    assert caught.value.artifact == artifact


@pytest.mark.parametrize("case, message", [
    ("duplicate_id", "openalex_id duplicado"),
    ("null_id", "openalex_id deve conter texto"),
    ("foreign_id", "Conjunto de openalex_id divergente"),
    ("invalid_index", "embedding_index fora da ordem original"),
    ("reordered", "embedding_index fora da ordem original"),
    ("float_index", "embedding_index deve conter inteiros"),
    ("missing_row", "Quantidade de artigos incompatível"),
])
def test_requires_valid_metadata_indices_and_ids(tmp_path, sources, case, message):
    processed, embeddings, metadata, articles = sources
    if case == "duplicate_id":
        metadata.loc[0, ID] = metadata.loc[1, ID]
    elif case == "null_id":
        metadata.loc[0, ID] = None
    elif case == "foreign_id":
        metadata.loc[0, ID] = "https://openalex.org/W500"
    elif case == "invalid_index":
        metadata.at[0, "embedding_index"] = 1
    elif case == "reordered":
        metadata = metadata.iloc[::-1]
    elif case == "float_index":
        metadata["embedding_index"] = metadata["embedding_index"].astype(float)
    else:
        metadata = metadata.iloc[:-1]
    _write_reference(processed, embeddings, metadata, articles)
    with pytest.raises((ArtifactIntegrityError, ArtifactSchemaError), match=message):
        projection._ProjectionSource(tmp_path).load(embeddings.shape)


@pytest.mark.parametrize("case", ["nan", "all_zero_vector", "wrong_dtype"])
def test_rejects_invalid_embeddings_even_with_matching_hashes(tmp_path, sources, case):
    processed, embeddings, metadata, articles = sources
    if case == "nan":
        embeddings[0, 0] = np.nan
    elif case == "all_zero_vector":
        embeddings[0] = 0
    else:
        embeddings = embeddings.astype("float64")
    _write_reference(processed, embeddings, metadata, articles)
    with pytest.raises(ArtifactSchemaError) as caught:
        projection._ProjectionSource(tmp_path).load(embeddings.shape)
    assert caught.value.artifact == BGE_EMBEDDINGS


def test_rejects_invalid_or_conflicting_manifest(tmp_path, sources):
    processed, embeddings, *_ = sources
    manifest_path = processed / INTERPRETATION_MANIFEST
    manifest = json.loads(manifest_path.read_text())
    _write_json(manifest_path, {**manifest, "schema_version": 2})
    with pytest.raises(ArtifactSchemaError, match="versão 1"):
        projection._ProjectionSource(tmp_path).load(embeddings.shape)

    manifest["input_sha256"][BGE_EMBEDDINGS] = "a" * 64
    _write_json(manifest_path, manifest)
    with pytest.raises(ArtifactIntegrityError, match="Hashes divergentes"):
        projection._ProjectionSource(tmp_path).load(embeddings.shape)


@pytest.fixture
def synthetic_fit(monkeypatch):
    def fit(embeddings, parameters):
        assert parameters == {
            "n_components": 2, "metric": "cosine", "output_metric": "euclidean",
            "n_neighbors": 30, "min_dist": 0.15, "spread": 1.0, "init": "spectral",
            "n_epochs": 500, "random_state": 42, "n_jobs": 1, "compatibility_layout": True,
            "nearest_neighbor_backend": "pynndescent",
        }
        return embeddings[:, :2], dict(parameters)

    monkeypatch.setattr(projection, "_fit_umap", fit)
    monkeypatch.setattr(projection, "_LIBRARIES", ())


def test_published_package_matches_explorer_contract(tmp_path, sources, synthetic_fit):
    processed, embeddings, metadata, articles = sources
    before = {path: _hash(path) for path in processed.rglob("*") if path.is_file()}
    output = (processed / PROJECTION).parent
    projection.export_projection(tmp_path, output)

    assert {path.name for path in output.iterdir()} == {"coordinates.parquet", "manifest.json"}
    assert not list(output.parent.glob(".bge-umap-*"))
    manifest = json.loads((processed / PROJECTION_MANIFEST).read_text())
    assert manifest["article_count"] == len(metadata)
    assert manifest["parameters"] == projection.UMAP_PARAMETERS
    assert manifest["output_sha256"]["coordinates.parquet"] == _hash(processed / PROJECTION)
    assert manifest["input_sha256"] == {
        name: before[processed / name]
        for name in (DATASET, DATASET_MANIFEST, BGE_METADATA, BGE_EMBEDDINGS)
    }
    assert {path: _hash(path) for path in before} == before
    coordinates = ExplorerLoader(tmp_path).load_projection()
    assert coordinates[ID].tolist() == articles[ID].tolist()
    np.testing.assert_array_equal(coordinates[["x", "y"]], embeddings[::-1, :2])
    with pytest.raises(FileExistsError, match="diretório de saída novo"):
        projection.export_projection(tmp_path, output)


@pytest.mark.parametrize("points", [
    np.full((4, 2), np.inf),
    np.full((4, 2), np.nan),
    np.zeros((3, 2), dtype=float),
    np.zeros((4, 3), dtype=float),
    np.zeros((4, 2), dtype=int),
])
def test_invalid_coordinates_are_never_published(tmp_path, sources, monkeypatch, points):
    processed, *_ = sources
    monkeypatch.setattr(projection, "_fit_umap", lambda *_: (points, {}))
    output = (processed / PROJECTION).parent
    with pytest.raises(ArtifactSchemaError, match="duas coordenadas finitas"):
        projection.export_projection(tmp_path, output)
    assert not output.exists()


def test_generation_failure_does_not_publish(tmp_path, sources, monkeypatch):
    processed, *_ = sources

    def interrupted(*_):
        raise RuntimeError("interrupção simulada no UMAP")

    monkeypatch.setattr(projection, "_fit_umap", interrupted)
    output = (processed / PROJECTION).parent
    with pytest.raises(RuntimeError, match="interrupção simulada"):
        projection.export_projection(tmp_path, output)
    assert not output.exists()


def test_publication_failure_cleans_staging(tmp_path, sources, synthetic_fit, monkeypatch):
    processed, *_ = sources

    def interrupted(self, path: Path, **_):
        path.write_bytes(b"partial")
        raise OSError("falha simulada na escrita")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted)
    output = (processed / PROJECTION).parent
    with pytest.raises(OSError, match="falha simulada"):
        projection.export_projection(tmp_path, output)
    assert not output.exists()
    assert list(output.parent.iterdir()) == []


def test_seeded_umap_is_deterministic_on_small_matrix():
    pytest.importorskip("umap", reason="O gerador UMAP pertence ao grupo opcional projection")
    embeddings = np.random.default_rng(7).normal(size=(12, 4)).astype("float32")
    parameters = {**projection.UMAP_PARAMETERS, "n_neighbors": 4, "n_epochs": 40}
    first, actual = projection._fit_umap(embeddings, parameters)
    second, _ = projection._fit_umap(embeddings, parameters)
    assert {name: actual[name] for name in parameters} == parameters
    assert first.shape == (12, 2) and np.isfinite(first).all()
    np.testing.assert_allclose(
        first, second, rtol=projection.REPRODUCIBILITY_RTOL, atol=projection.REPRODUCIBILITY_ATOL,
    )
