"""Contratos do Explorer com dados versionados e projeções sintéticas."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research_atlas.dashboard.explorer_loaders import (
    BGE_EMBEDDINGS,
    BGE_METADATA,
    CLUSTER_CONFIGURATIONS,
    CORPUS_SIZE,
    PROJECTION,
    PROJECTION_MANIFEST,
    ExplorerLoader,
)
from research_atlas.dashboard.loaders import (
    AREA,
    ASSIGNMENTS,
    CLUSTER_MANIFEST,
    DATASET,
    DATASET_MANIFEST,
    ID,
    PROJECT_ROOT,
    ArtifactIntegrityError,
    ArtifactMissingError,
    ArtifactSchemaError,
    UnauthorizedArtifactError,
)

EMBEDDINGS_HASH = "a" * 64
HDBSCAN = "hdbscan_leaf_mcs20_ms5"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_parquet(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return _sha256(path)


def _write_articles(processed, articles):
    digest = _write_parquet(processed / DATASET, articles)
    _write_json(processed / DATASET_MANIFEST, {
        "article_count": CORPUS_SIZE,
        "dataset_sha256": digest,
        "embedding_file_sha256": EMBEDDINGS_HASH,
    })


def _write_assignments(processed, assignments):
    digest = _write_parquet(processed / ASSIGNMENTS, assignments)
    _write_json(processed / CLUSTER_MANIFEST, {
        "version": "1",
        "dataset_articles": CORPUS_SIZE,
        "embedding_sha256": EMBEDDINGS_HASH,
        "files_sha256": {Path(ASSIGNMENTS).name: digest},
    })


def _write_projection(processed, coordinates):
    digest = _write_parquet(processed / PROJECTION, coordinates)
    _write_json(processed / PROJECTION_MANIFEST, {
        "schema_version": 1,
        "article_count": CORPUS_SIZE,
        "parameters": {"n_components": 2},
        "input_sha256": {
            DATASET: _sha256(processed / DATASET),
            DATASET_MANIFEST: _sha256(processed / DATASET_MANIFEST),
            BGE_EMBEDDINGS: EMBEDDINGS_HASH,
            BGE_METADATA: _sha256(processed / BGE_METADATA),
        },
        "output_sha256": {Path(PROJECTION).name: digest},
    })


@pytest.fixture
def artifacts(tmp_path):
    processed = tmp_path / "data" / "processed"
    rows = np.arange(CORPUS_SIZE)
    articles = pd.DataFrame({
        ID: [f"https://openalex.org/W{number + 1}" for number in rows],
        AREA: np.where(rows % 2, "Biologia", "Medicina"),
        "publication_year": 2020 + rows % 6,
        "title": "Artigo sintético",
        "doi": "https://doi.org/10.0000/teste",
        "primary_topic_name": "Tópico de teste",
        "abstract": "Resumo sintético",
        "unused": "fora da projeção de colunas",
    })
    articles.loc[1, "doi"] = None
    assignments = articles[[ID, AREA]].assign(**{
        name: rows % config.k if config.k is not None else rows % 4 - 1
        for name, config in CLUSTER_CONFIGURATIONS.items()
    }, kmeans_k15=rows % 15)
    _write_articles(processed, articles)
    _write_assignments(processed, assignments)
    _write_parquet(processed / BGE_METADATA, articles[[ID]].assign(embedding_index=rows))
    coordinates = articles[[ID]].assign(x=rows / 2, y=rows / 3)
    return ExplorerLoader(tmp_path), processed, articles, assignments, coordinates


def test_versioned_corpus_and_full_catalog_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    loader = ExplorerLoader()
    result = loader.load_clustered_corpus()
    raw = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / ASSIGNMENTS).set_index(ID)
    labels = set(raw) - {AREA, "embedding_index"}
    assert labels == set(CLUSTER_CONFIGURATIONS)
    counts = Counter(
        (spec.algorithm, spec.selection_method) for spec in CLUSTER_CONFIGURATIONS.values()
    )
    assert counts == {
        ("kmeans", None): 4, ("agglomerative", None): 3,
        ("hdbscan", "eom"): 9, ("hdbscan", "leaf"): 2,
    }
    assert len(result) == 5000
    assert result[ID].notna().all() and result[ID].is_unique
    assert set(result[ID]) == set(raw.index)
    ordered = raw.loc[result[ID]].reset_index(drop=True)
    columns = [AREA, *CLUSTER_CONFIGURATIONS]
    pd.testing.assert_frame_equal(result[columns], ordered[columns])
    assert {name for name in labels if result[name].eq(-1).any()} == {
        name for name, spec in CLUSTER_CONFIGURATIONS.items() if spec.algorithm == "hdbscan"
    }
    missing = result["doi"].isna()
    assert missing.sum() == 140
    assert result.loc[missing, "article_url"].equals(result.loc[missing, ID])
    assert result.loc[~missing, "article_url"].equals(result.loc[~missing, "doi"])


def test_assignments_align_by_id_and_ignore_unlisted_columns(artifacts):
    loader, processed, articles, assignments, _ = artifacts
    _write_assignments(processed, assignments.iloc[::-1])
    result = loader.load_clustered_corpus()
    assert result[ID].equals(articles[ID])
    assert result["kmeans_k9"].equals(assignments["kmeans_k9"])
    assert result[HDBSCAN].equals(assignments[HDBSCAN])
    assert "kmeans_k15" not in result
    assert "unused" not in result
    assert result.at[1, "article_url"] == articles.at[1, ID]


@pytest.mark.parametrize("artifact", [DATASET, ASSIGNMENTS])
@pytest.mark.parametrize("invalid_id", ["duplicate", "null"])
def test_requires_unique_non_null_ids(artifacts, artifact, invalid_id):
    loader, processed, articles, assignments, _ = artifacts
    frame = articles if artifact == DATASET else assignments
    frame.loc[0, ID] = frame.loc[1, ID] if invalid_id == "duplicate" else None
    write = _write_articles if artifact == DATASET else _write_assignments
    write(processed, frame)
    with pytest.raises(ArtifactSchemaError, match=ID):
        loader.load_clustered_corpus()


def test_exact_id_sets(artifacts):
    loader, processed, _, assignments, _ = artifacts
    assignments.loc[0, ID] = "https://openalex.org/W999999"
    _write_assignments(processed, assignments)
    with pytest.raises(ArtifactIntegrityError, match="Conjunto de openalex_id divergente"):
        loader.load_clustered_corpus()


@pytest.mark.parametrize("artifact", [DATASET, ASSIGNMENTS])
def test_requires_all_5000_rows(artifacts, artifact):
    loader, processed, articles, assignments, _ = artifacts
    if artifact == DATASET:
        _write_articles(processed, articles.iloc[:-1])
    else:
        _write_assignments(processed, assignments.iloc[:-1])
    with pytest.raises(ArtifactIntegrityError, match="5000 artigos"):
        loader.load_clustered_corpus()


def test_assignment_area_must_match_the_article(artifacts):
    loader, processed, _, assignments, _ = artifacts
    assignments.loc[0, AREA] = "Clima"
    _write_assignments(processed, assignments)
    with pytest.raises(ArtifactIntegrityError, match="sampling_area divergente"):
        loader.load_clustered_corpus()


@pytest.mark.parametrize("config, label", [
    ("kmeans_k5", -1),
    ("kmeans_k9", 9),
    ("agglomerative_ward_k8", -1),
    ("agglomerative_complete_k8", 8),
    (HDBSCAN, -2),
    (HDBSCAN, 99),
])
def test_rejects_labels_outside_partitions(artifacts, config, label):
    loader, processed, _, assignments, _ = artifacts
    assignments.loc[0, config] = label
    _write_assignments(processed, assignments)
    with pytest.raises(ArtifactSchemaError, match=config):
        loader.load_assignments()


def test_rejects_float_labels_and_missing_configuration(artifacts):
    loader, processed, _, assignments, _ = artifacts
    _write_assignments(processed, assignments.assign(kmeans_k5=assignments["kmeans_k5"].astype(float)))
    with pytest.raises(ArtifactSchemaError, match="kmeans_k5 deve conter rótulos inteiros"):
        loader.load_assignments()
    _write_assignments(processed, assignments.drop(columns=HDBSCAN))
    with pytest.raises(ArtifactSchemaError, match=HDBSCAN):
        loader.load_assignments()


def test_requires_metadata_columns_and_rejects_bad_doi(artifacts):
    loader, processed, articles, *_ = artifacts
    _write_articles(processed, articles.drop(columns="title"))
    with pytest.raises(ArtifactSchemaError, match="title"):
        loader.load_dataset()
    articles.loc[0, "doi"] = "https://example.com/doi"
    _write_articles(processed, articles)
    with pytest.raises(ArtifactSchemaError, match="DOI"):
        loader.load_dataset()


@pytest.mark.parametrize("artifact", [DATASET, ASSIGNMENTS])
def test_rejects_changed_parquet(artifacts, artifact):
    loader, processed, *_ = artifacts
    (processed / artifact).write_bytes(b"invalid")
    with pytest.raises(ArtifactIntegrityError, match="Checksum SHA-256 divergente"):
        loader.load_clustered_corpus()


def test_conflicting_embedding_provenance_rejects_assignments(artifacts):
    loader, processed, *_ = artifacts
    path = processed / CLUSTER_MANIFEST
    manifest = json.loads(path.read_text())
    _write_json(path, {**manifest, "embedding_sha256": "b" * 64})
    with pytest.raises(ArtifactIntegrityError, match="Embedding divergente"):
        loader.load_assignments()


def test_projection_is_optional_and_aligns_shuffled_rows(artifacts):
    loader, processed, _, _, coordinates = artifacts
    with pytest.raises(ArtifactMissingError) as missing:
        loader.load_projection()
    assert missing.value.artifact == PROJECTION_MANIFEST
    assert len(loader.load_clustered_corpus()) == 5000

    _write_projection(processed, coordinates.iloc[::-1])
    pd.testing.assert_frame_equal(loader.load_projection(), coordinates)
    (processed / PROJECTION).unlink()
    with pytest.raises(ArtifactMissingError) as missing:
        loader.load_projection()
    assert missing.value.artifact == PROJECTION


@pytest.mark.parametrize("column, value", [("x", np.nan), ("y", np.inf), ("x", -np.inf)])
def test_projection_rejects_non_finite_coordinates(artifacts, column, value):
    loader, processed, _, _, coordinates = artifacts
    coordinates.loc[0, column] = value
    _write_projection(processed, coordinates)
    with pytest.raises(ArtifactSchemaError, match=rf"{column} deve conter coordenadas finitas"):
        loader.load_projection()


def test_projection_requires_numeric_x_and_y_columns(artifacts):
    loader, processed, _, _, coordinates = artifacts
    _write_projection(processed, coordinates.drop(columns="x"))
    with pytest.raises(ArtifactSchemaError, match="Campos obrigatórios ausentes: x"):
        loader.load_projection()
    _write_projection(processed, coordinates.assign(y="1.0"))
    with pytest.raises(ArtifactSchemaError, match="y deve conter coordenadas finitas"):
        loader.load_projection()


@pytest.mark.parametrize("case", ["short", "foreign", "duplicate", "missing_id"])
def test_projection_must_match_the_corpus_ids(artifacts, case):
    loader, processed, _, _, coordinates = artifacts
    if case == "short":
        coordinates = coordinates.iloc[:-1]
    elif case == "foreign":
        coordinates.loc[0, ID] = "https://openalex.org/W999999"
    else:
        coordinates.loc[0, ID] = coordinates.loc[1, ID] if case == "duplicate" else None
    _write_projection(processed, coordinates)
    error = ArtifactIntegrityError if case in {"short", "foreign"} else ArtifactSchemaError
    with pytest.raises(error, match=ID):
        loader.load_projection()


def test_projection_rejects_incompatible_manifest_and_checksum(artifacts):
    loader, processed, _, _, coordinates = artifacts
    _write_projection(processed, coordinates)
    path = processed / PROJECTION_MANIFEST
    manifest = json.loads(path.read_text())
    _write_json(path, {**manifest, "schema_version": 2})
    with pytest.raises(ArtifactSchemaError, match="versão 1"):
        loader.load_projection()
    _write_json(path, {**manifest, "parameters": {"n_components": 3}})
    with pytest.raises(ArtifactSchemaError, match="duas dimensões"):
        loader.load_projection()
    _write_json(path, {**manifest, "output_sha256": {Path(PROJECTION).name: "invalid"}})
    with pytest.raises(ArtifactSchemaError, match="SHA-256 ausente ou inválido"):
        loader.load_projection()
    _write_json(path, manifest)
    (processed / PROJECTION).write_bytes(b"invalid")
    with pytest.raises(ArtifactIntegrityError, match="Checksum SHA-256 divergente"):
        loader.load_projection()


@pytest.mark.parametrize("artifact", [DATASET, DATASET_MANIFEST, BGE_EMBEDDINGS, BGE_METADATA])
def test_projection_rejects_conflicting_input_hashes(artifacts, artifact):
    loader, processed, _, _, coordinates = artifacts
    _write_projection(processed, coordinates)
    path = processed / PROJECTION_MANIFEST
    manifest = json.loads(path.read_text())
    manifest["input_sha256"][artifact] = "b" * 64
    _write_json(path, manifest)
    with pytest.raises(ArtifactIntegrityError):
        loader.load_projection()


@pytest.mark.parametrize("artifact", [
    "../dataset_selected.parquet",
    "/tmp/private.csv",
    "interpretation/validation/v1/validation_key.csv",
    "interpretation/bridge_candidates.csv",
    BGE_EMBEDDINGS,
])
def test_explorer_rejects_unauthorized_paths(artifacts, artifact):
    loader, *_ = artifacts
    with pytest.raises(UnauthorizedArtifactError):
        with loader._open(artifact):
            pytest.fail("O caminho fora do catálogo foi aberto")


def test_projection_rejects_allowlisted_symlink(artifacts):
    loader, processed, _, _, coordinates = artifacts
    _write_projection(processed, coordinates)
    path = processed / PROJECTION
    target = path.with_name("fixture.parquet")
    path.rename(target)
    path.symlink_to(target)
    with pytest.raises(UnauthorizedArtifactError, match="link simbólico"):
        loader.load_projection()
