"""Contratos da visão geral com artefatos públicos e fixtures isoladas."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from research_atlas.dashboard.loaders import (
    ASSIGNMENTS,
    BRIDGE_SUMMARY,
    CLUSTER_MANIFEST,
    DATASET,
    DATASET_MANIFEST,
    DATASET_REPORT,
    EVALUATION_METRICS,
    INTERPRETATION_MANIFEST,
    VALIDATION_SUMMARY,
    ArtifactIntegrityError,
    ArtifactMissingError,
    ArtifactSchemaError,
    DashboardLoader,
    UnauthorizedArtifactError,
)


@pytest.fixture
def local_artifacts(tmp_path):
    processed = tmp_path / "data" / "processed"
    for manifest in (DATASET_MANIFEST, CLUSTER_MANIFEST, INTERPRETATION_MANIFEST):
        (processed / manifest).parent.mkdir(parents=True, exist_ok=True)
    dataset = pd.DataFrame({
        "openalex_id": ["W1", "W2", "W3"],
        "publication_year": [2020, 2021, 2025],
        "sampling_area": ["Biologia", "Medicina", "Clima"],
        "abstract": ["fora da projeção"] * 3,
    })
    assignments = pd.DataFrame({
        "openalex_id": ["W1", "W2", "W3"],
        "kmeans_k8": [4, 7, 5],
        "sampling_area": ["Biologia", "Medicina", "Clima"],
        "other_partition": [0, 1, 2],
    })
    write_parquet(processed, DATASET, dataset)
    write_parquet(processed, ASSIGNMENTS, assignments)
    return DashboardLoader(tmp_path), processed, dataset, assignments


def write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_parquet(processed, artifact, frame):
    path = processed / artifact
    frame.to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if artifact == DATASET:
        write_json(processed / DATASET_MANIFEST, {"dataset_sha256": digest})
    else:
        write_json(processed / CLUSTER_MANIFEST, {
            "version": "1", "files_sha256": {path.name: digest},
        })


def test_versioned_corpus_and_assignments_from_another_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    loader = DashboardLoader()
    dataset = loader.load_dataset()
    assignments = loader.load_assignments()
    joined = loader.load_clustered_corpus()

    assert len(dataset) == len(assignments) == len(joined) == 5000
    for frame in (dataset, assignments, joined):
        assert frame["openalex_id"].notna().all()
        assert frame["openalex_id"].is_unique
    assert set(dataset["openalex_id"]) == set(assignments["openalex_id"])
    pd.testing.assert_frame_equal(joined[dataset.columns], dataset)
    expected = assignments.set_index("openalex_id").loc[joined["openalex_id"]]
    assert joined["kmeans_k8"].tolist() == expected["kmeans_k8"].tolist()
    assert joined["sampling_area"].tolist() == expected["sampling_area"].tolist()
    assert joined["kmeans_k8"].value_counts().sort_index().to_dict() == {
        0: 522, 1: 352, 2: 889, 3: 473, 4: 654, 5: 993, 6: 718, 7: 399,
    }


@pytest.mark.parametrize("artifact, field, expected", [
    (DATASET_REPORT, "selected_total", 5000),
    (BRIDGE_SUMMARY, "strong", 116),
    (VALIDATION_SUMMARY, "reviewers", ["uma avaliadora humana", "uma avaliação por IA"]),
])
def test_versioned_json_aggregates(artifact, field, expected):
    assert DashboardLoader().load_public_aggregate(artifact)[field] == expected


@pytest.mark.parametrize("artifact, column", [
    ("interpretation/v1/cluster_composition.csv", "dimension"),
    ("interpretation/v1/characteristic_terms.csv", "term"),
    ("interpretation/v1/representative_articles.csv", "title"),
    ("interpretation/v1/openalex_topics.csv", "role"),
])
def test_versioned_interpretation_tables(artifact, column):
    result = DashboardLoader().load_public_aggregate(artifact)
    assert column in result
    assert set(result["cluster"]) == set(range(8))


def test_versioned_evaluation_selects_reference_partition():
    result = DashboardLoader().load_public_aggregate(EVALUATION_METRICS)
    assert result["config_id"].tolist() == ["kmeans_k8"]
    assert result.at[0, "scope"] == "full"
    assert result.at[0, "silhouette_sample_size"] == 2000


@pytest.mark.parametrize("include_assignment_area", [True, False])
def test_join_uses_ids_and_preserves_dataset_order(local_artifacts, include_assignment_area):
    loader, processed, dataset, assignments = local_artifacts
    reordered = assignments.iloc[[2, 0, 1]]
    if not include_assignment_area:
        reordered = reordered.drop(columns="sampling_area")
    write_parquet(processed, ASSIGNMENTS, reordered)

    assert loader.load_dataset().columns.tolist() == [
        "openalex_id", "publication_year", "sampling_area",
    ]
    expected_assignment_columns = ["openalex_id", "kmeans_k8"]
    if include_assignment_area:
        expected_assignment_columns.append("sampling_area")
    assert loader.load_assignments().columns.tolist() == expected_assignment_columns
    result = loader.load_clustered_corpus()
    assert result["openalex_id"].tolist() == dataset["openalex_id"].tolist()
    assert result["kmeans_k8"].tolist() == [4, 7, 5]


@pytest.mark.parametrize("artifact", [DATASET, ASSIGNMENTS, DATASET_MANIFEST, CLUSTER_MANIFEST])
def test_required_artifact_missing(local_artifacts, artifact):
    loader, processed, *_ = local_artifacts
    (processed / artifact).unlink()
    with pytest.raises(ArtifactMissingError) as caught:
        loader.load_clustered_corpus()
    assert caught.value.artifact == artifact


@pytest.mark.parametrize("artifact", [DATASET, ASSIGNMENTS])
def test_corrupted_parquet_fails_checksum(local_artifacts, artifact):
    loader, processed, *_ = local_artifacts
    (processed / artifact).write_bytes(b"invalid parquet")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 divergente"):
        loader.load_clustered_corpus()


def test_unreadable_parquet_with_valid_checksum(local_artifacts):
    loader, processed, *_ = local_artifacts
    payload = b"invalid parquet"
    (processed / DATASET).write_bytes(payload)
    write_json(processed / DATASET_MANIFEST, {"dataset_sha256": hashlib.sha256(payload).hexdigest()})
    with pytest.raises(ArtifactIntegrityError, match="Parquet ilegível"):
        loader.load_dataset()


@pytest.mark.parametrize("artifact, column", [
    (DATASET, "publication_year"),
    (DATASET, "sampling_area"),
    (ASSIGNMENTS, "openalex_id"),
    (ASSIGNMENTS, "kmeans_k8"),
])
def test_required_columns(local_artifacts, artifact, column):
    loader, processed, dataset, assignments = local_artifacts
    frame = dataset if artifact == DATASET else assignments
    write_parquet(processed, artifact, frame.drop(columns=column))
    with pytest.raises(ArtifactSchemaError, match=column):
        loader.load_clustered_corpus()


@pytest.mark.parametrize("artifact", [DATASET, ASSIGNMENTS])
@pytest.mark.parametrize("ids", [["W1", "W1", "W3"], ["W1", None, "W3"], ["W1", " ", "W3"]])
def test_invalid_ids(local_artifacts, artifact, ids):
    loader, processed, dataset, assignments = local_artifacts
    frame = dataset if artifact == DATASET else assignments
    write_parquet(processed, artifact, frame.assign(openalex_id=ids))
    with pytest.raises(ArtifactSchemaError, match="openalex_id"):
        loader.load_clustered_corpus()


@pytest.mark.parametrize("ids", [["W1", "W2", "W4"], ["W1", "W2"], ["W1", "W2", "W3", "W4"]])
def test_divergent_id_sets(local_artifacts, ids):
    loader, processed, *_ = local_artifacts
    frame = pd.DataFrame({"openalex_id": ids, "kmeans_k8": [0] * len(ids)})
    write_parquet(processed, ASSIGNMENTS, frame)
    with pytest.raises(ArtifactIntegrityError, match="Conjunto de openalex_id divergente"):
        loader.load_clustered_corpus()


def test_assignment_area_must_match_dataset(local_artifacts):
    loader, processed, _, assignments = local_artifacts
    write_parquet(processed, ASSIGNMENTS, assignments.assign(sampling_area="Clima"))
    with pytest.raises(ArtifactIntegrityError, match="sampling_area divergente"):
        loader.load_clustered_corpus()


@pytest.mark.parametrize("labels", [[4, -1, 5], [4, 8, 5], [4, None, 5], ["4", "7", "5"], [4.0, 7.0, 5.0]])
def test_invalid_reference_labels(local_artifacts, labels):
    loader, processed, _, assignments = local_artifacts
    write_parquet(processed, ASSIGNMENTS, assignments.assign(kmeans_k8=labels))
    with pytest.raises(ArtifactSchemaError, match="kmeans_k8"):
        loader.load_assignments()


@pytest.mark.parametrize("artifact", [
    "interpretation/validation/v1/validation_key.csv",
    "interpretation/bridge_candidates.csv",
    "../outside.json",
    "/tmp/private.json",
    "interpretation/v1/../v1/bridge_summary.json",
    "https://example.com/file.json",
])
def test_rejects_unlisted_paths(local_artifacts, artifact):
    loader, *_ = local_artifacts
    with pytest.raises(UnauthorizedArtifactError):
        loader.load_public_aggregate(artifact)


def test_rejects_allowlisted_symlink_to_another_file(local_artifacts):
    loader, processed, *_ = local_artifacts
    target = processed / "synthetic_private.json"
    write_json(target, {})
    (processed / DATASET_REPORT).symlink_to(target)
    with pytest.raises(UnauthorizedArtifactError, match="link simbólico"):
        loader.load_public_aggregate(DATASET_REPORT)


@pytest.mark.parametrize("payload, state, error", [
    (None, "missing", ArtifactMissingError),
    (b"{}", "mismatch", ArtifactIntegrityError),
    (b"{broken", "matching", ArtifactIntegrityError),
    (b"{}", "matching", ArtifactSchemaError),
])
def test_aggregate_failures_do_not_invalidate_corpus(local_artifacts, payload, state, error):
    loader, processed, *_ = local_artifacts
    digest = hashlib.sha256(payload if state == "matching" else b"original").hexdigest()
    write_json(processed / INTERPRETATION_MANIFEST, {
        "schema_version": 1,
        "partition": "kmeans_k8",
        "output_sha256": {Path(BRIDGE_SUMMARY).name: digest},
    })
    if payload is not None:
        (processed / BRIDGE_SUMMARY).write_bytes(payload)
    with pytest.raises(error) as caught:
        loader.load_public_aggregate(BRIDGE_SUMMARY)
    assert caught.value.artifact == BRIDGE_SUMMARY
    assert len(loader.load_clustered_corpus()) == 3
