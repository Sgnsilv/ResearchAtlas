"""Contratos de leitura e integridade dos artefatos de ML Experiments."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research_atlas.dashboard.experiments_loaders import (
    ALLOWED_EXPERIMENTS_ARTIFACTS,
    BGE_AGGLOMERATIVE_METRICS,
    BGE_HDBSCAN_EOM_METRICS,
    BGE_HDBSCAN_LEAF_METRICS,
    BGE_KMEANS_METRICS,
    BGE_KMEANS_STABILITY,
    ESSENTIAL_EVALUATION_CSVS,
    EXPECTED_BGE_CONFIG_COUNT,
    EXPECTED_CONCORDANCE_PAIRS,
    EXPECTED_CONFIG_COUNT,
    EXPECTED_FULL_CONFIGURATIONS,
    EXPECTED_FULL_SCOPE_COUNT,
    EXPECTED_GROUPED_SCOPE_COUNT,
    EXPECTED_IDENTICAL_PAIRS,
    EXPECTED_INVALID_CONCORDANCE_PAIRS,
    EXPECTED_SEED_STABILITY_COUNT,
    EXPECTED_TFIDF_CONFIG_COUNT,
    EXPECTED_VALID_CONCORDANCE_PAIRS,
    EXPERIMENTS_MANIFESTS,
    FULL_ARI_MATRIX,
    IDENTICAL_PARTITIONS,
    PARTITION_CONCORDANCE,
    SEED_STABILITY,
    SUPPLEMENTARY_CSVS,
    TFIDF_FINAL_CANDIDATES,
    TFIDF_K_SENSITIVITY,
    TFIDF_MANIFEST,
    TFIDF_PARAMETER_SENSITIVITY,
    TFIDF_STABILITY,
    ExperimentsLoader,
)
from research_atlas.dashboard.explorer_loaders import BGE_EMBEDDINGS
from research_atlas.dashboard.loaders import (
    ASSIGNMENTS,
    CLUSTER_MANIFEST,
    DATASET,
    DATASET_MANIFEST,
    EVALUATION_MANIFEST,
    EVALUATION_METRICS,
    PROJECT_ROOT,
    ArtifactIntegrityError,
    ArtifactMissingError,
    ArtifactSchemaError,
    UnauthorizedArtifactError,
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _write_json(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return _sha256_path(path)


def _update_eval_csv(
    processed: Path,
    artifact: str,
    frame: pd.DataFrame,
    *,
    index: bool = False,
) -> None:
    csv_path = processed / artifact
    frame.to_csv(csv_path, index=index, lineterminator="\n")
    digest = _sha256_path(csv_path)

    manifest_path = processed / EVALUATION_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files_sha256"][csv_path.name] = digest
    _write_json(manifest_path, manifest)


def _update_supplementary_csv(
    processed: Path,
    artifact: str,
    frame: pd.DataFrame,
) -> None:
    csv_path = processed / artifact
    frame.to_csv(csv_path, index=False, lineterminator="\n")
    digest = _sha256_path(csv_path)

    if artifact.startswith("clustering/"):
        sub_manifest_rel = CLUSTER_MANIFEST
    else:
        sub_manifest_rel = TFIDF_MANIFEST

    sub_manifest_path = processed / sub_manifest_rel
    sub_manifest = json.loads(sub_manifest_path.read_text(encoding="utf-8"))
    sub_manifest["files_sha256"][csv_path.name] = digest
    sub_manifest_digest = _write_json(sub_manifest_path, sub_manifest)

    eval_manifest_path = processed / EVALUATION_MANIFEST
    eval_manifest = json.loads(eval_manifest_path.read_text(encoding="utf-8"))
    eval_manifest["inputs_sha256"][sub_manifest_rel] = sub_manifest_digest
    if artifact in eval_manifest["inputs_sha256"]:
        eval_manifest["inputs_sha256"][artifact] = digest
    _write_json(eval_manifest_path, eval_manifest)


@pytest.fixture
def synthetic_experiments(tmp_path):
    processed = tmp_path / "data" / "processed"
    source = PROJECT_ROOT / "data" / "processed"
    for artifact in ALLOWED_EXPERIMENTS_ARTIFACTS:
        target = processed / artifact
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / artifact, target)
    return ExperimentsLoader(tmp_path), processed


def test_real_artifacts_bundle_and_counts_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    opened = set()
    original_open = ExperimentsLoader._open

    def observe_open(loader, artifact, checksum=None):
        opened.add(artifact)
        assert artifact in ALLOWED_EXPERIMENTS_ARTIFACTS
        return original_open(loader, artifact, checksum)

    monkeypatch.setattr(ExperimentsLoader, "_open", observe_open)
    bundle = ExperimentsLoader().load_experiments_bundle()

    assert len(ALLOWED_EXPERIMENTS_ARTIFACTS) == 18
    assert opened == ALLOWED_EXPERIMENTS_ARTIFACTS

    metrics = bundle.evaluation_metrics
    assert len(metrics) == EXPECTED_CONFIG_COUNT
    assert int(metrics["representation"].eq("bge-small-en-v1.5").sum()) == EXPECTED_BGE_CONFIG_COUNT
    assert int(metrics["representation"].eq("tfidf").sum()) == EXPECTED_TFIDF_CONFIG_COUNT
    assert int(metrics["scope"].eq("full").sum()) == EXPECTED_FULL_SCOPE_COUNT
    assert int(metrics["scope"].eq("grouped_only").sum()) == EXPECTED_GROUPED_SCOPE_COUNT
    assert metrics["valid"].all()

    tfidf_rows = metrics.loc[metrics["representation"].eq("tfidf")]
    assert tfidf_rows["davies_bouldin"].isna().all()
    assert tfidf_rows["calinski_harabasz"].isna().all()
    assert not (tfidf_rows["davies_bouldin"].fillna(-1.0) == 0.0).any()
    assert tfidf_rows["davies_bouldin_unavailable_reason"].eq("matriz_esparsa_nao_densificada").all()
    assert tfidf_rows["calinski_harabasz_unavailable_reason"].eq("matriz_esparsa_nao_densificada").all()

    stability = bundle.seed_stability
    assert len(stability) == EXPECTED_SEED_STABILITY_COUNT
    assert stability["n_seeds"].eq(5).all()
    assert stability["n_seed_pairs"].eq(10).all()

    concordance = bundle.partition_concordance
    assert len(concordance) == EXPECTED_CONCORDANCE_PAIRS
    assert int(concordance["valid"].sum()) == EXPECTED_VALID_CONCORDANCE_PAIRS
    assert int((~concordance["valid"]).sum()) == EXPECTED_INVALID_CONCORDANCE_PAIRS
    invalid_pairs = concordance.loc[~concordance["valid"]]
    assert invalid_pairs["ari"].isna().all()
    assert invalid_pairs["ari_unavailable_reason"].eq("menos_de_2_clusters_na_intersecao").all()

    matrix = bundle.full_ari_matrix
    assert matrix.shape == (13, 13)
    assert list(matrix.index) == list(EXPECTED_FULL_CONFIGURATIONS)
    assert list(matrix.columns) == list(EXPECTED_FULL_CONFIGURATIONS)
    np.testing.assert_allclose(matrix.to_numpy(), matrix.T.to_numpy(), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.diag(matrix.to_numpy()), 1.0, rtol=0.0, atol=1e-15)

    identical = bundle.identical_partitions
    assert len(identical) == EXPECTED_IDENTICAL_PAIRS
    assert list(zip(identical["config_a"], identical["config_b"], strict=True)) == [
        ("hdbscan_eom_mcs20_ms5", "hdbscan_eom_mcs30_ms5"),
        ("hdbscan_eom_mcs50_ms10", "hdbscan_eom_mcs100_ms10"),
    ]

    supp = bundle.supplementary
    assert dict(supp.unavailable) == {}
    assert len(supp.bge_kmeans_metrics) == 14
    assert len(supp.bge_kmeans_stability) == 4
    assert len(supp.bge_agglomerative_metrics) == 3
    assert len(supp.bge_hdbscan_eom_metrics) == 9
    assert len(supp.bge_hdbscan_leaf_metrics) == 2
    assert len(supp.tfidf_k_sensitivity) == 14
    assert len(supp.tfidf_parameter_sensitivity) == 4
    assert len(supp.tfidf_final_candidates) == 3
    assert len(supp.tfidf_stability) == 3

    prov = bundle.provenance
    assert prov.version == "1"
    assert prov.issue == "#08"
    assert prov.dataset_articles == 5000
    assert prov.kmeans_stability_seeds == (11, 21, 42, 73, 101)
    assert prov.parameters["resampling_stability_executed"] is False


@pytest.mark.parametrize("artifact", [
    "../dataset_selected.parquet",
    "/tmp/private.csv",
    "dataset_selected.parquet",
    ASSIGNMENTS,
    BGE_EMBEDDINGS,
    "tfidf_baseline/v1/tfidf_assignments.parquet",
    "interpretation/validation/v1/validation_key.csv",
    "interpretation/validation/v1/reviewer_human_block_a.csv",
    "interpretation/bridge_candidates.csv",
    "audit/pilot_audit_sample.csv",
])
def test_rejects_private_or_unlisted_artifacts(synthetic_experiments, artifact):
    loader, _ = synthetic_experiments
    with pytest.raises(UnauthorizedArtifactError):
        with loader._open(artifact):
            pytest.fail(f"Artefato não autorizado aberto: {artifact}")


def test_rejects_allowlisted_symlink(synthetic_experiments):
    loader, processed = synthetic_experiments
    path = processed / EVALUATION_METRICS
    redirected = path.with_name("redirected_metrics.csv")
    path.rename(redirected)
    path.symlink_to(redirected)
    with pytest.raises(UnauthorizedArtifactError, match="link simbólico"):
        loader.load_experiments_bundle()


@pytest.mark.parametrize("essential", [EVALUATION_MANIFEST, *ESSENTIAL_EVALUATION_CSVS])
def test_missing_essential_artifact_raises_missing_error(synthetic_experiments, essential):
    loader, processed = synthetic_experiments
    (processed / essential).unlink()
    with pytest.raises(ArtifactMissingError) as caught:
        loader.load_experiments_bundle()
    assert caught.value.artifact == essential


@pytest.mark.parametrize("supplementary, attr", [
    (BGE_KMEANS_METRICS, "bge_kmeans_metrics"),
    (BGE_KMEANS_STABILITY, "bge_kmeans_stability"),
    (BGE_AGGLOMERATIVE_METRICS, "bge_agglomerative_metrics"),
    (BGE_HDBSCAN_EOM_METRICS, "bge_hdbscan_eom_metrics"),
    (BGE_HDBSCAN_LEAF_METRICS, "bge_hdbscan_leaf_metrics"),
    (TFIDF_K_SENSITIVITY, "tfidf_k_sensitivity"),
    (TFIDF_PARAMETER_SENSITIVITY, "tfidf_parameter_sensitivity"),
    (TFIDF_FINAL_CANDIDATES, "tfidf_final_candidates"),
    (TFIDF_STABILITY, "tfidf_stability"),
])
def test_missing_supplementary_csv_preserves_main_evaluation_with_explicit_unavailability(
    synthetic_experiments, supplementary, attr
):
    loader, processed = synthetic_experiments
    (processed / supplementary).unlink()
    bundle = loader.load_experiments_bundle()

    assert len(bundle.evaluation_metrics) == EXPECTED_CONFIG_COUNT
    assert len(bundle.seed_stability) == EXPECTED_SEED_STABILITY_COUNT
    assert len(bundle.partition_concordance) == EXPECTED_CONCORDANCE_PAIRS
    assert bundle.full_ari_matrix.shape == (13, 13)
    assert getattr(bundle.supplementary, attr) is None
    assert supplementary in bundle.supplementary.unavailable
    assert "Arquivo ausente" in bundle.supplementary.unavailable[supplementary]


def test_missing_tfidf_manifest_marks_only_parameter_sensitivity_unavailable(synthetic_experiments):
    loader, processed = synthetic_experiments
    (processed / TFIDF_MANIFEST).unlink()
    bundle = loader.load_experiments_bundle()

    assert len(bundle.evaluation_metrics) == EXPECTED_CONFIG_COUNT
    assert bundle.supplementary.tfidf_k_sensitivity is not None
    assert bundle.supplementary.tfidf_parameter_sensitivity is None
    assert TFIDF_PARAMETER_SENSITIVITY in bundle.supplementary.unavailable


@pytest.mark.parametrize("artifact", [
    EVALUATION_METRICS,
    SEED_STABILITY,
    PARTITION_CONCORDANCE,
    FULL_ARI_MATRIX,
    IDENTICAL_PARTITIONS,
    BGE_KMEANS_METRICS,
    TFIDF_PARAMETER_SENSITIVITY,
    CLUSTER_MANIFEST,
    TFIDF_MANIFEST,
    DATASET_MANIFEST,
])
def test_corrupted_file_fails_integrity_and_is_not_masked_as_missing(
    synthetic_experiments, artifact
):
    loader, processed = synthetic_experiments
    (processed / artifact).write_bytes(b"corrupted content")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 divergente"):
        loader.load_experiments_bundle()


@pytest.mark.parametrize("manifest_rel", [EVALUATION_MANIFEST, CLUSTER_MANIFEST, TFIDF_MANIFEST])
def test_invalid_manifest_version_is_rejected(synthetic_experiments, manifest_rel):
    loader, processed = synthetic_experiments
    path = processed / manifest_rel
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["version"] = "2"
    digest = _write_json(path, payload)

    if manifest_rel != EVALUATION_MANIFEST:
        eval_path = processed / EVALUATION_MANIFEST
        eval_payload = json.loads(eval_path.read_text(encoding="utf-8"))
        eval_payload["inputs_sha256"][manifest_rel] = digest
        _write_json(eval_path, eval_payload)

    with pytest.raises(ArtifactSchemaError, match="versão 1"):
        loader.load_experiments_bundle()


@pytest.mark.parametrize("sub_manifest, field", [
    (DATASET_MANIFEST, "dataset_sha256"),
    (DATASET_MANIFEST, "embedding_file_sha256"),
    (CLUSTER_MANIFEST, "embedding_sha256"),
    (TFIDF_MANIFEST, "dataset_sha256"),
])
def test_cross_manifest_provenance_mismatch_is_rejected(
    synthetic_experiments, sub_manifest, field
):
    loader, processed = synthetic_experiments
    path = processed / sub_manifest
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = "f" * 64
    digest = _write_json(path, payload)

    eval_path = processed / EVALUATION_MANIFEST
    eval_payload = json.loads(eval_path.read_text(encoding="utf-8"))
    eval_payload["inputs_sha256"][sub_manifest] = digest
    _write_json(eval_path, eval_payload)

    with pytest.raises(ArtifactIntegrityError):
        loader.load_experiments_bundle()


def test_cross_manifest_file_hash_mismatch_in_clustering_manifest_is_rejected(
    synthetic_experiments,
):
    loader, processed = synthetic_experiments
    cluster_path = processed / CLUSTER_MANIFEST
    cluster_payload = json.loads(cluster_path.read_text(encoding="utf-8"))
    cluster_payload["files_sha256"]["kmeans_metrics.csv"] = "e" * 64
    digest = _write_json(cluster_path, cluster_payload)

    eval_path = processed / EVALUATION_MANIFEST
    eval_payload = json.loads(eval_path.read_text(encoding="utf-8"))
    eval_payload["inputs_sha256"][CLUSTER_MANIFEST] = digest
    _write_json(eval_path, eval_payload)

    with pytest.raises(ArtifactIntegrityError, match="kmeans_metrics.csv diverge"):
        loader.load_experiments_bundle()


def test_rejects_duplicate_or_missing_configurations_in_evaluation_metrics(synthetic_experiments):
    loader, processed = synthetic_experiments
    frame = pd.read_csv(processed / EVALUATION_METRICS)

    duplicated = frame.copy()
    duplicated.loc[1, "config_id"] = duplicated.loc[0, "config_id"]
    _update_eval_csv(processed, EVALUATION_METRICS, duplicated)
    with pytest.raises(ArtifactSchemaError, match="config_id duplicado"):
        loader.load_experiments_bundle()

    short = frame.iloc[:-1].copy()
    _update_eval_csv(processed, EVALUATION_METRICS, short)
    with pytest.raises(ArtifactSchemaError, match="Esperadas 24 configurações"):
        loader.load_experiments_bundle()


def test_rejects_inconsistent_denominators_or_coverage_in_evaluation_metrics(synthetic_experiments):
    loader, processed = synthetic_experiments
    frame = pd.read_csv(processed / EVALUATION_METRICS)

    bad_sum = frame.copy()
    bad_sum.loc[0, "grouped_articles"] = 4999
    _update_eval_csv(processed, EVALUATION_METRICS, bad_sum)
    with pytest.raises(ArtifactSchemaError, match="grouped_articles \\+ noise_articles"):
        loader.load_experiments_bundle()

    bad_cov = frame.copy()
    bad_cov.loc[8, "coverage_pct"] = 50.0
    _update_eval_csv(processed, EVALUATION_METRICS, bad_cov)
    with pytest.raises(ArtifactSchemaError, match="coverage_pct"):
        loader.load_experiments_bundle()


def test_rejects_zero_filled_or_unjustified_unavailable_tfidf_metrics(synthetic_experiments):
    loader, processed = synthetic_experiments
    frame = pd.read_csv(processed / EVALUATION_METRICS)

    zero_filled = frame.copy()
    zero_filled.loc[zero_filled["representation"].eq("tfidf"), "davies_bouldin"] = 0.0
    _update_eval_csv(processed, EVALUATION_METRICS, zero_filled)
    with pytest.raises(ArtifactSchemaError):
        loader.load_experiments_bundle()

    positive_filled = frame.copy()
    positive_filled.loc[positive_filled["representation"].eq("tfidf"), "davies_bouldin"] = 1.5
    _update_eval_csv(processed, EVALUATION_METRICS, positive_filled)
    with pytest.raises(ArtifactSchemaError, match="não devem conter Davies-Bouldin"):
        loader.load_experiments_bundle()

    missing_reason = frame.copy()
    missing_reason.loc[missing_reason["representation"].eq("tfidf"), "davies_bouldin_unavailable_reason"] = ""
    _update_eval_csv(processed, EVALUATION_METRICS, missing_reason)
    with pytest.raises(ArtifactSchemaError, match="matriz_esparsa_nao_densificada"):
        loader.load_experiments_bundle()


def test_rejects_invalid_metric_domains_and_column_schemas(synthetic_experiments):
    loader, processed = synthetic_experiments
    frame = pd.read_csv(processed / EVALUATION_METRICS)

    out_of_bounds = frame.copy()
    out_of_bounds.loc[0, "silhouette"] = 1.25
    _update_eval_csv(processed, EVALUATION_METRICS, out_of_bounds)
    with pytest.raises(ArtifactSchemaError, match="silhouette fora do domínio"):
        loader.load_experiments_bundle()

    dropped_col = frame.drop(columns=["comparability_group"])
    _update_eval_csv(processed, EVALUATION_METRICS, dropped_col)
    with pytest.raises(ArtifactSchemaError, match="comparability_group"):
        loader.load_experiments_bundle()


def test_rejects_invalid_seed_stability_bounds_or_counts(synthetic_experiments):
    loader, processed = synthetic_experiments
    frame = pd.read_csv(processed / SEED_STABILITY)

    inverted = frame.copy()
    inverted.loc[0, "ari_min"] = 0.999
    inverted.loc[0, "ari_mean"] = 0.950
    _update_eval_csv(processed, SEED_STABILITY, inverted)
    with pytest.raises(ArtifactSchemaError, match="ari_min <= ari_mean <= ari_max"):
        loader.load_experiments_bundle()

    short = frame.iloc[:-1].copy()
    _update_eval_csv(processed, SEED_STABILITY, short)
    with pytest.raises(ArtifactSchemaError, match="7 configurações"):
        loader.load_experiments_bundle()


def test_rejects_invalid_partition_concordance_pairs_and_zero_filled_invalid_ari(
    synthetic_experiments,
):
    loader, processed = synthetic_experiments
    frame = pd.read_csv(processed / PARTITION_CONCORDANCE)

    zero_ari = frame.copy()
    zero_ari.loc[~zero_ari["valid"], "ari"] = 0.0
    _update_eval_csv(processed, PARTITION_CONCORDANCE, zero_ari)
    with pytest.raises(ArtifactSchemaError, match="Pares inválidos não podem ter valor numérico de ARI"):
        loader.load_experiments_bundle()

    duplicate_pair = frame.copy()
    duplicate_pair.loc[1, "config_a"] = duplicate_pair.loc[0, "config_b"]
    duplicate_pair.loc[1, "config_b"] = duplicate_pair.loc[0, "config_a"]
    _update_eval_csv(processed, PARTITION_CONCORDANCE, duplicate_pair)
    with pytest.raises(ArtifactSchemaError, match="Pares duplicados"):
        loader.load_experiments_bundle()


def test_rejects_asymmetric_or_non_unit_diagonal_or_divergent_ari_matrix(synthetic_experiments):
    loader, processed = synthetic_experiments
    matrix = pd.read_csv(processed / FULL_ARI_MATRIX, index_col=0)

    asymmetric = matrix.copy()
    asymmetric.iloc[0, 1] = 0.123456
    _update_eval_csv(processed, FULL_ARI_MATRIX, asymmetric, index=True)
    with pytest.raises(ArtifactSchemaError, match="simétrica"):
        loader.load_experiments_bundle()

    bad_diag = matrix.copy()
    bad_diag.iloc[0, 0] = 0.99
    _update_eval_csv(processed, FULL_ARI_MATRIX, bad_diag, index=True)
    with pytest.raises(ArtifactSchemaError, match="Diagonal"):
        loader.load_experiments_bundle()

    divergent = matrix.copy()
    divergent.iloc[0, 1] = 0.5
    divergent.iloc[1, 0] = 0.5
    _update_eval_csv(processed, FULL_ARI_MATRIX, divergent, index=True)
    with pytest.raises(ArtifactIntegrityError, match="diverge de partition_concordance.csv"):
        loader.load_experiments_bundle()


def test_rejects_invalid_identical_partitions_or_supplementary_k_sweep(synthetic_experiments):
    loader, processed = synthetic_experiments
    identical = pd.read_csv(processed / IDENTICAL_PARTITIONS)

    bad_sig = identical.copy()
    bad_sig.loc[0, "partition_signature"] = "invalid_sha"
    _update_eval_csv(processed, IDENTICAL_PARTITIONS, bad_sig)
    with pytest.raises(ArtifactSchemaError, match="partition_signature"):
        loader.load_experiments_bundle()

    _update_eval_csv(processed, IDENTICAL_PARTITIONS, identical)
    sweep = pd.read_csv(processed / BGE_KMEANS_METRICS)
    _update_supplementary_csv(processed, BGE_KMEANS_METRICS, sweep.iloc[:-1])
    with pytest.raises(ArtifactSchemaError, match="k=2..15"):
        loader.load_experiments_bundle()
