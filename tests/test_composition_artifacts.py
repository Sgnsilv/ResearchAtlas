"""Integração da composição de clusters com os artefatos versionados."""

import json
import time

import pandas as pd
import pytest

from research_atlas.analysis.composition import (
    PRIMARY_CONFIG,
    build_cluster_composition,
    extract_primary_field,
    format_report,
    load_composition_inputs,
)
from research_atlas.evaluation.pipeline import PROCESSED_DIR, sha256_file

INPUT_FILES = (
    "dataset_selected.parquet",
    "embeddings/bge-small-en-v1.5-v1/embeddings.npy",
    "embeddings/bge-small-en-v1.5-v1/metadata.parquet",
    "embeddings/bge-small-en-v1.5-v1/manifest.json",
    "clustering/v1/cluster_assignments.parquet",
    "clustering/v1/kmeans_metrics.csv",
    "clustering/v1/manifest.json",
    "evaluation/v1/evaluation_metrics.csv",
    "evaluation/v1/manifest.json",
)

AREAS = {"Astronomia", "Biologia", "Clima", "Engenharia", "Medicina"}


@pytest.fixture(scope="module")
def run():
    before = {name: sha256_file(PROCESSED_DIR / name) for name in INPUT_FILES}

    started = time.perf_counter()
    frame = load_composition_inputs()
    results = build_cluster_composition(frame, PRIMARY_CONFIG)
    elapsed = time.perf_counter() - started

    after = {name: sha256_file(PROCESSED_DIR / name) for name in INPUT_FILES}

    return {
        "frame": frame,
        "results": results,
        "before": before,
        "after": after,
        "elapsed": elapsed,
    }


def test_artifacts_are_not_modified(run):
    assert run["before"] == run["after"]


def test_alignment_with_dataset(run):
    frame = run["frame"]
    dataset = pd.read_parquet(
        PROCESSED_DIR / "dataset_selected.parquet",
        columns=["openalex_id", "sampling_area", "topics"],
    )

    assert len(frame) == 5000
    assert frame["openalex_id"].tolist() == dataset["openalex_id"].tolist()
    assert frame["sampling_area"].tolist() == dataset["sampling_area"].tolist()
    assert frame["embedding_index"].tolist() == list(range(5000))
    assert set(frame["sampling_area"]) == AREAS
    assert frame["openalex_field"].tolist() == [
        extract_primary_field(value) for value in dataset["topics"]
    ]
    assert (frame["sampling_area"].value_counts() == 1000).all()


def test_counts_match_labels_independently(run):
    frame = run["frame"]
    counts = run["results"]["counts_area"]
    expected = pd.crosstab(frame[PRIMARY_CONFIG], frame["sampling_area"])

    assert counts.index.tolist() == list(range(8))
    assert counts.to_numpy().sum() == 5000
    assert (counts.sum(axis=1).to_numpy() == frame[PRIMARY_CONFIG].value_counts().sort_index().to_numpy()).all()
    assert (counts[expected.columns].to_numpy() == expected.to_numpy()).all()
    assert (counts.sum(axis=0) == 1000).all()


def test_cluster_sizes_match_issue_07_metrics(run):
    summary = run["results"]["summary_area"]
    metrics = pd.read_csv(PROCESSED_DIR / "clustering/v1/kmeans_metrics.csv")
    evaluation = pd.read_csv(PROCESSED_DIR / "evaluation/v1/evaluation_metrics.csv")
    row = evaluation[evaluation["config_id"] == PRIMARY_CONFIG].iloc[0]

    assert len(summary) == int(row["n_clusters"]) == 8
    assert summary["size"].max() == int(row["max_cluster_size"])
    assert summary["size"].min() == int(row["min_cluster_size"])
    assert summary["size"].max() / 5000 * 100 == pytest.approx(
        row["largest_cluster_pct_total"]
    )
    assert not metrics.empty


def test_summary_metrics_are_consistent(run):
    summary = run["results"]["summary_area"]
    proportions = run["results"]["proportions_area"]

    assert summary["size"].sum() == 5000
    assert summary["purity"].between(0.2, 1.0).all()
    assert summary["entropy_norm"].between(0.0, 1.0).all()
    assert summary["effective_number"].between(1.0, 5.0).all()
    assert (proportions.sum(axis=1) - 1).abs().max() < 1e-12
    assert (
        summary["purity"].to_numpy() == proportions.max(axis=1).to_numpy()
    ).all()
    assert summary["size_eligible"].all()
    # Maior pureza <-> menor entropia nos clusters extremos.
    assert summary.loc[summary["purity"].idxmax(), "entropy_norm"] < summary[
        "entropy_norm"
    ].median()


def test_lift_is_one_for_corpus_proportions(run):
    lifts = run["results"]["lift_area"]
    counts = run["results"]["counts_area"]

    # Distribuição de áreas do corpus é uniforme (1.000 por área).
    assert (lifts.to_numpy() == pytest.approx(
        counts.to_numpy() / counts.sum(axis=1).to_numpy()[:, None] / 0.2
    ))


def test_preliminary_mixture_signal(run):
    summary = run["results"]["summary_area"]
    mixed = summary[summary["mixture_signal"]]

    # Resultado exploratório observado: apenas o cluster 7 passa os limiares.
    assert mixed["cluster"].tolist() == [7]
    assert mixed.iloc[0]["dominant_category"] == "Medicina"
    assert "Biologia" in mixed.iloc[0]["minority_categories"]
    assert "Engenharia" in mixed.iloc[0]["minority_categories"]


def test_openalex_field_is_distinct_from_sampling_area(run):
    results = run["results"]
    frame = run["frame"]

    assert frame["openalex_field"].nunique() == 26
    assert set(results["counts_field"].columns) == set(frame["openalex_field"])
    assert results["counts_field"].to_numpy().sum() == 5000
    assert results["area_by_field"].to_numpy().sum() == 5000
    # O campo OpenAlex é mais diverso que a área de coleta dentro dos clusters.
    assert (
        results["summary_field"]["effective_number"].mean()
        > results["summary_area"]["effective_number"].mean()
    )
    assert "Medicine" in results["counts_field"].columns


def test_global_summary_and_report(run):
    glob = run["results"]["global"]
    report = format_report(run["results"])

    assert glob["n_articles"] == glob["n_clustered"] == 5000
    assert glob["n_noise"] == 0
    assert glob["n_clusters"] == 8
    assert 0.5 < glob["weighted_purity"] <= 1.0
    assert "kmeans_k8" in report
    assert "não classificação independente" in report


def test_hdbscan_secondary_config_handles_noise(run):
    results = build_cluster_composition(run["frame"], "hdbscan_eom_mcs50_ms5")

    assert results["global"]["n_noise"] > 3000
    assert results["global"]["n_clustered"] + results["global"]["n_noise"] == 5000
    assert results["counts_area"].index.min() >= 0
    assert results["global"]["n_clusters"] == 6


def test_execution_is_fast(run):
    assert run["elapsed"] < 30


def test_manifests_readable():
    manifest = json.loads(
        (PROCESSED_DIR / "clustering/v1/manifest.json").read_text()
    )

    assert manifest["dataset_articles"] == 5000
