"""Testes unitários da composição de clusters (dados sintéticos)."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from research_atlas.analysis.composition import (
    SUMMARY_COLUMNS,
    build_cluster_composition,
    count_table,
    effective_number,
    extract_primary_field,
    format_summary_table,
    global_summary,
    lift_table,
    load_composition_inputs,
    normalized_entropy,
    ordered_categories,
    proportion_table,
    summarize_composition,
)
from research_atlas.evaluation.pipeline import sha256_file

AREAS = ["A", "B", "C"]


def _synthetic_frame() -> pd.DataFrame:
    # cluster 0: 40 A, 12 B, 3 C  (B relevante: 12 >= 10 e 21,8% >= 10%)
    # cluster 1: 30 B               (puro)
    # cluster 2: 9 C, 1 A           (pequeno)
    # ruído (-1): 5 C
    rows = (
        [(0, "A")] * 40
        + [(0, "B")] * 12
        + [(0, "C")] * 3
        + [(1, "B")] * 30
        + [(2, "C")] * 9
        + [(2, "A")] * 1
        + [(-1, "C")] * 5
    )
    frame = pd.DataFrame(rows, columns=["config", "sampling_area"])
    frame["openalex_field"] = np.where(
        frame["sampling_area"] == "A", "Física", "Biologia"
    )
    frame["embedding_index"] = np.arange(len(frame))
    frame["openalex_id"] = [f"W{i}" for i in range(len(frame))]
    frame = frame.rename(columns={"config": "kmeans_demo"})

    return frame


def test_count_table_counts_and_excludes_noise():
    frame = _synthetic_frame()

    counts = count_table(
        frame["kmeans_demo"], frame["sampling_area"], category_order=AREAS
    )

    assert counts.index.tolist() == [0, 1, 2]
    assert counts.columns.tolist() == AREAS
    assert counts.loc[0].tolist() == [40, 12, 3]
    assert counts.loc[1].tolist() == [0, 30, 0]
    assert counts.loc[2].tolist() == [1, 0, 9]
    assert counts.to_numpy().sum() == len(frame) - 5


def test_count_table_without_noise_label_rejects_negative_labels():
    frame = _synthetic_frame()

    with pytest.raises(ValueError, match="negativos"):
        count_table(
            frame["kmeans_demo"],
            frame["sampling_area"],
            category_order=AREAS,
            noise_label=None,
        )


@pytest.mark.parametrize(
    "labels, categories, message",
    [
        (pd.Series([0, 1]), pd.Series(["A"]), "tamanhos"),
        (pd.Series([0.0, 1.0]), pd.Series(["A", "B"]), "inteiros"),
        (pd.Series([0, None], dtype="Int64"), pd.Series(["A", "B"]), "ausentes"),
        (pd.Series([0, 1]), pd.Series(["A", None]), "ausentes"),
    ],
)
def test_count_table_validates_inputs(labels, categories, message):
    with pytest.raises(ValueError, match=message):
        count_table(labels, categories, category_order=["A", "B"])


def test_count_table_rejects_unknown_category():
    with pytest.raises(ValueError, match="fora da ordem"):
        count_table(pd.Series([0, 1]), pd.Series(["A", "Z"]), category_order=["A"])


def test_proportion_table_rows_sum_to_one():
    counts = pd.DataFrame([[2, 2], [1, 3]], columns=["x", "y"])

    proportions = proportion_table(counts)

    assert proportions.sum(axis=1).tolist() == [1.0, 1.0]
    assert proportions.loc[1, "y"] == 0.75

    with pytest.raises(ValueError, match="sem artigos"):
        proportion_table(pd.DataFrame([[0, 0]], columns=["x", "y"]))


def test_normalized_entropy_known_values():
    assert normalized_entropy(np.array([10, 0, 0, 0, 0]), 5) == 0.0
    assert normalized_entropy(np.array([4, 4, 4, 4, 4]), 5) == pytest.approx(1.0)
    assert normalized_entropy(np.array([5, 5, 0]), 3) == pytest.approx(
        math.log(2) / math.log(3)
    )
    # Invariante à escala das contagens.
    assert normalized_entropy(np.array([1, 3]), 2) == pytest.approx(
        normalized_entropy(np.array([100, 300]), 2)
    )


def test_normalized_entropy_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="2 categorias"):
        normalized_entropy(np.array([3]), 1)

    with pytest.raises(ValueError, match="vazias"):
        normalized_entropy(np.array([0, 0]), 2)


def test_effective_number_known_values():
    assert effective_number(np.array([10, 0, 0])) == pytest.approx(1.0)
    assert effective_number(np.array([5, 5])) == pytest.approx(2.0)
    assert effective_number(np.array([1, 1, 1, 1])) == pytest.approx(4.0)
    assert effective_number(np.array([3, 1])) == pytest.approx(1 / (0.75**2 + 0.25**2))

    with pytest.raises(ValueError, match="vazias"):
        effective_number(np.array([0, 0]))


def test_lift_table_relative_to_reference():
    counts = pd.DataFrame([[8, 2], [2, 8]], columns=["x", "y"])
    reference = pd.Series({"x": 500, "y": 500})

    lifts = lift_table(counts, reference)

    assert lifts.loc[0, "x"] == pytest.approx(1.6)
    assert lifts.loc[0, "y"] == pytest.approx(0.4)

    skewed = pd.Series({"x": 800, "y": 200})
    assert lift_table(counts, skewed).loc[0, "x"] == pytest.approx(0.8 / 0.8)

    with pytest.raises(ValueError, match="referência"):
        lift_table(counts, pd.Series({"x": 10, "y": 0}))


def test_summarize_composition_flags_and_metrics():
    frame = _synthetic_frame()
    counts = count_table(
        frame["kmeans_demo"], frame["sampling_area"], category_order=AREAS
    )
    reference = frame["sampling_area"].value_counts().reindex(AREAS)

    summary = summarize_composition(
        counts, reference, min_cluster_size=50, minority_min_articles=10
    ).set_index("cluster")

    assert list(summarize_composition(counts, reference).columns) == SUMMARY_COLUMNS

    assert summary.loc[0, "size"] == 55
    assert summary.loc[0, "dominant_category"] == "A"
    assert summary.loc[0, "purity"] == pytest.approx(40 / 55)
    assert bool(summary.loc[0, "size_eligible"]) is True
    assert bool(summary.loc[0, "mixture_signal"]) is True
    assert summary.loc[0, "minority_categories"].startswith("B (12; 21.8%)")
    # C tem 3 artigos (5,5%): abaixo dos dois limiares.
    assert "C (" not in summary.loc[0, "minority_categories"]
    assert summary.loc[0, "n_minority_categories"] == 1

    assert summary.loc[1, "purity"] == 1.0
    assert summary.loc[1, "entropy_norm"] == 0.0
    assert summary.loc[1, "effective_number"] == pytest.approx(1.0)
    assert bool(summary.loc[1, "mixture_signal"]) is False
    assert bool(summary.loc[1, "size_eligible"]) is False

    # Cluster 2: A tem 1 artigo (10%) mas < 10 artigos -> sem sinal.
    assert summary.loc[2, "dominant_category"] == "C"
    assert bool(summary.loc[2, "mixture_signal"]) is False


def test_minority_requires_both_share_and_count():
    counts = pd.DataFrame(
        [[95, 5], [80, 20], [900, 100], [91, 9]],
        columns=["x", "y"],
    )
    reference = pd.Series({"x": 1000, "y": 1000})

    summary = summarize_composition(counts, reference).set_index("cluster")

    # 5% e 9 artigos: abaixo dos dois limiares.
    assert not summary.loc[0, "mixture_signal"]
    # 20% e 20 artigos: ambos satisfeitos.
    assert summary.loc[1, "mixture_signal"]
    # 10% exatos e 100 artigos: limiar inclusivo.
    assert summary.loc[2, "mixture_signal"]
    # 9% e 9 artigos.
    assert not summary.loc[3, "mixture_signal"]


def test_summarize_tie_is_deterministic_by_column_order():
    counts = pd.DataFrame([[5, 5]], columns=["b", "a"])
    reference = pd.Series({"b": 10, "a": 10})

    summary = summarize_composition(counts, reference)

    assert summary.loc[0, "dominant_category"] == "b"


def test_ordered_categories_by_frequency_then_name():
    values = pd.Series(["b", "a", "c", "c", "c", "a"])

    assert ordered_categories(values) == ["c", "a", "b"]


def test_build_cluster_composition_end_to_end_synthetic():
    frame = _synthetic_frame()

    results = build_cluster_composition(frame, "kmeans_demo")

    assert results["config_id"] == "kmeans_demo"
    assert results["counts_area"].to_numpy().sum() == 100 - 5
    assert results["counts_field"].to_numpy().sum() == 100 - 5
    assert results["area_by_field"].to_numpy().sum() == 100
    assert results["global"]["n_noise"] == 5
    assert results["global"]["n_clusters"] == 3
    assert results["global"]["n_mixture_signal"] == 1
    assert results["reference_area"].sum() == 100

    # Cluster 1 só tem B, que é "Biologia" no campo OpenAlex.
    assert results["summary_field"].set_index("cluster").loc[1, "purity"] == 1.0

    weighted = global_summary(results["summary_area"], 100)
    assert 0.0 < weighted["weighted_purity"] <= 1.0


def test_build_cluster_composition_rejects_invalid_config():
    frame = _synthetic_frame()

    with pytest.raises(ValueError, match="inexistente"):
        build_cluster_composition(frame, "nao_existe")

    with pytest.raises(ValueError, match="não é uma configuração"):
        build_cluster_composition(frame, "sampling_area")


def test_format_summary_table_contains_expected_columns():
    frame = _synthetic_frame()
    results = build_cluster_composition(frame, "kmeans_demo")

    text = format_summary_table(results["summary_area"])

    for header in ("cluster", "dominante", "pureza", "entropia", "mistura"):
        assert header in text
    assert "sinal" in text

    without = format_summary_table(
        results["summary_field"], include_mixture=False
    )
    assert "mistura" not in without


def test_extract_primary_field():
    topics = [
        {"id": "T1", "field": {"id": "f1", "display_name": "Medicine"}},
        {"id": "T2", "field": {"id": "f2", "display_name": "Physics"}},
    ]

    assert extract_primary_field(json.dumps(topics)) == "Medicine"

    with pytest.raises(ValueError, match="sem tópicos"):
        extract_primary_field("[]")

    with pytest.raises(ValueError, match="sem campo"):
        extract_primary_field(json.dumps([{"id": "T1", "field": None}]))


# --- validação de alinhamento -------------------------------------------------


def _write_artifacts(root, *, n=6, mutate=None):
    """Cria um conjunto mínimo e consistente de artefatos em ``root``."""
    ids = [f"W{i}" for i in range(n)]
    areas = ["A", "A", "A", "B", "B", "B"][:n]
    topics = [
        json.dumps(
            [
                {
                    "id": f"T{i}",
                    "display_name": "t",
                    "score": 0.9,
                    "field": {"id": "f", "display_name": "Física"},
                }
            ]
        )
        for i in range(n)
    ]

    dataset = pd.DataFrame(
        {
            "openalex_id": ids,
            "sampling_area": areas,
            "primary_topic_id": [f"T{i}" for i in range(n)],
            "topics": topics,
        }
    )
    metadata = pd.DataFrame(
        {
            "embedding_index": np.arange(n),
            "openalex_id": ids,
            "sampling_area": areas,
        }
    )
    assignments = pd.DataFrame(
        {
            "embedding_index": np.arange(n),
            "openalex_id": ids,
            "sampling_area": areas,
            "kmeans_k8": np.array([0, 0, 1, 1, 2, 2][:n], dtype="int32"),
        }
    )

    if mutate:
        dataset, metadata, assignments = mutate(dataset, metadata, assignments)

    (root / "embeddings/bge-small-en-v1.5-v1").mkdir(parents=True)
    (root / "clustering/v1").mkdir(parents=True)

    dataset.to_parquet(root / "dataset_selected.parquet")
    metadata.to_parquet(root / "embeddings/bge-small-en-v1.5-v1/metadata.parquet")
    assignments.to_parquet(root / "clustering/v1/cluster_assignments.parquet")

    (root / "embeddings/bge-small-en-v1.5-v1/manifest.json").write_text(
        json.dumps(
            {
                "dataset_sha256": sha256_file(root / "dataset_selected.parquet"),
                "embedding_file_sha256": "abc",
                "article_count": n,
            }
        )
    )
    (root / "clustering/v1/manifest.json").write_text(
        json.dumps(
            {
                "dataset_articles": n,
                "embedding_sha256": "abc",
                "files_sha256": {
                    "cluster_assignments.parquet": sha256_file(
                        root / "clustering/v1/cluster_assignments.parquet"
                    )
                },
            }
        )
    )


def test_load_composition_inputs_synthetic_ok(tmp_path):
    _write_artifacts(tmp_path)

    frame = load_composition_inputs(tmp_path)

    assert len(frame) == 6
    assert frame["openalex_field"].eq("Física").all()
    assert frame["kmeans_k8"].tolist() == [0, 0, 1, 1, 2, 2]
    assert frame.columns.tolist() == [
        "embedding_index",
        "openalex_id",
        "sampling_area",
        "openalex_field",
        "kmeans_k8",
    ]


def test_load_composition_inputs_detects_hash_mismatch(tmp_path):
    _write_artifacts(tmp_path)
    manifest_path = tmp_path / "clustering/v1/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files_sha256"]["cluster_assignments.parquet"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="Checksum divergente"):
        load_composition_inputs(tmp_path)


def test_load_composition_inputs_detects_id_misalignment(tmp_path):
    def swap_ids(dataset, metadata, assignments):
        assignments = assignments.copy()
        assignments.loc[[0, 1], "openalex_id"] = ["W1", "W0"]

        return dataset, metadata, assignments

    _write_artifacts(tmp_path, mutate=swap_ids)

    with pytest.raises(ValueError, match="Identificadores divergentes"):
        load_composition_inputs(tmp_path)


def test_load_composition_inputs_detects_area_divergence(tmp_path):
    def change_area(dataset, metadata, assignments):
        metadata = metadata.copy()
        metadata.loc[0, "sampling_area"] = "B"

        return dataset, metadata, assignments

    _write_artifacts(tmp_path, mutate=change_area)

    with pytest.raises(ValueError, match="sampling_area divergente em metadados"):
        load_composition_inputs(tmp_path)


def test_load_composition_inputs_detects_wrong_order(tmp_path):
    def shuffle(dataset, metadata, assignments):
        assignments = assignments.iloc[::-1].reset_index(drop=True)

        return dataset, metadata, assignments

    _write_artifacts(tmp_path, mutate=shuffle)

    with pytest.raises(ValueError, match="fora da ordem"):
        load_composition_inputs(tmp_path)


def test_load_composition_inputs_detects_primary_topic_divergence(tmp_path):
    def break_topic(dataset, metadata, assignments):
        dataset = dataset.copy()
        dataset.loc[0, "primary_topic_id"] = "OUTRO"

        return dataset, metadata, assignments

    _write_artifacts(tmp_path, mutate=break_topic)

    with pytest.raises(ValueError, match="primary_topic_id divergente"):
        load_composition_inputs(tmp_path)
