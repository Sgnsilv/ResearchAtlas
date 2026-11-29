"""Integração da caracterização dos clusters com os artefatos versionados."""

import time

import numpy as np
import pandas as pd
import pytest

from research_atlas.analysis import representatives as rep
from research_atlas.analysis.composition import PRIMARY_CONFIG
from research_atlas.evaluation.pipeline import PROCESSED_DIR, sha256_file

INPUT_FILES = (
    "dataset_selected.parquet",
    "embeddings/bge-small-en-v1.5-v1/embeddings.npy",
    "embeddings/bge-small-en-v1.5-v1/metadata.parquet",
    "embeddings/bge-small-en-v1.5-v1/manifest.json",
    "clustering/v1/cluster_assignments.parquet",
    "clustering/v1/manifest.json",
    "evaluation/v1/evaluation_metrics.csv",
    "evaluation/v1/manifest.json",
)

GENERIC_AI_TERMS = {"learning", "machine learning", "deep learning", "machine"}


@pytest.fixture(scope="module")
def run():
    before = {name: sha256_file(PROCESSED_DIR / name) for name in INPUT_FILES}

    started = time.perf_counter()
    articles, embeddings = rep.load_representative_inputs()
    results = rep.build_representative_analysis(articles, embeddings, PRIMARY_CONFIG)
    elapsed = time.perf_counter() - started

    after = {name: sha256_file(PROCESSED_DIR / name) for name in INPUT_FILES}

    return {
        "articles": articles,
        "embeddings": embeddings,
        "results": results,
        "before": before,
        "after": after,
        "elapsed": elapsed,
    }


def test_artifacts_are_not_modified(run):
    assert run["before"] == run["after"]


def test_inputs_are_aligned(run):
    articles = run["articles"]
    embeddings = run["embeddings"]
    metadata = pd.read_parquet(
        PROCESSED_DIR / "embeddings/bge-small-en-v1.5-v1/metadata.parquet"
    )

    assert embeddings.shape == (5000, 384)
    assert len(articles) == 5000
    assert articles["openalex_id"].tolist() == metadata["openalex_id"].tolist()
    assert articles["embedding_index"].tolist() == list(range(5000))
    assert articles["title"].notna().all()
    assert articles["publication_year"].between(2020, 2025).all()
    assert np.allclose(np.linalg.norm(embeddings.astype(float), axis=1), 1.0, atol=1e-3)


def test_representatives_structure(run):
    reps = run["results"]["representatives"]
    summary = run["results"]["selection_summary"].set_index("cluster")

    assert list(reps.columns) == rep.REPRESENTATIVE_COLUMNS
    assert sorted(reps["cluster"].unique()) == list(range(8))
    assert not reps.duplicated(["cluster", "openalex_id"]).any()
    assert reps["title"].notna().all()

    valid = set(rep.CRITERIA_ORDER)

    for criteria in reps["criteria"]:
        assert set(criteria.split(";")) <= valid

    for cluster, group in reps.groupby("cluster"):
        nearest = group[group["nearest_rank"].notna()].sort_values("nearest_rank")
        assert nearest["nearest_rank"].tolist() == [1, 2, 3, 4, 5]
        assert group["is_random"].sum() == 3
        assert 8 <= len(group) <= 10
        assert len(group) == summary.loc[cluster, "n_selected"]

        minority = group[group["minority_rank"].notna()]
        assert len(minority) == min(2, summary.loc[cluster, "n_minority_available"])
        assert (minority["sampling_area"] != summary.loc[cluster, "dominant_area"]).all()


def test_nearest_centroid_matches_independent_computation(run):
    articles = run["articles"]
    embeddings = run["embeddings"].astype(np.float64)
    reps = run["results"]["representatives"]
    labels = articles[PRIMARY_CONFIG].to_numpy()

    for cluster in range(8):
        members = np.flatnonzero(labels == cluster)
        centroid = embeddings[members].mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        sims = embeddings[members] @ centroid
        order = members[np.lexsort((members, -sims))]

        nearest = (
            reps[(reps["cluster"] == cluster) & reps["nearest_rank"].notna()]
            .sort_values("nearest_rank")
        )

        assert nearest["embedding_index"].tolist() == order[:5].tolist()

        for _, row in reps[reps["cluster"] == cluster].iterrows():
            expected = float(embeddings[row["embedding_index"]] @ centroid)
            assert row["centroid_similarity"] == pytest.approx(expected, abs=1e-9)
            assert labels[row["embedding_index"]] == cluster


def test_representative_metadata_matches_dataset(run):
    articles = run["articles"].set_index("openalex_id")
    reps = run["results"]["representatives"]

    for _, row in reps.iterrows():
        source = articles.loc[row["openalex_id"]]
        assert source["title"] == row["title"]
        assert source["publication_year"] == row["publication_year"]
        assert source["sampling_area"] == row["sampling_area"]
        assert source["openalex_field"] == row["openalex_field"]


def test_selection_is_deterministic(run):
    again, _, _, _ = rep.select_representatives(
        run["articles"], run["embeddings"], PRIMARY_CONFIG
    )

    pd.testing.assert_frame_equal(run["results"]["representatives"], again)


def test_terms_structure_and_non_generic_content(run):
    terms = run["results"]["terms"]

    assert list(terms.columns) == rep.TERM_COLUMNS
    assert sorted(terms["cluster"].unique()) == list(range(8))

    for cluster, group in terms.groupby("cluster"):
        assert len(group) == 10
        assert group["rank"].tolist() == list(range(1, 11))
        assert group["term"].is_unique
        assert (group["z_score"] > 0).all()
        assert group["raw_rank"].is_monotonic_increasing
        assert (group["cluster_docs"] >= rep.MIN_CLUSTER_DOCS).all()
        assert (group["cluster_doc_share"] > group["rest_doc_share"]).all()
        # Termos genéricos de IA não dominam o ranking.
        assert not GENERIC_AI_TERMS & set(group["term"])


def test_terms_cover_expected_domains(run):
    terms = run["results"]["terms"]

    def top(cluster):
        return set(terms[terms["cluster"] == cluster]["term"])

    # Verificações de sanidade lexical (não são nomes científicos).
    assert {"fault", "maintenance"} & top(0)
    assert {"protein", "microscopy"} & top(1)
    assert {"observations", "space"} & top(2)
    assert {"control", "robot"} & top(3)
    assert {"gene", "genome", "genetic"} & top(4)
    assert {"climate", "weather"} & top(5)
    assert {"patients", "imaging", "images"} & top(6)
    assert {"ai", "artificial intelligence", "healthcare"} & top(7)


def test_term_matrix_parameters_are_recorded(run):
    params = run["results"]["parameters"]

    assert params["min_df"] == 5
    assert params["ngram_range"] == [1, 2]
    assert params["binary_presence"] is True
    assert params["vocabulary_size"] > 1000
    assert params["seed"] == 42
    assert run["results"]["limitations"]


def test_topics_distinguish_primary_and_secondary(run):
    topics = run["results"]["topics"]
    composition = run["results"]["composition"]

    assert list(topics.columns) == rep.TOPIC_COLUMNS
    assert set(topics["role"]) == {"primary", "secondary"}
    assert set(topics["level"]) == {"topic", "subfield", "field"}
    assert sorted(topics["cluster"].unique()) == list(range(8))

    primary_field = topics[
        (topics["role"] == "primary") & (topics["level"] == "field") & (topics["rank"] == 1)
    ].set_index("cluster")
    summary_field = composition["summary_field"].set_index("cluster")

    # O campo primário mais frequente coincide com o da Etapa 1.
    assert primary_field["name"].to_dict() == summary_field["dominant_category"].to_dict()
    assert primary_field["n_articles"].to_dict() == summary_field["dominant_count"].to_dict()


def test_primary_topic_shares_sum_to_one_and_secondary_exceed(run):
    articles = run["articles"]
    labels = articles[PRIMARY_CONFIG].to_numpy()

    table = rep.topic_distribution(articles["topics"], labels, top_n=200)

    for cluster, size in zip(*np.unique(labels, return_counts=True)):
        primary = table[
            (table["cluster"] == cluster)
            & (table["role"] == "primary")
            & (table["level"] == "field")
        ]
        secondary = table[
            (table["cluster"] == cluster)
            & (table["role"] == "secondary")
            & (table["level"] == "field")
        ]

        assert primary["n_articles"].sum() == size
        assert secondary["n_articles"].sum() >= size


def test_pairwise_contrasts(run):
    pairwise = run["results"]["pairwise"]

    assert set(pairwise) == {(0, 3), (1, 4), (7, 6)}

    for (a, b), tables in pairwise.items():
        assert set(tables) == {a, b}
        assert len(tables[a]) == len(tables[b]) == 10
        assert set(tables[a]["term"]).isdisjoint(tables[b]["term"])
        assert (tables[a]["z_score"] > 0).all()


def test_centroid_similarity_matrix(run):
    matrix = run["results"]["centroid_similarity"]

    assert matrix.shape == (8, 8)
    assert np.diag(matrix.to_numpy()) == pytest.approx(1.0)
    assert np.allclose(matrix.to_numpy(), matrix.to_numpy().T)
    assert matrix.to_numpy().max() <= 1.0 + 1e-9


def test_report_contains_sections_and_no_automatic_names(run):
    report = rep.format_report(run["results"])

    for section in (
        "Termos característicos",
        "Artigos representativos",
        "Tópicos OpenAlex",
        "Contrastes entre clusters",
        "Limitações",
    ):
        assert section in report

    assert "primary/field" in report
    assert "secondary/field" in report
    assert "Nenhum nome científico é atribuído automaticamente" in report


def test_hdbscan_config_with_noise(run):
    results = rep.build_representative_analysis(
        run["articles"],
        run["embeddings"],
        "hdbscan_eom_mcs50_ms5",
        pairs=((0, 1), (0, 99)),
    )
    labels = run["articles"]["hdbscan_eom_mcs50_ms5"].to_numpy()

    assert results["representatives"]["cluster"].min() >= 0
    assert sorted(results["representatives"]["cluster"].unique()) == list(range(6))
    assert (labels[results["representatives"]["embedding_index"]] >= 0).all()
    assert set(results["pairwise"]) == {(0, 1)}


def test_execution_is_fast(run):
    assert run["elapsed"] < 60
