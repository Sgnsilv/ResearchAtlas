"""Testes unitários para a triagem de candidatos a pontes."""

import json

import numpy as np
import pandas as pd
import pytest

from research_atlas.analysis.bridges import (
    CONFIRMATION_CONFIGS,
    build_bridge_analysis,
    cosine_neighbors,
    openalex_topic_evidence,
)
from research_atlas.analysis.composition import PRIMARY_CONFIG


def topic(field_id, score):
    return {"id": f"T{field_id}", "field": {"id": field_id, "display_name": "Field"}, "score": score}


def test_cosine_neighbors_excludes_self_and_breaks_ties_by_index():
    vectors = np.array([[2, 0], [1, 0], [3, 0], [0, 1], [-1, 0]])
    indices, scores = cosine_neighbors(vectors, k=2, batch_size=2)
    np.testing.assert_array_equal(indices, [[1, 2], [0, 2], [0, 1], [0, 1], [3, 0]])
    np.testing.assert_allclose(scores, [[1, 1], [1, 1], [1, 1], [0, 0], [0, -1]])


def test_cosine_neighbors_caps_k_for_small_corpus():
    indices, scores = cosine_neighbors(np.eye(2))
    np.testing.assert_array_equal(indices, [[1], [0]])
    np.testing.assert_array_equal(scores, [[0], [0]])


@pytest.mark.parametrize("vectors", [np.zeros((2, 2)), np.array([[1, 0], [np.nan, 1]])])
def test_invalid_embeddings_are_rejected(vectors):
    with pytest.raises(ValueError, match="normas"):
        cosine_neighbors(vectors)


def test_topic_evidence_preserves_roles_and_scores_at_the_cutoff():
    items = [topic("A", 0.8), topic("B", 0.1), topic("C", 0.09), topic("D", None)]
    evidence = openalex_topic_evidence(json.dumps(items), 0.1)
    assert [entry["role"] for entry in evidence] == ["primary", "secondary", "secondary", "secondary"]
    assert [entry["score"] for entry in evidence] == [0.8, 0.1, 0.09, None]
    assert [entry["eligible"] for entry in evidence] == [True, True, False, False]


@pytest.fixture
def articles():
    ward, k5 = CONFIRMATION_CONFIGS
    return pd.DataFrame(
        {
            "embedding_index": range(6),
            "openalex_id": list("abcdef"),
            "sampling_area": list("AAAABB"),
            "title": list("ABCDEF"),
            "publication_year": [2020] * 6,
            PRIMARY_CONFIG: [7, 7, 0, 0, 0, 7],
            ward: [0, 0, 1, 1, 1, 2],
            k5: [0, 0, 0, 0, 1, 0],
            "topics": [
                json.dumps(items)
                for items in (
                    [topic("1", 0.9)],
                    [topic("1", 0.8), topic("2", 0.1)],
                    [topic("1", 0.9)],
                    [],
                    [topic("1", 0.8), topic("2", 0.1)],
                    [topic("1", 0.8), topic("1", 0.1)],
                )
            ],
        },
        index=range(100, 106),
    )


def test_signals_classification_order_and_unique_pairs(articles):
    result = build_bridge_analysis(articles, np.eye(6))
    candidates = result["candidates"]
    # Each A article has exactly 2/5 neighbors from B. For B it is 4/5.
    assert candidates["openalex_id"].tolist() == list("ebcdfa")
    rows = candidates.set_index("openalex_id")
    assert rows.loc["b", "other_neighbor_share"] == 0.4
    assert rows["s2"].all()
    assert rows.loc["e", ["s1", "s2", "s3"]].tolist() == [True, True, True]
    assert rows.loc["f", ["s1", "s2", "s3"]].tolist() == [True, True, False]
    # For e, only Ward confirms. For f, only K-means k=5 confirms.
    assert [p["discordant"] for p in rows.loc["e", "partition_evidence"]] == [True, True, False]
    assert [p["discordant"] for p in rows.loc["f", "partition_evidence"]] == [True, False, True]
    assert result["area_pairs"].at["A", "B"] == 6
    assert result["area_pairs"].at["B", "A"] == 6
    assert result["area_pairs"].at["A", "A"] == 0


def test_tie_does_not_confirm_discordance(articles):
    articles.loc[104, PRIMARY_CONFIG] = 7
    result = build_bridge_analysis(articles, np.eye(6))
    row = result["candidates"].set_index("openalex_id").loc["e"]
    assert not row["s1"]
    assert row["partition_evidence"][0]["dominant_area"] is None


def test_s3_alone_does_not_enable_candidacy(articles):
    articles["sampling_area"] = "A"
    result = build_bridge_analysis(articles, np.eye(6))
    assert result["candidates"].empty
    assert result["area_pairs"].at["A", "A"] == 0


def test_rejects_reordered_articles(articles):
    with pytest.raises(ValueError, match="embedding_index"):
        build_bridge_analysis(articles.iloc[::-1], np.eye(6))


def test_s1_can_select_an_article_without_cross_area_neighbors(articles):
    ward, k5 = CONFIRMATION_CONFIGS
    expanded = articles.iloc[[0] * 17 + [5] * 16].reset_index(drop=True)
    expanded["embedding_index"] = expanded.index
    expanded["openalex_id"] = [f"W{i}" for i in expanded.index]
    expanded[[PRIMARY_CONFIG, ward, k5]] = 0
    embeddings = np.repeat(np.eye(2), [17, 16], axis=0)

    candidates = build_bridge_analysis(expanded, embeddings)["candidates"]

    assert len(candidates) == 16
    assert candidates["sampling_area"].eq("B").all()
    assert candidates["s1"].all()
    assert not candidates["s2"].any()
