"""Integração da triagem com os artefatos existentes da Issue #09."""

import json

import numpy as np
import pytest

from research_atlas.analysis import bridges
from research_atlas.analysis.representatives import load_representative_inputs
from research_atlas.evaluation.pipeline import PROCESSED_DIR, sha256_file

INPUT_FILES = (
    "dataset_selected.parquet",
    "embeddings/bge-small-en-v1.5-v1/embeddings.npy",
    "embeddings/bge-small-en-v1.5-v1/metadata.parquet",
    "embeddings/bge-small-en-v1.5-v1/manifest.json",
    "clustering/v1/cluster_assignments.parquet",
    "clustering/v1/manifest.json",
)


@pytest.fixture(scope="module")
def analysis():
    before = [sha256_file(PROCESSED_DIR / name) for name in INPUT_FILES]
    articles, embeddings = load_representative_inputs()
    result = bridges.build_bridge_analysis(articles, embeddings)
    after = [sha256_file(PROCESSED_DIR / name) for name in INPUT_FILES]
    return articles, embeddings, result, before, after


def test_candidates_keep_aligned_ids_and_preserve_source_artifacts(analysis):
    articles, _, result, before, after = analysis
    candidates = result["candidates"]
    source_rows = articles.iloc[candidates["embedding_index"].to_numpy()]
    assert len(articles) == 5000
    assert before == after
    assert candidates["openalex_id"].is_unique
    assert candidates["openalex_id"].tolist() == source_rows["openalex_id"].tolist()
    assert candidates["cluster"].tolist() == source_rows["kmeans_k8"].tolist()
    assert (candidates["s1"] | candidates["s2"]).all()
    assert candidates["neighbor_count"].eq(15).all()


def test_real_neighbor_evidence_matches_direct_cosine(analysis):
    articles, embeddings, result, _, _ = analysis
    vectors = embeddings.astype(float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    for row in result["candidates"].iloc[::100].itertuples():
        scores = vectors @ vectors[row.embedding_index]
        scores[row.embedding_index] = -np.inf
        expected = np.argsort(-scores, kind="stable")[:15]
        assert [n["openalex_id"] for n in row.neighbor_evidence] == articles.iloc[expected]["openalex_id"].tolist()
        np.testing.assert_allclose(
            [n["cosine_similarity"] for n in row.neighbor_evidence], scores[expected]
        )
        other_count = int((articles.iloc[expected]["sampling_area"] != row.sampling_area).sum())
        assert row.other_neighbor_count == other_count
        assert row.s2 == (other_count >= 6)


def test_real_topic_evidence_and_priority(analysis):
    articles, _, result, _, _ = analysis
    candidates = result["candidates"]
    for row in candidates.itertuples():
        items = json.loads(articles["topics"].iloc[row.embedding_index])
        assert [item["score"] for item in items] == [item["score"] for item in row.topic_evidence]
        fields = {item["field"]["id"] for item in items if item["score"] >= bridges.MIN_TOPIC_SCORE}
        assert row.s3 == (len(fields) >= 2)
        assert row.candidate_class == ("forte" if row.s3 else "fraca")
    strong = candidates[candidates["candidate_class"] == "forte"]
    assert strong["in_cluster_7"].any()
    assert not strong.iloc[0]["in_cluster_7"]
    assert strong["in_cluster_7"].is_monotonic_increasing
