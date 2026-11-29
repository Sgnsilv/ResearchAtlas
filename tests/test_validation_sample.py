"""Testes unitários da seleção para validação humana."""

import numpy as np
import pandas as pd
import pytest

from research_atlas.analysis.validation_sample import (
    _spreadsheet_text,
    main,
    match_controls,
    select_bridge_candidates,
    select_coherence,
)


def test_coherence_selects_two_central_and_two_distinct_random_per_cluster():
    n_clusters, per_cluster = 8, 5
    total = n_clusters * per_cluster
    articles = pd.DataFrame(
        {
            "kmeans_k8": np.repeat(np.arange(n_clusters), per_cluster),
            "embedding_index": range(total),
            "openalex_id": [f"W{i}" for i in range(total)],
            "title": ["title"] * total,
            "publication_year": [2025] * total,
            "sampling_area": ["A"] * total,
            "openalex_field": ["F"] * total,
        }
    )
    vectors = np.repeat(np.eye(n_clusters), per_cluster, axis=0)
    result = select_coherence(articles, vectors, np.random.default_rng(731))
    assert result == select_coherence(articles, vectors, np.random.default_rng(731))
    assert len({row["embedding_index"] for row in result}) == 32
    for cluster in range(n_clusters):
        rows = result[cluster * 4 : (cluster + 1) * 4]
        start = cluster * per_cluster
        assert [row["group"] for row in rows] == ["central", "central", "random", "random"]
        assert [row["embedding_index"] for row in rows[:2]] == [start, start + 1]
        assert all(start + 2 <= row["embedding_index"] < start + 5 for row in rows[2:])


def test_candidate_selection_covers_distinct_pairs_and_prefers_outside_cluster_seven():
    candidates = pd.DataFrame(
        [
            (0, "A", ["A", "B"], False, "forte"),
            (1, "A", ["A", "B"], False, "forte"),
            (2, "A", ["A", "C"], True, "forte"),
            (3, "A", ["A", "C"], False, "forte"),
            (4, "A", ["A", "D", "E"], False, "fraca"),
        ],
        columns=["embedding_index", "sampling_area", "sampling_areas", "in_cluster_7", "candidate_class"],
    )
    assert select_bridge_candidates(candidates, {0}, np.random.default_rng(731), n=2) == [1, 3]
    with pytest.raises(ValueError, match="fortes distintos insuficientes"):
        select_bridge_candidates(candidates, {0, 1, 2, 3}, np.random.default_rng(731), n=1)


def test_matching_reserves_exact_pairs_then_accepts_same_area_nearest_year():
    candidates = pd.DataFrame(
        {"sampling_area": ["A", "A", "B"], "publication_year": [2021, 2022, 2021]},
        index=[1, 2, 3],
    )
    controls = pd.DataFrame(
        {"sampling_area": ["A", "A", "C", "A"], "publication_year": [2022, 2024, 2021, 2020]},
        index=[10, 11, 12, 13],
    )
    matched, unpaired = match_controls(candidates, controls, np.random.default_rng(731))
    assert matched == {2: (10, 0), 1: (13, -1)}
    assert len(unpaired) == 1
    assert unpaired[0] in {11, 12}
    assert 3 not in matched


def test_matching_detects_insufficient_controls():
    candidates = pd.DataFrame(index=[1, 2])
    with pytest.raises(ValueError, match="Controles distintos insuficientes"):
        match_controls(candidates, pd.DataFrame(index=[3]), np.random.default_rng(731))


@pytest.mark.parametrize("value", ["=1+1", "  @SUM(A1)", "-1", "+1"])
def test_spreadsheet_text_neutralizes_formulas(value):
    assert _spreadsheet_text(value) == "'" + value


def test_cli_requires_secret_and_rejects_invalid_length(tmp_path, capsys):
    output = tmp_path / "output"
    options = ["--output-dir", str(output)]
    with pytest.raises(SystemExit, match="2"):
        main(options)
    assert "--secret-file" in capsys.readouterr().err
    fixture = tmp_path / "secret"
    fixture.write_bytes(b"synthetic-too-short")
    with pytest.raises(SystemExit, match="2"):
        main([*options, "--secret-file", str(fixture)])
    assert "32 bytes" in capsys.readouterr().err
    assert not output.exists()
