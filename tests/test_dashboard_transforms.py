"""Filtros e agregações sobre recortes sintéticos e o corpus publicado."""

import pandas as pd
import pytest

from research_atlas.dashboard.loaders import DashboardLoader
from research_atlas.dashboard.transforms import CorpusFilters, filter_corpus, summarize_corpus

MEASURES = ["article_count", "denominator", "percentage"]
TABLES = {
    "by_year": ["publication_year"],
    "by_sampling_area": ["sampling_area"],
    "by_cluster": ["kmeans_k8"],
    "cluster_composition": ["kmeans_k8", "sampling_area"],
}


@pytest.fixture
def corpus():
    return pd.DataFrame({
        "openalex_id": ["W1", "W2", "W3", "W4", "W5", "W6"],
        "publication_year": [2020, 2021, 2022, 2021, 2020, 2025],
        "sampling_area": ["Medicina", "Biologia", "Clima", "Medicina", "Clima", "Biologia"],
        "kmeans_k8": [7, 7, 4, 7, 4, 7],
    }, index=[20, 3, 9, 5, 6, 17])


@pytest.fixture(scope="module")
def versioned_corpus():
    return DashboardLoader().load_clustered_corpus()


def test_full_versioned_corpus(versioned_corpus):
    summary = summarize_corpus(versioned_corpus)

    assert summary.article_count == 5000
    assert (summary.year_count, summary.sampling_area_count, summary.cluster_count) == (6, 5, 8)
    assert summary.by_year["publication_year"].tolist() == list(range(2020, 2026))
    assert summary.by_year["article_count"].tolist() == [835, 835, 835, 835, 830, 830]
    assert set(summary.by_sampling_area["sampling_area"]) == {
        "Astronomia", "Biologia", "Clima", "Engenharia", "Medicina",
    }
    assert summary.by_sampling_area["article_count"].tolist() == [1000] * 5
    assert summary.by_sampling_area["percentage"].tolist() == [20.0] * 5
    assert summary.by_cluster["kmeans_k8"].tolist() == list(range(8))
    assert summary.by_cluster["article_count"].tolist() == [522, 352, 889, 473, 654, 993, 718, 399]
    assert summary.cluster_composition["article_count"].sum() == 5000


def test_versioned_intersection(versioned_corpus):
    filters = CorpusFilters(year_range=(2020, 2020), sampling_areas=["Medicina"], clusters=[7])
    summary = summarize_corpus(versioned_corpus, filters)

    assert summary.article_count == 38
    assert (summary.year_count, summary.sampling_area_count, summary.cluster_count) == (1, 1, 1)
    for name in TABLES:
        assert getattr(summary, name)[MEASURES].iloc[0].tolist() == [38, 38, 100.0]


@pytest.mark.parametrize("options, expected", [
    ({}, ["W1", "W2", "W3", "W4", "W5", "W6"]),
    ({"year_range": [2020, 2021]}, ["W1", "W2", "W4", "W5"]),
    ({"year_range": (2021, 2021)}, ["W2", "W4"]),
    ({"sampling_areas": ["Medicina", "Clima"]}, ["W1", "W3", "W4", "W5"]),
    ({"clusters": [4]}, ["W3", "W5"]),
    ({"clusters": [4, 7, 7]}, ["W1", "W2", "W3", "W4", "W5", "W6"]),
    (
        {"year_range": (2021, 2022), "sampling_areas": ["Medicina", "Biologia"], "clusters": [4, 7]},
        ["W2", "W4"],
    ),
    (
        {"year_range": (2020, 2022), "sampling_areas": ["Medicina", "Clima"], "clusters": [4]},
        ["W3", "W5"],
    ),
])
def test_filters_apply_inclusive_intersection(corpus, options, expected):
    result = filter_corpus(corpus, CorpusFilters(**options))
    assert result["openalex_id"].tolist() == expected


@pytest.mark.parametrize("options", [
    {"year_range": []},
    {"sampling_areas": []},
    {"clusters": []},
    {"year_range": (2023, 2024)},
    {"sampling_areas": ["Engenharia"]},
    {"clusters": [0]},
    {"sampling_areas": ["Clima"], "clusters": [7]},
])
def test_empty_selection_or_intersection_preserves_table_contracts(corpus, options):
    filters = CorpusFilters(**options)
    assert filter_corpus(corpus, filters).empty

    summary = summarize_corpus(corpus, filters)
    assert summary.article_count == 0
    assert (summary.year_count, summary.sampling_area_count, summary.cluster_count) == (0, 0, 0)
    for name, dimensions in TABLES.items():
        table = getattr(summary, name)
        assert table.empty
        assert table.columns.tolist() == [*dimensions, *MEASURES]
        assert table["article_count"].dtype == table["denominator"].dtype == "int64"
        assert table["percentage"].dtype == "float64"


@pytest.mark.parametrize("options, field", [
    ({"year_range": 2021}, "year_range"),
    ({"year_range": "2020"}, "year_range"),
    ({"year_range": (2020.0, 2022)}, "year_range"),
    ({"year_range": (True, 2022)}, "year_range"),
    ({"sampling_areas": "Medicina"}, "sampling_areas"),
    ({"sampling_areas": [None]}, "sampling_areas"),
    ({"clusters": {"value": 7}}, "clusters"),
    ({"clusters": [True]}, "clusters"),
    ({"clusters": ["7"]}, "clusters"),
    ({"clusters": [7.0]}, "clusters"),
])
def test_invalid_filter_types(options, field):
    with pytest.raises(TypeError, match=field):
        CorpusFilters(**options)


@pytest.mark.parametrize("options, error", [
    ({"year_range": [2020]}, "year_range"),
    ({"year_range": [2020, 2021, 2022]}, "year_range"),
    ({"year_range": (2022, 2020)}, "year_range"),
    ({"year_range": (2019, 2020)}, "year_range"),
    ({"year_range": (2025, 2026)}, "year_range"),
    ({"sampling_areas": [""]}, "Área de amostragem inválida"),
    ({"sampling_areas": ["Medicina "]}, "Área de amostragem inválida"),
    ({"sampling_areas": ["Economia"]}, "Área de amostragem inválida"),
    ({"clusters": [-1]}, "kmeans_k8"),
    ({"clusters": [8]}, "kmeans_k8"),
])
def test_invalid_filter_values(options, error):
    with pytest.raises(ValueError, match=error):
        CorpusFilters(**options)


def test_filter_contract_snapshots_sequences():
    years = [2020, 2022]
    areas = ["Biologia", "Medicina"]
    clusters = [7]
    filters = CorpusFilters(year_range=years, sampling_areas=areas, clusters=clusters)
    years.clear()
    areas.clear()
    clusters.append(4)
    assert (filters.year_range, filters.sampling_areas, filters.clusters) == (
        (2020, 2022), ("Biologia", "Medicina"), (7,),
    )


def test_denominators_use_only_the_shared_filtered_subset(corpus):
    filters = CorpusFilters(year_range=(2020, 2021))
    summary = summarize_corpus(corpus, filters)
    assert summary.article_count == 4
    assert (summary.year_count, summary.sampling_area_count, summary.cluster_count) == (2, 3, 2)

    for name, expected_counts, expected_percentages in [
        ("by_year", [2, 2], [50.0, 50.0]),
        ("by_sampling_area", [1, 1, 2], [25.0, 25.0, 50.0]),
        ("by_cluster", [1, 3], [25.0, 75.0]),
    ]:
        table = getattr(summary, name)
        assert table.columns.tolist() == [*TABLES[name], *MEASURES]
        assert table["article_count"].tolist() == expected_counts
        assert (table["denominator"] == summary.article_count).all()
        assert table["percentage"].tolist() == expected_percentages

    assert summary.cluster_composition.columns.tolist() == [*TABLES["cluster_composition"], *MEASURES]
    assert summary.cluster_composition["article_count"].tolist() == [1, 1, 2]
    assert summary.cluster_composition["denominator"].tolist() == [1, 3, 3]
    assert summary.cluster_composition["percentage"].tolist() == pytest.approx([100, 100 / 3, 200 / 3])
    totals = summary.cluster_composition.groupby("kmeans_k8")["percentage"].sum()
    assert totals.to_dict() == pytest.approx({4: 100, 7: 100})


def test_unassigned_corpus_still_supports_sampling_summary(corpus):
    dataset = corpus.drop(columns="kmeans_k8")
    summary = summarize_corpus(dataset, CorpusFilters(sampling_areas=["Medicina"]))
    assert (summary.article_count, summary.year_count, summary.sampling_area_count) == (2, 2, 1)
    assert summary.cluster_count is None
    for name in ("by_cluster", "cluster_composition"):
        table = getattr(summary, name)
        assert table.empty
        assert table.columns.tolist() == [*TABLES[name], *MEASURES]
    assert filter_corpus(dataset, CorpusFilters(clusters=[])).empty
    with pytest.raises(ValueError, match="requer a coluna kmeans_k8"):
        summarize_corpus(dataset, CorpusFilters(clusters=[7]))


def test_order_independence_and_no_input_mutation(corpus):
    original = corpus.copy(deep=True)
    shuffled = corpus.iloc[[5, 2, 4, 1, 0, 3]]
    filters = CorpusFilters(year_range=(2020, 2022), clusters=[7, 4])

    selected = filter_corpus(corpus, filters)
    pd.testing.assert_frame_equal(
        selected.sort_index(),
        filter_corpus(shuffled, filters).sort_index(),
    )
    selected.loc[20, "sampling_area"] = "Engenharia"

    expected = summarize_corpus(corpus, filters)
    actual = summarize_corpus(shuffled, filters)
    for name in TABLES:
        pd.testing.assert_frame_equal(getattr(actual, name), getattr(expected, name))
    pd.testing.assert_frame_equal(corpus, original)
