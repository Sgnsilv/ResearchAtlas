"""Recortes e correspondência entre projeção e partições publicadas."""

import pandas as pd
import pytest

from research_atlas.dashboard.explorer_loaders import CLUSTER_CONFIGURATIONS, ExplorerLoader
from research_atlas.dashboard.explorer_transforms import (
    LABEL,
    ConfigurationUnavailableError,
    align_projection,
    dominant_cluster,
    observed_labels,
    slice_projection,
)
from research_atlas.dashboard.loaders import ID, ArtifactIntegrityError
from research_atlas.dashboard.transforms import CorpusFilters

REFERENCE = "kmeans_k8"
LEAF = "hdbscan_leaf_mcs20_ms5"


@pytest.fixture
def example():
    return pd.DataFrame({
        ID: ["W1", "W2", "W3", "W4"],
        "title": ["A", "B", "C", "D"],
        "publication_year": [2020, 2021, 2021, 2025],
        "sampling_area": ["Medicina", "Biologia", "Medicina", "Medicina"],
        "x": [1.0, 2.0, 3.0, 4.0],
        "y": [9.0, 8.0, 7.0, 6.0],
        REFERENCE: [7, 3, 7, 0],
        LEAF: [-1, 0, 17, 17],
    })


def test_real_projection_keeps_all_coordinates_under_18_configurations():
    loader = ExplorerLoader()
    articles = loader.load_clustered_corpus()
    points = loader.load_projection()
    assert len(points) == 5000 and points[ID].is_unique and points[ID].notna().all()
    corpus = align_projection(articles, points.iloc[::-1])

    for configuration in CLUSTER_CONFIGURATIONS:
        result = slice_projection(corpus, configuration)
        assert result.article_count == 5000
        assert result.visible[LABEL].tolist() == articles[configuration].tolist()
        pd.testing.assert_frame_equal(result.visible[[ID, "x", "y"]], points)


def test_alignment_rejects_a_coordinate_with_a_foreign_id(example):
    points = example[[ID, "x", "y"]].copy()
    points.loc[0, ID] = "W5"
    with pytest.raises(ArtifactIntegrityError, match="openalex_id divergente"):
        align_projection(example.drop(columns=["x", "y"]), points)


def test_filters_intersect_inclusive_year_area_and_labels_above_7(example):
    result = slice_projection(
        example, LEAF, filters=CorpusFilters((2020, 2021), ["Medicina"]), labels=[17],
    )
    assert observed_labels(example, LEAF) == (-1, 0, 17)
    assert result.visible[ID].tolist() == ["W3"]
    assert result.sampling_count == 2
    assert result.coverage == 1


def test_noise_hiding_keeps_denominator_of_the_filtered_slice(example):
    filters = CorpusFilters((2020, 2021), ["Medicina"])
    visible = slice_projection(example, LEAF, filters=filters)
    hidden = slice_projection(example, LEAF, filters=filters, hide_noise=True)
    assert visible.visible[ID].tolist() == ["W1", "W3"]
    assert hidden.visible[ID].tolist() == ["W3"]
    assert hidden.articles[ID].tolist() == ["W1", "W3"]
    assert visible.article_count == hidden.article_count == 2
    assert visible.noise_count == hidden.noise_count == 1
    assert visible.grouped_count == hidden.grouped_count == 1
    assert visible.coverage == hidden.coverage == 0.5


def test_valid_empty_recorte_and_nonempty_recorte_without_matching_labels(example):
    empty = slice_projection(example, LEAF, filters=CorpusFilters(sampling_areas=[]))
    no_labels = slice_projection(example, LEAF, labels=[])
    assert empty.sampling_count == 0
    assert no_labels.sampling_count == 4
    for result in empty, no_labels:
        assert result.visible.empty
        assert result.article_count == result.noise_count == 0
        assert result.coverage is None


@pytest.mark.parametrize("configuration", ["kmeans_k5", "title"])
def test_missing_or_unlisted_partitions_are_unavailable(example, configuration):
    with pytest.raises(ConfigurationUnavailableError):
        slice_projection(example, configuration)


@pytest.mark.parametrize("label", [8, -1, 7.0, True])
def test_rejects_unobserved_or_ill_typed_labels(example, label):
    with pytest.raises(ValueError, match="Rótulo fora"):
        slice_projection(example, REFERENCE, labels=[label])


def test_average_dominance_uses_published_threshold_and_full_partition():
    configuration = "agglomerative_average_k8"
    exactly_at_threshold = pd.DataFrame({configuration: [0, 0, 0, 0, 1]})
    above = pd.DataFrame({configuration: [0, 0, 0, 0, 0, 1]})
    assert dominant_cluster(exactly_at_threshold, configuration) is None
    assert dominant_cluster(above, configuration) == (0, 5, 6)
    assert dominant_cluster(above, REFERENCE) is None
