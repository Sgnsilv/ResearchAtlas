"""Testes da geração reproduzível das figuras do relatório."""

import json

import numpy as np
import pandas as pd
import pytest

from research_atlas.evaluation.pipeline import sha256_file
from research_atlas.reporting import figures

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("figures")
    manifest = figures.generate_all(output_dir)
    return output_dir, manifest


def test_generates_all_figures_as_valid_png(generated):
    output_dir, manifest = generated

    assert len(manifest["figures"]) == len(figures.FIGURES) == 8

    for entry in manifest["figures"]:
        path = output_dir / entry["file"]
        assert path.is_file()
        assert path.read_bytes()[:8] == PNG_SIGNATURE
        assert path.stat().st_size > 10_000


def test_manifest_hashes_match_input_files(generated):
    output_dir, manifest = generated
    saved = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))

    assert saved == manifest
    assert len(manifest["inputs"]) == len(figures.INPUTS)

    for relative, digest in manifest["inputs"].items():
        assert sha256_file(figures.PROJECT_ROOT / relative) == digest


def test_every_figure_source_is_a_recorded_input(generated):
    _, manifest = generated

    for entry in manifest["figures"]:
        assert entry["sources"]
        assert set(entry["sources"]) <= set(manifest["inputs"])


def test_dataset_balance_matches_dataset_size():
    table = figures.area_year_counts()

    assert list(table.index) == figures.AREA_ORDER
    assert int(table.to_numpy().sum()) == 5000
    assert int(table.to_numpy().min()) >= 166
    assert int(table.to_numpy().max()) <= 167


def test_cluster_area_counts_agree_with_composition_artifact():
    counts = figures.cluster_area_counts()
    composition = pd.read_csv(figures.COMPOSITION)
    by_area = composition[composition["dimension"] == "area"].set_index("cluster")

    assert int(counts.to_numpy().sum()) == 5000
    assert counts.index.tolist() == by_area.index.tolist()
    assert counts.sum(axis=1).tolist() == by_area["size"].tolist()
    assert counts.max(axis=1).tolist() == by_area["dominant_count"].tolist()


def test_umap_labels_are_aligned_one_to_one():
    merged = figures.umap_with_labels()

    assert len(merged) == 5000
    assert merged["openalex_id"].is_unique
    assert merged[figures.PRIMARY_PARTITION].nunique() == 8
    assert not merged[["x", "y"]].isna().any().any()


def test_ari_matrix_is_symmetric_with_unit_diagonal():
    matrix = pd.read_csv(figures.ARI_MATRIX).set_index("config_id")

    assert matrix.index.tolist() == matrix.columns.tolist()
    assert np.allclose(np.diag(matrix.to_numpy()), 1.0)
    assert np.allclose(matrix.to_numpy(), matrix.to_numpy().T, atol=1e-9)
    assert figures.DEGENERATE_CONFIG in matrix.index
