"""Interações da Home e recuperação a partir dos artefatos públicos."""

import json
import os
import shutil

import pytest
from streamlit.testing.v1 import AppTest

from research_atlas.dashboard.loaders import (
    ASSIGNMENTS,
    CLUSTER_MANIFEST,
    DATASET,
    DATASET_MANIFEST,
    PROJECT_ROOT,
    DashboardLoader,
)

HOME = PROJECT_ROOT / "app" / "Home.py"


@pytest.fixture
def isolated_artifacts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    from app import components

    processed = tmp_path / "data" / "processed"
    source = PROJECT_ROOT / "data" / "processed"
    for artifact in (DATASET, DATASET_MANIFEST, ASSIGNMENTS, CLUSTER_MANIFEST):
        target = processed / artifact
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / artifact, target)
    monkeypatch.setattr(components, "PROJECT_ROOT", tmp_path)
    return processed


def _metrics(app):
    assert not app.exception
    return {metric.label: metric.value for metric in app.metric}


def test_overview_filters_and_reset(isolated_artifacts):
    # O ambiente contém apenas os arquivos do corpus e da partição.
    app = AppTest.from_file(HOME).run()
    assert app.title[0].value == "ResearchAtlas"
    assert not app.warning
    initial = {
        "Artigos": "5.000", "Áreas de amostragem": "5", "Anos": "6", "Clusters": "8",
    }
    assert _metrics(app) == initial
    charts = app.get("plotly_chart")
    assert len(charts) == 4
    cluster_filter = app.sidebar.multiselect(key="overview_clusters")
    assert cluster_filter.options[7] == "7 · IA em saúde, ética e educação"
    cluster_chart = json.loads(charts[2].proto.spec)
    assert cluster_chart["layout"]["yaxis"]["tickvals"] == list(range(8))
    assert cluster_chart["layout"]["yaxis"]["ticktext"] == cluster_filter.options

    composition = json.loads(charts[-1].proto.spec)
    assert composition["layout"]["legend"]["title"]["text"] == "Estrato de amostragem"
    assert {series["marker"]["pattern"]["shape"] for series in composition["data"]} == {
        "", "/", ".", "x", "-",
    }
    assert all("do cluster no recorte" in series["hovertemplate"] for series in composition["data"])

    app.sidebar.select_slider(key="overview_years").set_range(2020, 2020)
    app.sidebar.multiselect(key="overview_areas").set_value(["Medicina"])
    app.sidebar.multiselect(key="overview_clusters").set_value([7])
    app.run()
    assert _metrics(app) == {
        "Artigos": "38", "Áreas de amostragem": "1", "Anos": "1", "Clusters": "1",
    }
    assert len(app.get("plotly_chart")) == 4

    app.sidebar.button[0].click().run()
    assert _metrics(app) == initial
    assert app.sidebar.select_slider(key="overview_years").value == (2020, 2025)
    assert len(app.sidebar.multiselect(key="overview_areas").value) == 5
    assert app.sidebar.multiselect(key="overview_clusters").value == list(range(8))


@pytest.mark.parametrize("filter_key", ["overview_areas", "overview_clusters"])
def test_empty_recorte_uses_zero_only_for_available_data(filter_key):
    app = AppTest.from_file(HOME).run()
    app.sidebar.multiselect(key=filter_key).set_value([]).run()
    assert set(_metrics(app).values()) == {"0"}
    assert [message.value for message in app.info] == ["Nenhum artigo no recorte"]
    assert not app.get("plotly_chart")


@pytest.mark.parametrize("failure", ["missing", "invalid"])
def test_unavailable_corpus_suspends_metrics(isolated_artifacts, failure):
    dataset = isolated_artifacts / DATASET
    if failure == "missing":
        dataset.unlink()
    else:
        dataset.write_bytes(b"invalid parquet")

    app = AppTest.from_file(HOME).run()
    assert _metrics(app) == {}
    assert "Corpus indisponível" in app.warning[0].value
    assert DATASET in app.warning[0].value
    assert not app.sidebar.multiselect
    assert not app.get("plotly_chart")
    assert not app.info


def test_missing_assignments_preserves_sampling_filter_and_recovers(isolated_artifacts):
    app = AppTest.from_file(HOME).run()
    app.sidebar.multiselect(key="overview_areas").set_value(["Medicina"])
    app.sidebar.multiselect(key="overview_clusters").set_value([7]).run()
    assert _metrics(app)["Artigos"] == "255"

    assignments = isolated_artifacts / ASSIGNMENTS
    original = assignments.read_bytes()
    assignments.unlink()
    app.run()
    assert _metrics(app) == {
        "Artigos": "1.000", "Áreas de amostragem": "1", "Anos": "6", "Clusters": "Indisponível",
    }
    assert app.sidebar.multiselect(key="overview_clusters").proto.disabled
    assert len(app.get("plotly_chart")) == 2
    assert "Atribuições de cluster indisponíveis" in app.warning[0].value

    assignments.write_bytes(original)
    app.run()
    assert _metrics(app)["Artigos"] == "1.000"
    assert not app.sidebar.multiselect(key="overview_clusters").proto.disabled
    assert len(app.get("plotly_chart")) == 4
    assert not app.warning


def test_cache_invalidates_on_manifest_mtime_and_parquet_size(isolated_artifacts, monkeypatch):
    calls = []
    original_load = DashboardLoader.load_clustered_corpus

    def observe_load(loader):
        calls.append(True)
        return original_load(loader)

    monkeypatch.setattr(DashboardLoader, "load_clustered_corpus", observe_load)
    app = AppTest.from_file(HOME).run()
    app.sidebar.multiselect(key="overview_areas").set_value(["Clima"]).run()
    assert len(calls) == 1

    manifest = isolated_artifacts / CLUSTER_MANIFEST
    stat = manifest.stat()
    os.utime(manifest, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    app.run()
    assert len(calls) == 2
    assert _metrics(app)["Artigos"] == "1.000"

    assignments = isolated_artifacts / ASSIGNMENTS
    stat = assignments.stat()
    with assignments.open("ab") as file:
        file.write(b"invalid")
    os.utime(assignments, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    app.run()
    assert len(calls) == 3
    assert _metrics(app)["Clusters"] == "Indisponível"
    assert "Checksum SHA-256 divergente" in app.warning[0].value
    app.run()
    assert len(calls) == 3
