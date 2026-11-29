"""Navegação e interação do Cluster Explorer com artefatos públicos isolados."""

import base64
import json
import os
import shutil

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from research_atlas.dashboard.explorer_loaders import (
    BGE_METADATA,
    PROJECTION,
    PROJECTION_MANIFEST,
    ExplorerLoader,
)
from research_atlas.dashboard.loaders import (
    ASSIGNMENTS,
    BRIDGE_SUMMARY,
    CLUSTER_MANIFEST,
    DATASET,
    DATASET_MANIFEST,
    EVALUATION_MANIFEST,
    EVALUATION_METRICS,
    INTERPRETATION_MANIFEST,
    ID,
    PROJECT_ROOT,
)

HOME = PROJECT_ROOT / "app" / "Home.py"
ARTIFACTS = (
    DATASET, DATASET_MANIFEST, ASSIGNMENTS, CLUSTER_MANIFEST, BGE_METADATA,
    PROJECTION, PROJECTION_MANIFEST, EVALUATION_METRICS, EVALUATION_MANIFEST,
    BRIDGE_SUMMARY, INTERPRETATION_MANIFEST,
)


@pytest.fixture
def isolated_artifacts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    from app import components, explorer_components

    processed = tmp_path / "data" / "processed"
    source = PROJECT_ROOT / "data" / "processed"
    for artifact in ARTIFACTS:
        path = processed / artifact
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / artifact, path)
    monkeypatch.setattr(components, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(explorer_components, "PROJECT_ROOT", tmp_path)
    return processed


def _open_home():
    return AppTest.from_file(HOME, default_timeout=10).run()


def _open_explorer():
    return _open_home().switch_page("Cluster_Explorer.py").run()


def _figure(app):
    assert not app.exception
    charts = app.get("plotly_chart")
    assert len(charts) == 1
    return json.loads(charts[0].proto.spec)


def _array(value):
    if isinstance(value, dict):
        return np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])
    return value


def _points(figure):
    rows = [
        (details[0], (x, y))
        for trace in figure["data"]
        for details, x, y in zip(trace["customdata"], _array(trace["x"]), _array(trace["y"]), strict=True)
    ]
    result = dict(rows)
    assert len(result) == len(rows)
    return result


def _captions(app):
    return "\n".join(element.value for element in app.caption)


def _label_widget(app):
    configuration = app.sidebar.selectbox(key="explorer_configuration").value
    return app.sidebar.multiselect(key=f"explorer_labels_{configuration}")


def test_navigation_and_coordinates_are_stable_across_all_algorithm_families(isolated_artifacts):
    app = _open_explorer()
    assert app.title[0].value == "Cluster Explorer"
    assert app.sidebar.selectbox(key="explorer_configuration").value == "kmeans_k8"
    assert "IA em saúde, ética e educação" in _label_widget(app).options[7]
    baseline = _figure(app)
    points = _points(baseline)
    assert len(points) == 5000
    assert all(identifier.startswith("https://openalex.org/W") for identifier in points)
    assert "projeção visual em 2D dos embeddings BGE" in _captions(app)

    for family, configurations in (("kmeans", 4), ("agglomerative", 3), ("eom", 9), ("leaf", 2)):
        app.sidebar.selectbox(key="explorer_algorithm").set_value(family).run()
        chart = _figure(app)
        assert len(app.sidebar.selectbox(key="explorer_configuration").options) == configurations
        assert _points(chart) == points
        assert chart["layout"]["xaxis"]["range"] == baseline["layout"]["xaxis"]["range"]
        assert chart["layout"]["yaxis"]["range"] == baseline["layout"]["yaxis"]["range"]
        if family != "kmeans":
            label_options = _label_widget(app).options
            assert not any("IA em saúde" in label for label in label_options)

    home = _open_home()
    assert home.title[0].value == "ResearchAtlas"
    assert len(home.get("plotly_chart")) == 4
    assert not home.exception


def test_switching_configurations_keeps_year_area_and_resets_labels(isolated_artifacts):
    app = _open_explorer()
    app.sidebar.select_slider(key="explorer_years").set_range(2020, 2020)
    app.sidebar.multiselect(key="explorer_areas").set_value(["Medicina"])
    _label_widget(app).set_value([7]).run()
    assert len(_points(_figure(app))) == 38

    app.sidebar.selectbox(key="explorer_algorithm").set_value("agglomerative").run()
    assert app.sidebar.select_slider(key="explorer_years").value == (2020, 2020)
    assert app.sidebar.multiselect(key="explorer_areas").value == ["Medicina"]
    assert _label_widget(app).value == list(range(8))
    assert len(_points(_figure(app))) == 167

    app.sidebar.selectbox(key="explorer_configuration").set_value("agglomerative_ward_k8").run()
    assert "Partição `agglomerative_ward_k8`" in _captions(app)
    assert _label_widget(app).value == list(range(8))
    app.sidebar.button[0].click().run()
    assert app.sidebar.select_slider(key="explorer_years").value == (2020, 2025)
    assert len(app.sidebar.multiselect(key="explorer_areas").value) == 5
    assert app.sidebar.selectbox(key="explorer_configuration").value == "agglomerative_ward_k8"
    assert len(_points(_figure(app))) == 5000


def test_hdbscan_noise_is_distinct_and_coverage_is_stable_after_hiding(isolated_artifacts):
    app = _open_explorer()
    app.sidebar.selectbox(key="explorer_algorithm").set_value("leaf").run()
    assert 17 in _label_widget(app).value
    app.sidebar.radio(key="explorer_color").set_value("sampling_area").run()
    chart = _figure(app)
    assert chart["layout"]["clickmode"] == "event+select"
    assert chart["layout"]["yaxis"]["scaleanchor"] == "x"
    noise = next(trace for trace in chart["data"] if trace["name"] == "Ruído (−1)")
    assert noise["marker"]["symbol"] == "x"
    assert len(noise["customdata"]) == 4160
    assert {trace["name"] for trace in chart["data"]} >= {"Ruído (−1)", "Medicina"}
    coverage = next(line for line in app.caption if "Cobertura HDBSCAN" in line.value).value
    assert "16,80%" in coverage and "840 de 5.000" in coverage and "4.160 de 5.000" in coverage

    app.sidebar.toggle(key="explorer_hide_noise").set_value(True).run()
    chart = _figure(app)
    assert len(_points(chart)) == 840
    assert all(trace["name"] != "Ruído (−1)" for trace in chart["data"])
    assert coverage in _captions(app)

    _label_widget(app).set_value([-1]).run()
    assert "0 de 4.160 artigos atribuídos" in _captions(app)
    assert "apenas ruído oculto" in app.info[0].value
    assert not app.get("plotly_chart")


def _article_title(app):
    return next(
        (heading.value for heading in app.subheader if heading.value not in {"Configuração do mapa", "Filtros"}),
        None,
    )


def _send_map_click(app, article_id):
    # AppTest não tem adaptador Plotly. Envia o mesmo estado de widget recebido do navegador.
    chart = app.get("plotly_chart")[0].proto
    states = app._tree.get_widget_states()
    states.widgets.add(id=chart.id).string_value = json.dumps({
        "selection": {
            "points": [{"point_index": 99999, "customdata": [article_id]}],
            "point_indices": [99999], "box": [], "lasso": [],
        },
    })
    return app._run(widget_state=states)


def test_plotly_click_uses_id_after_filtering_and_details_follow_partition(isolated_artifacts):
    articles = ExplorerLoader(isolated_artifacts.parents[1]).load_dataset().set_index(ID)
    app = _open_explorer()
    app.sidebar.multiselect(key="explorer_areas").set_value(["Medicina"]).run()
    article_id = next(iter(_points(_figure(app))))
    app = _send_map_click(app, article_id)
    assert not app.exception
    assert _article_title(app) == articles.at[article_id, "title"]
    assert app.selectbox(key="explorer_article_search").value == article_id
    assert any("Tema provisório" in element.value for element in app.markdown)

    app.sidebar.selectbox(key="explorer_algorithm").set_value("agglomerative").run()
    assert _article_title(app) == articles.at[article_id, "title"]
    assert app.selectbox(key="explorer_article_search").value == article_id
    details = "\n".join(element.value for element in app.markdown)
    assert "`agglomerative_average_k8`" in details
    assert "**Tema provisório**" not in details
    assert any("4.983 de 5.000 artigos (99,66%)" in element.value for element in app.info)

    app.sidebar.multiselect(key="explorer_areas").set_value(["Astronomia"]).run()
    assert _article_title(app) is None
    assert app.selectbox(key="explorer_article_search").value is None


def test_textual_selection_and_clear_handle_missing_doi_and_abstract(isolated_artifacts, monkeypatch):
    from app import explorer_components

    original = explorer_components.load_map_corpus
    loaded, _ = original()
    selected = loaded.loc[loaded["doi"].isna()].iloc[0]
    article_id = selected[ID]
    modified = loaded.copy()
    modified.loc[modified[ID].eq(article_id), "abstract"] = " "
    monkeypatch.setattr(explorer_components, "load_map_corpus", lambda: (modified, None))

    app = _open_explorer()
    app.selectbox(key="explorer_article_search").set_value(article_id).run()
    assert _article_title(app) == selected["title"]
    details = "\n".join(element.value for element in app.markdown)
    assert "Tópico primário OpenAlex (classificação automática)" in details
    assert f"[OpenAlex](<{article_id}>)" in details
    assert "[DOI " not in details
    assert "Resumo indisponível no corpus." in _captions(app)

    next(button for button in app.button if button.label == "Limpar seleção").click().run()
    assert _article_title(app) is None
    assert app.selectbox(key="explorer_article_search").value is None


def test_hidden_noise_article_remains_available_in_textual_recorte(isolated_artifacts):
    app = _open_explorer()
    app.sidebar.selectbox(key="explorer_algorithm").set_value("leaf").run()
    chart = _figure(app)
    assert len(chart["data"]) == 19 and chart["layout"]["legend"]["entrywidth"] == 92
    noise = next(trace for trace in chart["data"] if trace["name"] == "Ruído (−1)")
    article_id = noise["customdata"][0][0]
    app = _send_map_click(app, article_id)
    app.sidebar.toggle(key="explorer_hide_noise").set_value(True).run()
    assert article_id not in _points(_figure(app))
    assert app.selectbox(key="explorer_article_search").value == article_id
    assert "oculto no mapa" in _captions(app)
    assert any("**Rótulo** Ruído (−1)" in element.value for element in app.markdown)


def test_empty_filters_distinguish_empty_corpus_slice_from_no_matching_labels(isolated_artifacts):
    app = _open_explorer()
    _label_widget(app).set_value([]).run()
    assert "Nenhum rótulo" in app.info[0].value
    assert not app.get("plotly_chart")
    app.sidebar.multiselect(key="explorer_areas").set_value([]).run()
    assert "Nenhum artigo no recorte" in app.info[0].value
    assert not app.get("plotly_chart") and not app.exception


@pytest.mark.parametrize("artifact, missing, warning", [
    (DATASET, True, "Corpus indisponível"),
    (DATASET, False, "Corpus indisponível"),
    (PROJECTION, True, "Projeção UMAP indisponível"),
    (PROJECTION, False, "Projeção UMAP indisponível"),
    (ASSIGNMENTS, True, "Configurações de cluster indisponíveis"),
])
def test_degraded_states_leave_home_reachable(isolated_artifacts, artifact, missing, warning):
    path = isolated_artifacts / artifact
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"corrupted")
    app = _open_explorer()
    assert not app.exception and not app.get("plotly_chart")
    assert warning in app.warning[0].value
    assert artifact in app.warning[0].value
    home = _open_home()
    assert home.title[0].value == "ResearchAtlas" and not home.exception
    if artifact == PROJECTION:
        assert len(home.get("plotly_chart")) == 4


def test_interactions_reuse_cache_until_a_projection_file_changes(isolated_artifacts, monkeypatch):
    checked = []
    original_load = ExplorerLoader.load_projection

    def observe_load(loader):
        checked.append(True)
        return original_load(loader)

    monkeypatch.setattr(ExplorerLoader, "load_projection", observe_load)
    app = _open_explorer()
    app.sidebar.multiselect(key="explorer_areas").set_value(["Medicina"]).run()
    assert len(_points(_figure(app))) == 1000
    assert len(checked) == 1

    path = isolated_artifacts / PROJECTION_MANIFEST
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    app.run()
    assert len(checked) == 2
    assert len(_points(_figure(app))) == 1000
