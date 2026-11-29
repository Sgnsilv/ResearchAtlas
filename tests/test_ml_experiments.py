"""Validação integrada da página ML Experiments, gráficos Plotly e contratos de cache."""

import base64
import json
import os
import pickle
import shutil
import sys
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from research_atlas.dashboard.loaders import (
    ASSIGNMENTS,
    BRIDGE_SUMMARY,
    CLUSTER_MANIFEST,
    DATASET,
    DATASET_MANIFEST,
    EVALUATION_MANIFEST,
    EVALUATION_METRICS,
    INTERPRETATION_MANIFEST,
    PROJECT_ROOT,
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.experiments_components import (
    _format_ari_cell,
    build_bge_full_metrics_chart,
    build_focus_concordance_chart,
    build_full_ari_heatmap,
    build_hdbscan_tradeoff_chart,
    build_kmeans_sweep_chart,
    build_seed_stability_chart,
    build_tfidf_metrics_chart,
    build_tfidf_parameter_sensitivity_chart,
    load_experiments,
)
from research_atlas.dashboard.experiments_loaders import (
    ALLOWED_EXPERIMENTS_ARTIFACTS,
    BGE_HDBSCAN_EOM_METRICS,
    BGE_KMEANS_METRICS,
    EXPECTED_FULL_CONFIGURATIONS,
    FULL_ARI_MATRIX,
    IDENTICAL_PARTITIONS,
    PARTITION_CONCORDANCE,
    SEED_STABILITY,
    TFIDF_K_SENSITIVITY,
    TFIDF_PARAMETER_SENSITIVITY,
    ExperimentsLoader,
)
from research_atlas.dashboard.experiments_transforms import (
    slice_concordance_for_config,
    slice_internal_metrics,
    slice_kmeans_sensitivity,
    slice_seed_stability,
)
from research_atlas.dashboard.explorer_loaders import (
    BGE_METADATA,
    PROJECTION,
    PROJECTION_MANIFEST,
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
    PROJECT_ROOT,
)

HOME = PROJECT_ROOT / "app" / "Home.py"
ALL_PUBLIC_ARTIFACTS = frozenset({
    DATASET,
    DATASET_MANIFEST,
    ASSIGNMENTS,
    CLUSTER_MANIFEST,
    BGE_METADATA,
    PROJECTION,
    PROJECTION_MANIFEST,
    EVALUATION_METRICS,
    EVALUATION_MANIFEST,
    BRIDGE_SUMMARY,
    INTERPRETATION_MANIFEST,
    *ALLOWED_EXPERIMENTS_ARTIFACTS,
})


@pytest.fixture
def isolated_artifacts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    from app import components, experiments_components, explorer_components

    processed = tmp_path / "data" / "processed"
    source = PROJECT_ROOT / "data" / "processed"
    for artifact in ALL_PUBLIC_ARTIFACTS:
        path = processed / artifact
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / artifact, path)
    monkeypatch.setattr(components, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(explorer_components, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(experiments_components, "PROJECT_ROOT", tmp_path)
    return processed


def _open_home():
    return AppTest.from_file(HOME, default_timeout=15).run()


def _open_experiments():
    return _open_home().switch_page("ML_Experiments.py").run()


def _metrics(app):
    assert not app.exception
    return {metric.label: metric.value for metric in app.metric}


def _captions(app):
    return "\n".join(element.value for element in app.caption)


def _infos(app):
    return "\n".join(element.value for element in app.info)


def _warnings(app):
    return "\n".join(element.value for element in app.warning)


def _charts(app):
    assert not app.exception
    return [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]


def _array(value):
    if isinstance(value, dict) and "bdata" in value:
        return np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"]).tolist()
    return list(value)


def test_navigation_across_all_three_pages_and_initial_state(isolated_artifacts):
    home = _open_home()
    assert home.title[0].value == "ResearchAtlas"
    assert not home.exception

    explorer = home.switch_page("Cluster_Explorer.py").run()
    assert explorer.title[0].value == "Cluster Explorer"
    assert not explorer.exception

    experiments = explorer.switch_page("ML_Experiments.py").run()
    assert experiments.title[0].value == "ML Experiments"
    assert not experiments.exception
    assert not experiments.warning

    assert experiments.sidebar.selectbox(key="experiments_representation").value == "bge-small-en-v1.5"
    assert experiments.sidebar.selectbox(key="experiments_family").value is None
    assert experiments.sidebar.selectbox(key="experiments_focus_config").value == "kmeans_k8"

    assert _metrics(experiments) == {
        "Artigos avaliados": "5.000",
        "Configurações": "24",
        "Escopos (full / grouped)": "13 / 11",
        "Pares ARI (válidos / inv.)": "249 / 27",
    }
    captions = _captions(experiments)
    assert "18 BGE · 6 TF-IDF" in captions
    assert "13 full · 11 grouped_only · 2 pares HDBSCAN idênticos" in captions
    assert "249 válidos e 27 inválidos (276 pares totais)" in captions

    charts = _charts(experiments)
    # BGE initial view renders:
    # 0: BGE full metrics, 1: HDBSCAN tradeoff, 2: BGE k=2..15 sweep,
    # 3: seed stability, 4: 13x13 full ARI heatmap, 5: focus concordance
    assert len(charts) == 6
    assert len(experiments.dataframe) == 4

    back_home = experiments.switch_page(home._tree[0]._page).run() if hasattr(home, "_page") else _open_home()
    assert back_home.title[0].value == "ResearchAtlas"


def test_representation_and_family_switching_and_restore_button(isolated_artifacts):
    app = _open_experiments()

    # Filter BGE by HDBSCAN Leaf family
    app.sidebar.selectbox(key="experiments_family").set_value("leaf").run()
    assert not app.exception
    focus_box = app.sidebar.selectbox(key="experiments_focus_config")
    assert focus_box.options == ["hdbscan_leaf_mcs20_ms5", "hdbscan_leaf_mcs50_ms5"]
    assert focus_box.value == "hdbscan_leaf_mcs20_ms5"
    # When family == "leaf", full_partitions is empty so only grouped_only internal chart is rendered
    assert len(_charts(app)) == 5

    # Switch representation to TF-IDF
    app.sidebar.selectbox(key="experiments_representation").set_value("tfidf").run()
    assert not app.exception
    family_box = app.sidebar.selectbox(key="experiments_family")
    assert family_box.options == [
        "Todas as famílias da representação",
        "K-Means",
        "K-Means · Vocabulário 10k",
        "K-Means · Vocabulário 20k",
    ]
    assert family_box.value is None
    focus_box = app.sidebar.selectbox(key="experiments_focus_config")
    assert focus_box.value == "tfidf_10k_k8"
    assert len(focus_box.options) == 6

    infos = _infos(app)
    assert "matriz_esparsa_nao_densificada" in infos
    assert "Davies–Bouldin e Calinski–Harabasz" in infos

    # TF-IDF view renders:
    # 0: TF-IDF metrics, 1: TF-IDF k=2..15 sweep, 2: TF-IDF parameter sensitivity,
    # 3: seed stability, 4: 13x13 full ARI heatmap, 5: focus concordance
    assert len(_charts(app)) == 6
    hyper_df = app.dataframe[-1].value
    assert len(hyper_df) == 6
    assert set(hyper_df["Davies–Bouldin"]) == {"Indisponível (matriz esparsa não densificada)"}
    assert set(hyper_df["Calinski–Harabasz"]) == {"Indisponível (matriz esparsa não densificada)"}

    # Toggle show_all on hyperparameter table
    app.toggle(key="experiments_show_all_hyperparameters").set_value(True).run()
    assert len(app.dataframe[-1].value) == 24

    # Filter TF-IDF by tfidf_20k family
    app.sidebar.selectbox(key="experiments_family").set_value("tfidf_20k").run()
    assert app.sidebar.selectbox(key="experiments_focus_config").options == [
        "tfidf_20k_k5",
        "tfidf_20k_k8",
        "tfidf_20k_k13",
    ]
    assert app.sidebar.selectbox(key="experiments_focus_config").value == "tfidf_20k_k5"

    # Click "Restaurar seleção"
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert app.sidebar.selectbox(key="experiments_representation").value == "bge-small-en-v1.5"
    assert app.sidebar.selectbox(key="experiments_family").value is None
    assert app.sidebar.selectbox(key="experiments_focus_config").value == "kmeans_k8"


def test_invalid_ari_pairs_degeneracy_and_identical_partitions_in_ui(isolated_artifacts):
    app = _open_experiments()

    # Check degeneracy & identical partition notices in BGE view
    infos = _infos(app)
    assert "agglomerative_average_k8" in infos
    assert "4.983 de 5.000 artigos (99,66%)" in infos
    assert "hdbscan_eom_mcs20_ms5" in infos
    assert "hdbscan_eom_mcs30_ms5" in infos
    assert "hdbscan_eom_mcs50_ms10" in infos
    assert "hdbscan_eom_mcs100_ms10" in infos
    assert "resampling_stability_executed = false" in infos

    # Select hdbscan_eom_mcs20_ms5 as focus config -> has invalid ARI comparisons (<2 clusters in intersection)
    app.sidebar.selectbox(key="experiments_focus_config").set_value("hdbscan_eom_mcs20_ms5").run()
    assert not app.exception
    warnings = _warnings(app)
    assert "menos_de_2_clusters_na_intersecao" in warnings
    assert "nunca substituído por `0,0`" in warnings

    concordance_df = app.dataframe[1].value
    assert len(concordance_df) == 23
    invalid_rows = concordance_df.loc[
        concordance_df["ARI / Status"].str.contains(
            "Inválido (menos de 2 clusters na interseção)", regex=False, na=False
        )
    ]
    assert len(invalid_rows) > 0
    assert not invalid_rows["ARI / Status"].str.contains("0.0000").any()
    identical_rows = concordance_df.loc[concordance_df["Partição comparada"].eq("hdbscan_eom_mcs30_ms5")]
    assert list(identical_rows["Idêntica global?"]) == ["Sim"]

    # Filter concordance by comparison_type
    app.selectbox(key="experiments_concordance_type").set_value("cross_representation").run()
    assert not app.exception
    filtered_df = app.dataframe[1].value
    assert len(filtered_df) == 6
    assert set(filtered_df["Tipo"]) == {"cross_representation"}

    # Identical partitions dedicated table has 2 pairs
    ident_df = app.dataframe[2].value
    assert len(ident_df) == 2
    assert list(ident_df["Configuração A"]) == ["hdbscan_eom_mcs20_ms5", "hdbscan_eom_mcs50_ms10"]
    assert list(ident_df["Configuração B"]) == ["hdbscan_eom_mcs30_ms5", "hdbscan_eom_mcs100_ms10"]


@pytest.mark.parametrize(
    "essential",
    [
        EVALUATION_MANIFEST,
        EVALUATION_METRICS,
        SEED_STABILITY,
        PARTITION_CONCORDANCE,
        FULL_ARI_MATRIX,
        IDENTICAL_PARTITIONS,
    ],
)
def test_missing_or_corrupted_essential_artifact_suspends_page_gracefully(isolated_artifacts, essential):
    target = isolated_artifacts / essential
    original = target.read_bytes()

    target.unlink()
    app = _open_experiments()
    assert not app.exception
    assert _metrics(app) == {}
    assert not app.get("plotly_chart")
    assert "Artefatos de experimentos indisponíveis" in _warnings(app)
    assert essential in _warnings(app)

    target.write_bytes(b"corrupted-payload")
    app = _open_experiments()
    assert not app.exception
    assert _metrics(app) == {}
    assert not app.get("plotly_chart")
    assert "Artefatos de experimentos indisponíveis" in _warnings(app)

    target.write_bytes(original)
    app = _open_experiments()
    assert not app.exception
    assert not app.warning
    assert _metrics(app)["Configurações"] == "24"


def test_missing_supplementary_artifacts_degrade_only_affected_sections(isolated_artifacts):
    (isolated_artifacts / BGE_KMEANS_METRICS).unlink()
    (isolated_artifacts / BGE_HDBSCAN_EOM_METRICS).unlink()
    (isolated_artifacts / TFIDF_K_SENSITIVITY).unlink()
    (isolated_artifacts / TFIDF_PARAMETER_SENSITIVITY).unlink()

    app = _open_experiments()
    assert not app.exception
    assert _metrics(app)["Configurações"] == "24"
    warnings_bge = _warnings(app)
    assert BGE_KMEANS_METRICS in warnings_bge
    assert BGE_HDBSCAN_EOM_METRICS in warnings_bge
    # Main BGE charts (full metrics, HDBSCAN tradeoff, seed stability, heatmap, focus concordance) remain available
    assert len(_charts(app)) == 5

    app.sidebar.selectbox(key="experiments_representation").set_value("tfidf").run()
    assert not app.exception
    warnings_tfidf = _warnings(app)
    assert TFIDF_K_SENSITIVITY in warnings_tfidf
    assert TFIDF_PARAMETER_SENSITIVITY in warnings_tfidf
    # Main TF-IDF charts (TF-IDF metrics, seed stability, heatmap, focus concordance) remain available
    assert len(_charts(app)) == 4


def test_cache_data_serialization_immutability_and_invalidation(isolated_artifacts, monkeypatch):
    bundle, error = load_experiments()
    assert error is None
    assert bundle is not None

    # Verify pickle roundtrip preserves MappingProxyType immutability
    roundtripped = pickle.loads(pickle.dumps(bundle))
    assert isinstance(roundtripped.provenance.parameters, MappingProxyType)
    assert isinstance(roundtripped.provenance.summary, MappingProxyType)
    assert isinstance(roundtripped.provenance.tfidf_primary_configuration, MappingProxyType)
    assert isinstance(roundtripped.supplementary.unavailable, MappingProxyType)
    with pytest.raises(TypeError):
        roundtripped.provenance.parameters["random_seed"] = 999
    with pytest.raises(TypeError):
        roundtripped.supplementary.unavailable["new"] = "error"

    # Verify @st.cache_data returns isolated copies per call so DataFrame mutation does not leak across sessions
    bundle.evaluation_metrics.loc[0, "silhouette"] = -999.0
    fresh_bundle, fresh_error = load_experiments()
    assert fresh_error is None
    assert fresh_bundle.evaluation_metrics.loc[0, "silhouette"] != -999.0

    # Verify cache invalidation on mtime / size changes
    calls = []
    original_load = ExperimentsLoader.load_experiments_bundle

    def observe_load(loader):
        calls.append(True)
        return original_load(loader)

    monkeypatch.setattr(ExperimentsLoader, "load_experiments_bundle", observe_load)
    manifest = isolated_artifacts / EVALUATION_MANIFEST
    stat = manifest.stat()
    os.utime(manifest, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    load_experiments()
    assert len(calls) == 1
    load_experiments()
    assert len(calls) == 1


def test_ml_experiments_reads_only_allowlisted_public_artifacts(isolated_artifacts, monkeypatch):
    paths_read = set()
    original_open = ExperimentsLoader._open

    def observe_open(loader, artifact, checksum=None):
        paths_read.add(artifact)
        assert artifact in ALLOWED_EXPERIMENTS_ARTIFACTS
        return original_open(loader, artifact, checksum)

    monkeypatch.setattr(ExperimentsLoader, "_open", observe_open)
    app = _open_experiments()
    assert not app.exception
    assert paths_read == ALLOWED_EXPERIMENTS_ARTIFACTS


def test_plotly_chart_builders_preserve_scientific_comparability_and_heatmap_sign():
    bundle = ExperimentsLoader().load_experiments_bundle()
    bge_internal = slice_internal_metrics(bundle, representation="bge-small-en-v1.5")
    tfidf_internal = slice_internal_metrics(bundle, representation="tfidf")

    # 1. BGE full vs grouped_only vs TF-IDF cannot be mixed in direct chart builders
    with pytest.raises(ValueError, match="apenas partições BGE"):
        build_bge_full_metrics_chart(tfidf_internal.full_partitions)
    with pytest.raises(ValueError, match="escopo full"):
        build_bge_full_metrics_chart(bge_internal.grouped_only_partitions)
    with pytest.raises(ValueError, match="grouped_only"):
        build_hdbscan_tradeoff_chart(bge_internal.full_partitions)
    with pytest.raises(ValueError, match="apenas partições TF-IDF"):
        build_tfidf_metrics_chart(bge_internal.full_partitions)

    bge_full_fig = build_bge_full_metrics_chart(bge_internal.full_partitions, focus_config="kmeans_k8")
    assert len(bge_full_fig.data) == 3
    assert bge_full_fig.layout.margin.t == 46
    assert list(bge_full_fig.data[0].y) == list(bge_internal.full_partitions["config_id"])

    hdb_fig = build_hdbscan_tradeoff_chart(
        bge_internal.grouped_only_partitions, focus_config="hdbscan_leaf_mcs20_ms5"
    )
    assert len(hdb_fig.data) == 3
    np.testing.assert_allclose(
        np.array(hdb_fig.data[0].x, dtype=float) + np.array(hdb_fig.data[1].x, dtype=float),
        100.0,
    )

    tfidf_fig = build_tfidf_metrics_chart(tfidf_internal.full_partitions, focus_config="tfidf_10k_k8")
    assert len(tfidf_fig.data) == 2

    # 2. K-Means sensitivity sweep charts
    bge_sweep = slice_kmeans_sensitivity(bundle, representation="bge-small-en-v1.5")
    bge_sweep_fig = build_kmeans_sweep_chart(bge_sweep)
    assert len(bge_sweep_fig.data) == 8  # 4 panels * (curve + persisted diamond markers)
    assert list(bge_sweep_fig.data[1].x) == [5, 7, 8, 9]

    tfidf_sweep = slice_kmeans_sensitivity(bundle, representation="tfidf")
    tfidf_sweep_fig = build_kmeans_sweep_chart(tfidf_sweep)
    assert len(tfidf_sweep_fig.data) == 4  # 2 panels * (curve + persisted diamond markers)
    assert list(tfidf_sweep_fig.data[1].x) == [5, 8, 13]

    param_fig = build_tfidf_parameter_sensitivity_chart(tfidf_sweep.parameter_sensitivity)
    assert len(param_fig.data) == 1
    assert len(param_fig.data[0].y) == 4

    # 3. Seed stability chart
    stability = slice_seed_stability(bundle)
    stab_fig = build_seed_stability_chart(stability, focus_config="kmeans_k8")
    assert len(stab_fig.data) == 2
    total_points = sum(len(trace.y) for trace in stab_fig.data)
    assert total_points == 7

    # 4. Full ARI 13x13 heatmap preserves negative sign with 4 decimal places and never displays -0,00
    assert _format_ari_cell(0.0) == "0,00"
    assert _format_ari_cell(-0.0) == "0,00"
    assert _format_ari_cell(-0.000152003518551358) == "-0,0002"
    assert _format_ari_cell(-0.00043179766133027487) == "-0,0004"
    assert _format_ari_cell(0.00014127422918384547) == "0,0001"
    assert _format_ari_cell(0.7139315049882077) == "0,71"

    heatmap_fig = build_full_ari_heatmap(bundle.full_ari_matrix)
    heatmap = heatmap_fig.data[0]
    assert list(heatmap.x) == list(EXPECTED_FULL_CONFIGURATIONS)
    assert list(heatmap.y) == list(EXPECTED_FULL_CONFIGURATIONS)
    flat_texts = [cell for row in heatmap.text for cell in row]
    assert "-0,00" not in flat_texts
    assert "-0,0002" in flat_texts
    assert "-0,0004" in flat_texts

    # 5. Focus concordance chart excludes invalid pairs (no NaN -> 0 conversion)
    concordance = slice_concordance_for_config(
        bundle, "hdbscan_eom_mcs20_ms5", include_invalid=True
    )
    invalid_count = int((~concordance["valid"]).sum())
    assert invalid_count > 0
    focus_fig = build_focus_concordance_chart(concordance)
    plotted_configs = [cfg for trace in focus_fig.data for cfg in trace.y]
    assert len(plotted_configs) == 23 - invalid_count
    invalid_partners = set(concordance.loc[~concordance["valid"], "other_config"])
    assert not (set(plotted_configs) & invalid_partners)
