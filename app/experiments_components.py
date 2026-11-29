"""Cache, controles e gráficos Plotly da página ML Experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from app.components import (
    FileSignature,
    _CHART_BACKGROUND,
    _CHART_GRID,
    _CHART_TEXT,
    _file_signature,
)
from research_atlas.dashboard.experiments_loaders import (
    ALLOWED_EXPERIMENTS_ARTIFACTS,
    ExperimentsBundle,
    ExperimentsLoader,
)
from research_atlas.dashboard.experiments_transforms import (
    BGE_FAMILIES,
    COMPARISON_TYPES,
    InternalMetricsSlice,
    KMeansSensitivitySlice,
    REPRESENTATIONS,
    TFIDF_FAMILIES,
    format_hyperparameter_table,
    slice_concordance_for_config,
    slice_internal_metrics,
    slice_kmeans_sensitivity,
    slice_seed_stability,
    summarize_experiments,
)
from research_atlas.dashboard.loaders import (
    PROJECT_ROOT,
    REFERENCE_PARTITION,
    DashboardDataError,
)
from research_atlas.evaluation.pipeline import (
    BGE_REPRESENTATION,
    TFIDF_REPRESENTATION,
)

_EXPERIMENTS_FILES = tuple(sorted(ALLOWED_EXPERIMENTS_ARTIFACTS))

_REPRESENTATION_LABELS = {
    BGE_REPRESENTATION: "BGE-small-en-v1.5 (384d · L2 denso)",
    TFIDF_REPRESENTATION: "TF-IDF Baseline (10k / 20k · CSR esparso)",
}

_FAMILY_LABELS = {
    None: "Todas as famílias da representação",
    "kmeans": "K-Means",
    "agglomerative": "Agglomerative",
    "eom": "HDBSCAN EOM",
    "leaf": "HDBSCAN Leaf",
    "tfidf_10k": "K-Means · Vocabulário 10k",
    "tfidf_20k": "K-Means · Vocabulário 20k",
}

_COMPARISON_TYPE_LABELS = {
    None: "Todos os tipos de comparação",
    "hyperparameter_sensitivity": "Sensibilidade a hiperparâmetros",
    "cross_algorithm": "Entre algoritmos (mesmo espaço)",
    "cross_representation": "Entre representações (BGE vs TF-IDF)",
}

_REPRESENTATION_KEY = "experiments_representation"
_FAMILY_KEY = "experiments_family"
_FOCUS_CONFIG_KEY = "experiments_focus_config"
_CONCORDANCE_TYPE_KEY = "experiments_concordance_type"

_COLOR_PRIMARY = "#81DDCF"
_COLOR_SECONDARY = "#BEA4F7"
_COLOR_ACCENT = "#F3C36B"
_COLOR_BLUE = "#7DBCF3"
_COLOR_ROSE = "#EE93B0"
_COLOR_ALERT = "#F59889"
_COLOR_MUTED = "#7A93A0"


def _fmt_int(value: int | float) -> str:
    return f"{int(value):,}".replace(",", ".")


def _fmt_dec(value: float, decimals: int = 4) -> str:
    return f"{float(value):.{decimals}f}".replace(".", ",")


def _fmt_pct(value: float, decimals: int = 2) -> str:
    return f"{float(value):.{decimals}f}%".replace(".", ",")


@st.cache_data(max_entries=4, show_spinner=False)
def _read_experiments_bundle(
    project_root: str,
    signatures: tuple[FileSignature, ...],
) -> tuple[ExperimentsBundle | None, str | None]:
    loader = ExperimentsLoader(Path(project_root))
    try:
        return loader.load_experiments_bundle(), None
    except DashboardDataError as error:
        return None, f"Artefatos de experimentos indisponíveis. {error}"


def load_experiments() -> tuple[ExperimentsBundle | None, str | None]:
    """Carrega o pacote de experimentos validado com cache por assinatura de arquivos."""
    root = PROJECT_ROOT.resolve()
    processed = root / "data" / "processed"
    signatures = tuple(_file_signature(processed / name) for name in _EXPERIMENTS_FILES)
    return _read_experiments_bundle(str(root), signatures)


def _family_options(representation: str) -> list[str | None]:
    if representation == BGE_REPRESENTATION:
        return [None, *BGE_FAMILIES]
    return [None, *TFIDF_FAMILIES]


def _default_focus_config(representation: str, options: list[str]) -> str:
    preferred = REFERENCE_PARTITION if representation == BGE_REPRESENTATION else "tfidf_10k_k8"
    return preferred if preferred in options else options[0]


def _restore_experiment_controls() -> None:
    for key in (
        _REPRESENTATION_KEY,
        _FAMILY_KEY,
        _FOCUS_CONFIG_KEY,
        _CONCORDANCE_TYPE_KEY,
    ):
        st.session_state.pop(key, None)


def render_experiment_controls(bundle: ExperimentsBundle) -> tuple[str, str | None, str]:
    """Renderiza os seletores da barra lateral e retorna representação, família e config em foco."""
    with st.sidebar:
        st.subheader("Escopo experimental", anchor=False)
        if st.session_state.get(_REPRESENTATION_KEY) not in REPRESENTATIONS:
            st.session_state.pop(_REPRESENTATION_KEY, None)
        representation = st.selectbox(
            "Representação textual",
            list(REPRESENTATIONS),
            index=0,
            format_func=_REPRESENTATION_LABELS.__getitem__,
            key=_REPRESENTATION_KEY,
            help=(
                "Métricas internas (Silhouette, Davies–Bouldin e Calinski–Harabasz) dependem "
                "da geometria do espaço vetorial e são analisadas separadamente por representação."
            ),
        )

        families = _family_options(representation)
        if st.session_state.get(_FAMILY_KEY) not in families:
            st.session_state.pop(_FAMILY_KEY, None)
        family = st.selectbox(
            "Família de algoritmo",
            families,
            index=0,
            format_func=_FAMILY_LABELS.__getitem__,
            key=_FAMILY_KEY,
        )

        internal_slice = slice_internal_metrics(
            bundle, representation=representation, family=family
        )
        config_options = internal_slice.all_partitions["config_id"].tolist()
        if not config_options:
            config_options = (
                bundle.evaluation_metrics.loc[
                    bundle.evaluation_metrics["representation"].eq(representation),
                    "config_id",
                ].tolist()
            )
        default_cfg = _default_focus_config(representation, config_options)
        if st.session_state.get(_FOCUS_CONFIG_KEY) not in config_options:
            st.session_state.pop(_FOCUS_CONFIG_KEY, None)
        focus_config = st.selectbox(
            "Configuração em foco",
            config_options,
            index=config_options.index(default_cfg),
            key=_FOCUS_CONFIG_KEY,
            help="Define a partição destacada nos gráficos e na análise pareada de concordância (ARI).",
        )
        st.caption(f"Foco ativo: `{focus_config}`")

        st.button(
            "Restaurar seleção",
            on_click=_restore_experiment_controls,
            width="stretch",
        )

    return representation, family, focus_config


def render_experiment_overview_metrics(bundle: ExperimentsBundle) -> None:
    """Exibe os 4 cartões de indicadores gerais calculados a partir do bundle."""
    summary = summarize_experiments(bundle)
    cards = (
        (
            "Artigos avaliados",
            _fmt_int(summary.dataset_articles),
            "Corpus v1 integral alinhado por OpenAlex ID",
        ),
        (
            "Configurações",
            _fmt_int(summary.total_configurations),
            f"{summary.bge_configurations} BGE · {summary.tfidf_configurations} TF-IDF",
        ),
        (
            "Escopos (full / grouped)",
            f"{summary.full_scope_configurations} / {summary.grouped_only_configurations}",
            f"{summary.full_scope_configurations} full · {summary.grouped_only_configurations} grouped_only · {summary.identical_partition_pairs} pares HDBSCAN idênticos",
        ),
        (
            "Pares ARI (válidos / inv.)",
            f"{summary.partition_pairs_valid} / {summary.partition_pairs_invalid}",
            f"{summary.partition_pairs_valid} válidos e {summary.partition_pairs_invalid} inválidos ({summary.partition_pairs_total} pares totais)",
        ),
    )
    with st.container(key="experiments_metrics"):
        for col, (label, value, detail) in zip(st.columns(4), cards, strict=True):
            col.metric(label, value, border=True, help=detail)
            col.caption(detail)


def _apply_dark_figure_style(
    figure: go.Figure,
    *,
    height: int,
    top_margin: int = 38,
    bottom_margin: int = 16,
) -> go.Figure:
    figure.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=8, r=12, t=top_margin, b=bottom_margin),
        paper_bgcolor=_CHART_BACKGROUND,
        plot_bgcolor=_CHART_BACKGROUND,
        font=dict(color=_CHART_TEXT, size=12, family="system-ui, sans-serif"),
        hoverlabel=dict(bgcolor="#0B171E", bordercolor="#59737F", font_color=_CHART_TEXT),
        modebar=dict(bgcolor=_CHART_BACKGROUND, color="#A5B7C2", activecolor=_CHART_TEXT),
        separators=",.",
    )
    figure.update_xaxes(automargin=True, gridcolor=_CHART_GRID, zeroline=False)
    figure.update_yaxes(automargin=True, gridcolor=_CHART_GRID, zeroline=False)
    return figure


def _show_chart(figure: go.Figure, *, key: str, alt: str, height: int) -> None:
    figure.update_layout(height=height)
    st.plotly_chart(
        figure,
        theme=None,
        key=key,
        width="stretch",
        alt=alt,
        config={
            "displaylogo": False,
            "displayModeBar": "hover",
            "scrollZoom": False,
            "modeBarButtonsToRemove": ["zoomIn2d", "zoomOut2d", "autoScale2d"],
        },
    )


def build_bge_full_metrics_chart(
    full_partitions: pd.DataFrame,
    *,
    focus_config: str | None = None,
) -> go.Figure:
    """Compara Silhouette (cosseno), Davies–Bouldin e Calinski–Harabasz nas partições BGE full."""
    if not (full_partitions["representation"] == BGE_REPRESENTATION).all():
        raise ValueError("build_bge_full_metrics_chart aceita apenas partições BGE")
    if not (full_partitions["scope"] == "full").all():
        raise ValueError("build_bge_full_metrics_chart aceita apenas partições de escopo full")

    figure = make_subplots(
        rows=1,
        cols=3,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        subplot_titles=(
            "Silhouette (cosseno ↑)",
            "Davies–Bouldin (eucl. ↓)",
            "Calinski–Harabasz (↑)",
        ),
    )
    figure.update_annotations(font_size=12, yshift=6)

    configs = full_partitions["config_id"].tolist()
    colors = [
        _COLOR_ALERT
        if bool(is_deg)
        else (_COLOR_ACCENT if cid == focus_config else _COLOR_PRIMARY)
        for cid, is_deg in zip(configs, full_partitions["is_degenerate"], strict=True)
    ]
    custom_data = list(
        zip(
            full_partitions["config_id"],
            full_partitions["n_clusters"],
            full_partitions["max_cluster_size"],
            full_partitions["largest_cluster_pct_total"],
            full_partitions["silhouette_sample_size"],
            full_partitions["n_evaluated"],
            full_partitions["warnings"].replace("", "Nenhum"),
            strict=True,
        )
    )

    metrics_spec = (
        ("silhouette", 1, ".4f"),
        ("davies_bouldin", 2, ".4f"),
        ("calinski_harabasz", 3, ".2f"),
    )
    for col_name, col_idx, fmt in metrics_spec:
        figure.add_trace(
            go.Bar(
                x=full_partitions[col_name],
                y=configs,
                orientation="h",
                name=col_name,
                marker=dict(color=colors),
                customdata=custom_data,
                showlegend=False,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    f"Valor: %{{x:{fmt}}}<br>"
                    "Clusters: %{customdata[1]} · Maior cluster: %{customdata[2]:,d} "
                    "(%{customdata[3]:.2f}% de 5.000)<br>"
                    "Amostra Silhouette: %{customdata[4]:,d} de %{customdata[5]:,d} artigos<br>"
                    "Avisos: %{customdata[6]}<extra></extra>"
                ),
            ),
            row=1,
            col=col_idx,
        )
        figure.update_xaxes(rangemode="tozero", row=1, col=col_idx)

    figure.update_yaxes(type="category", autorange="reversed", showgrid=False, row=1, col=1)
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False, row=1, col=2)
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False, row=1, col=3)
    return _apply_dark_figure_style(figure, height=340, top_margin=46)


def build_hdbscan_tradeoff_chart(
    grouped_partitions: pd.DataFrame,
    *,
    focus_config: str | None = None,
) -> go.Figure:
    """Exibe Silhouette grouped_only lado a lado com a cobertura e taxa de ruído do HDBSCAN."""
    if not (grouped_partitions["representation"] == BGE_REPRESENTATION).all():
        raise ValueError("build_hdbscan_tradeoff_chart aceita apenas partições BGE")
    if not (grouped_partitions["scope"] == "grouped_only").all():
        raise ValueError("build_hdbscan_tradeoff_chart aceita apenas partições grouped_only")

    figure = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.07,
        subplot_titles=(
            "Cobertura vs. Ruído (%)",
            "Silhouette (grouped_only)",
        ),
    )
    figure.update_annotations(font_size=12, yshift=6)

    configs = grouped_partitions["config_id"].tolist()
    custom_data = list(
        zip(
            grouped_partitions["config_id"],
            grouped_partitions["grouped_articles"],
            grouped_partitions["noise_articles"],
            grouped_partitions["coverage_pct"],
            grouped_partitions["noise_pct"],
            grouped_partitions["n_clusters"],
            grouped_partitions["silhouette_sampling"],
            grouped_partitions["silhouette_sample_size"],
            grouped_partitions["identical_partner"].fillna("Nenhuma"),
            grouped_partitions["warnings"].replace("", "Nenhum"),
            strict=True,
        )
    )

    figure.add_trace(
        go.Bar(
            x=grouped_partitions["coverage_pct"],
            y=configs,
            orientation="h",
            name="Agrupados (%)",
            marker=dict(color=_COLOR_PRIMARY),
            customdata=custom_data,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Agrupados: %{customdata[1]:,d} de 5.000 (%{customdata[3]:.2f}%)<br>"
                "Ruído (−1): %{customdata[2]:,d} de 5.000 (%{customdata[4]:.2f}%)<br>"
                "Clusters: %{customdata[5]} · Par idêntico: %{customdata[8]}<br>"
                "Avisos: %{customdata[9]}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=grouped_partitions["noise_pct"],
            y=configs,
            orientation="h",
            name="Ruído −1 (%)",
            marker=dict(color="#304853"),
            customdata=custom_data,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Ruído (−1): %{customdata[2]:,d} de 5.000 (%{customdata[4]:.2f}%)<br>"
                "Agrupados: %{customdata[1]:,d} de 5.000 (%{customdata[3]:.2f}%)<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    sil_colors = [
        _COLOR_ALERT
        if bool(is_deg)
        else (_COLOR_ACCENT if cid == focus_config else _COLOR_SECONDARY)
        for cid, is_deg in zip(configs, grouped_partitions["is_degenerate"], strict=True)
    ]
    figure.add_trace(
        go.Bar(
            x=grouped_partitions["silhouette"],
            y=configs,
            orientation="h",
            name="Silhouette (grouped_only)",
            marker=dict(color=sil_colors),
            customdata=custom_data,
            showlegend=False,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Silhouette (grouped_only): %{x:.4f}<br>"
                "Base avaliada: %{customdata[1]:,d} artigos agrupados (%{customdata[3]:.2f}% de 5.000)<br>"
                "Protocolo Silhouette: %{customdata[6]} (%{customdata[7]:,d} avaliados)<br>"
                "Par globalmente idêntico: %{customdata[8]}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )

    figure.update_layout(
        barmode="stack",
        legend=dict(orientation="h", x=0, y=-0.14, yanchor="top"),
    )
    figure.update_xaxes(range=[0, 100], ticksuffix="%", row=1, col=1)
    figure.update_xaxes(rangemode="tozero", row=1, col=2)
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False, row=1, col=1)
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False, row=1, col=2)
    return _apply_dark_figure_style(
        figure,
        height=max(320, 34 * len(configs) + 100),
        top_margin=46,
        bottom_margin=36,
    )


def build_tfidf_metrics_chart(
    tfidf_partitions: pd.DataFrame,
    *,
    focus_config: str | None = None,
) -> go.Figure:
    """Compara Silhouette cosseno e participação do maior cluster nas 6 configurações TF-IDF."""
    if not (tfidf_partitions["representation"] == TFIDF_REPRESENTATION).all():
        raise ValueError("build_tfidf_metrics_chart aceita apenas partições TF-IDF")

    figure = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.07,
        subplot_titles=(
            "Silhouette Cosseno (esparsa ↑)",
            "Maior Cluster (% de 5.000)",
        ),
    )
    figure.update_annotations(font_size=12, yshift=6)

    configs = tfidf_partitions["config_id"].tolist()
    colors = [
        _COLOR_ACCENT if cid == focus_config else _COLOR_BLUE
        for cid in configs
    ]
    custom_data = list(
        zip(
            tfidf_partitions["config_id"],
            tfidf_partitions["n_features"],
            tfidf_partitions["k"],
            tfidf_partitions["min_cluster_size"],
            tfidf_partitions["max_cluster_size"],
            tfidf_partitions["largest_cluster_pct_total"],
            tfidf_partitions["silhouette_sample_size"],
            strict=True,
        )
    )

    figure.add_trace(
        go.Bar(
            x=tfidf_partitions["silhouette"],
            y=configs,
            orientation="h",
            marker=dict(color=colors),
            customdata=custom_data,
            showlegend=False,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Silhouette cosseno: %{x:.4f}<br>"
                "Vocabulário: %{customdata[1]:,d} termos · k=%{customdata[2]}<br>"
                "Amostra Silhouette: %{customdata[6]:,d} de 5.000 artigos<br>"
                "Davies–Bouldin / Calinski–Harabasz: Indisponíveis (matriz esparsa)<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=tfidf_partitions["largest_cluster_pct_total"],
            y=configs,
            orientation="h",
            marker=dict(color=_COLOR_SECONDARY),
            customdata=custom_data,
            showlegend=False,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Maior cluster: %{customdata[4]:,d} de 5.000 artigos (%{x:.2f}%)<br>"
                "Menor cluster: %{customdata[3]:,d} artigos<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )

    figure.update_xaxes(rangemode="tozero", row=1, col=1)
    figure.update_xaxes(range=[0, 100], ticksuffix="%", row=1, col=2)
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False, row=1, col=1)
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False, row=1, col=2)
    return _apply_dark_figure_style(figure, height=300, top_margin=46)


def build_kmeans_sweep_chart(sensitivity: KMeansSensitivitySlice) -> go.Figure:
    """Curvas de sensibilidade a k (k=2..15) destacando os valores de k com rótulos salvos."""
    if sensitivity.k_sweep is None:
        raise ValueError("k_sweep indisponível para construção do gráfico")

    sweep = sensitivity.k_sweep
    is_bge = sensitivity.representation == BGE_REPRESENTATION

    if is_bge:
        figure = make_subplots(
            rows=2,
            cols=2,
            horizontal_spacing=0.09,
            vertical_spacing=0.22,
            subplot_titles=(
                "Silhouette Cosseno (↑)",
                "Davies–Bouldin (↓)",
                "Calinski–Harabasz (↑)",
                "Inércia K-Means",
            ),
        )
        panels = (
            ("silhouette", 1, 1, ".4f", _COLOR_PRIMARY),
            ("davies_bouldin", 1, 2, ".4f", _COLOR_SECONDARY),
            ("calinski_harabasz", 2, 1, ".2f", _COLOR_BLUE),
            ("inertia", 2, 2, ".1f", _COLOR_ROSE),
        )
        height = 480
    else:
        figure = make_subplots(
            rows=1,
            cols=2,
            horizontal_spacing=0.09,
            subplot_titles=(
                "Silhouette Cosseno · TF-IDF 20k",
                "Inércia K-Means · TF-IDF 20k",
            ),
        )
        panels = (
            ("silhouette", 1, 1, ".4f", _COLOR_BLUE),
            ("inertia", 1, 2, ".1f", _COLOR_ROSE),
        )
        height = 320

    figure.update_annotations(font_size=12, yshift=6)

    custom_data = list(
        zip(
            sweep["k"],
            sweep["min_cluster_size"],
            sweep["max_cluster_size"],
            sweep["largest_cluster_pct"],
            sweep["persisted_config_id"].fillna("Apenas varredura"),
            strict=True,
        )
    )
    persisted = sweep.loc[sweep["has_persisted_labels"]]
    persisted_custom = list(
        zip(
            persisted["k"],
            persisted["min_cluster_size"],
            persisted["max_cluster_size"],
            persisted["largest_cluster_pct"],
            persisted["persisted_config_id"],
            strict=True,
        )
    )

    for col_name, row_idx, col_idx, fmt, color in panels:
        figure.add_trace(
            go.Scatter(
                x=sweep["k"],
                y=sweep[col_name],
                mode="lines+markers",
                name=col_name,
                line=dict(color=color, width=2),
                marker=dict(size=7, color=color),
                customdata=custom_data,
                showlegend=False,
                hovertemplate=(
                    "<b>k = %{customdata[0]}</b> (%{customdata[4]})<br>"
                    f"Valor: %{{y:{fmt}}}<br>"
                    "Clusters: %{customdata[1]:,d} a %{customdata[2]:,d} artigos "
                    "(maior: %{customdata[3]:.2f}%)<extra></extra>"
                ),
            ),
            row=row_idx,
            col=col_idx,
        )
        figure.add_trace(
            go.Scatter(
                x=persisted["k"],
                y=persisted[col_name],
                mode="markers",
                name="Catálogo persistido",
                marker=dict(
                    size=12,
                    color=_COLOR_ACCENT,
                    symbol="diamond",
                    line=dict(color="#0B171E", width=1.5),
                ),
                customdata=persisted_custom,
                showlegend=(row_idx == 1 and col_idx == 1),
                hovertemplate=(
                    "<b>%{customdata[4]}</b> (k = %{customdata[0]} · rótulos persistidos)<br>"
                    f"Valor: %{{y:{fmt}}}<br>"
                    "Clusters: %{customdata[1]:,d} a %{customdata[2]:,d} artigos<extra></extra>"
                ),
            ),
            row=row_idx,
            col=col_idx,
        )
        figure.update_xaxes(dtick=1, title_text="k", row=row_idx, col=col_idx)

    figure.update_layout(legend=dict(orientation="h", x=0, y=-0.14, yanchor="top"))
    return _apply_dark_figure_style(figure, height=height, top_margin=46, bottom_margin=36)


def build_tfidf_parameter_sensitivity_chart(param_table: pd.DataFrame) -> go.Figure:
    """Compara as 4 configurações de sensibilidade do vetorizador TF-IDF em k=8."""
    figure = go.Figure()
    colors = [
        _COLOR_ACCENT if bool(persisted) else _COLOR_BLUE
        for persisted in param_table["has_persisted_labels"]
    ]
    custom_data = list(
        zip(
            param_table["config"],
            param_table["ngram_range"],
            param_table["max_features"],
            param_table["min_df"],
            param_table["actual_features"],
            param_table["largest_cluster_pct"],
            param_table["persisted_config_id"].fillna("Apenas sensibilidade"),
            strict=True,
        )
    )
    figure.add_trace(
        go.Bar(
            x=param_table["silhouette"],
            y=param_table["config"],
            orientation="h",
            marker=dict(color=colors),
            customdata=custom_data,
            showlegend=False,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[6]})<br>"
                "Silhouette cosseno (k=8): %{x:.4f}<br>"
                "ngram_range=%{customdata[1]} · max_features=%{customdata[2]:,d} · min_df=%{customdata[3]}<br>"
                "Termos efetivos: %{customdata[4]:,d} · Maior cluster: %{customdata[5]:.2f}%<extra></extra>"
            ),
        )
    )
    figure.update_xaxes(rangemode="tozero", title_text="Silhouette Cosseno (k=8)")
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False)
    return _apply_dark_figure_style(figure, height=250, top_margin=24, bottom_margin=32)


def build_seed_stability_chart(
    stability_table: pd.DataFrame,
    *,
    focus_config: str | None = None,
) -> go.Figure:
    """Exibe ARI médio e intervalo [ari_min, ari_max] entre 5 sementes do K-Means."""
    figure = go.Figure()

    for rep, label, base_color in (
        (BGE_REPRESENTATION, "BGE-small-en-v1.5 (384d)", _COLOR_PRIMARY),
        (TFIDF_REPRESENTATION, "TF-IDF 10k (esparso)", _COLOR_BLUE),
    ):
        subset = stability_table.loc[stability_table["representation"].eq(rep)]
        if subset.empty:
            continue
        custom_data = list(
            zip(
                subset["config_id"],
                subset["k"],
                subset["ari_mean"],
                subset["ari_std"],
                subset["ari_min"],
                subset["ari_max"],
                subset["n_seeds"],
                subset["n_seed_pairs"],
                subset["seeds"],
                strict=True,
            )
        )
        marker_colors = [
            _COLOR_ACCENT if cid == focus_config else base_color
            for cid in subset["config_id"]
        ]
        figure.add_trace(
            go.Scatter(
                x=subset["ari_mean"],
                y=subset["config_id"],
                mode="markers",
                name=label,
                marker=dict(size=11, color=marker_colors),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=subset["error_plus"],
                    arrayminus=subset["error_minus"],
                    color=base_color,
                    thickness=2,
                    width=6,
                ),
                customdata=custom_data,
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (k=%{customdata[1]})<br>"
                    "ARI médio: %{customdata[2]:.4f} ± %{customdata[3]:.4f} (DP)<br>"
                    "Intervalo observado: [%{customdata[4]:.4f}, %{customdata[5]:.4f}]<br>"
                    "Protocolo: %{customdata[6]} sementes (%{customdata[8]}) · "
                    "%{customdata[7]} pares<extra></extra>"
                ),
            )
        )

    figure.update_xaxes(range=[0.4, 1.03], title_text="ARI entre inicializações (faixa min–máx e média)")
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False)
    figure.update_layout(legend=dict(orientation="h", x=0, y=-0.22, yanchor="top"))
    return _apply_dark_figure_style(figure, height=330, top_margin=24, bottom_margin=44)


def _format_ari_cell(value: float) -> str:
    val = float(value)
    if val == 0.0:
        return "0,00"
    if abs(val) < 0.005:
        return f"{val:.4f}".replace(".", ",")
    return f"{val:.2f}".replace(".", ",")


def build_full_ari_heatmap(full_ari_matrix: pd.DataFrame) -> go.Figure:
    """Constroi o heatmap simétrico 13x13 de ARI entre as partições de escopo full."""
    labels = list(full_ari_matrix.columns)
    z_values = full_ari_matrix.to_numpy(dtype="float64")
    text_values = [
        [_format_ari_cell(val) for val in row]
        for row in z_values
    ]

    figure = go.Figure(
        data=go.Heatmap(
            z=z_values,
            x=labels,
            y=labels,
            text=text_values,
            texttemplate="%{text}",
            textfont=dict(size=9),
            zmin=-0.05,
            zmax=1.0,
            colorscale=[
                [0.0, "#1A2E38"],
                [0.35, "#335C72"],
                [0.7, "#5FA8A6"],
                [1.0, "#81DDCF"],
            ],
            colorbar=dict(title="ARI", thickness=14),
            hovertemplate=(
                "<b>%{y}</b> × <b>%{x}</b><br>"
                "ARI (escopo full · 5.000 artigos): %{z:.4f}<extra></extra>"
            ),
        )
    )
    figure.update_xaxes(tickangle=-35, showgrid=False)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return _apply_dark_figure_style(figure, height=540, top_margin=20, bottom_margin=28)


def build_focus_concordance_chart(concordance_slice: pd.DataFrame) -> go.Figure:
    """Gráfico de barras horizontais para os pares válidos de ARI da configuração em foco."""
    valid = concordance_slice.loc[concordance_slice["valid"]].copy()
    figure = go.Figure()

    scope_styles = (
        ("full", "Escopo full (5.000 artigos · 100%)", _COLOR_PRIMARY),
        ("grouped_intersection", "Interseção agrupada parcial (HDBSCAN)", _COLOR_ACCENT),
    )
    for scope_key, label, color in scope_styles:
        subset = valid.loc[valid["comparison_scope"].eq(scope_key)]
        if subset.empty:
            continue
        custom_data = list(
            zip(
                subset["focus_config"],
                subset["other_config"],
                subset["comparison_type"],
                subset["comparison_scope"],
                subset["n_intersection"],
                subset["intersection_coverage_pct"],
                subset["focus_clusters_intersection"],
                subset["focus_clusters_total"],
                subset["other_clusters_intersection"],
                subset["other_clusters_total"],
                subset["warnings"].replace("", "Nenhum"),
                strict=True,
            )
        )
        figure.add_trace(
            go.Bar(
                x=subset["ari"],
                y=subset["other_config"],
                orientation="h",
                name=label,
                marker=dict(color=color),
                customdata=custom_data,
                hovertemplate=(
                    "<b>%{customdata[0]}</b> × <b>%{customdata[1]}</b><br>"
                    "ARI: %{x:.4f} (%{customdata[3]})<br>"
                    "Interseção avaliada: %{customdata[4]:,d} de 5.000 artigos "
                    "(%{customdata[5]:.2f}%)<br>"
                    "Clusters na interseção: %{customdata[6]}/%{customdata[7]} (foco) · "
                    "%{customdata[8]}/%{customdata[9]} (comparada)<br>"
                    "Avisos: %{customdata[10]}<extra></extra>"
                ),
            )
        )

    figure.update_xaxes(range=[-0.05, 1.05], title_text="Adjusted Rand Index (ARI)")
    figure.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=valid["other_config"].tolist()[::-1],
        showgrid=False,
    )
    figure.update_layout(legend=dict(orientation="h", x=0, y=-0.14, yanchor="top"))
    return _apply_dark_figure_style(
        figure,
        height=max(300, 24 * len(valid) + 110),
        top_margin=20,
        bottom_margin=38,
    )


def render_internal_metrics_section(
    bundle: ExperimentsBundle,
    *,
    representation: str,
    family: str | None,
    focus_config: str,
) -> None:
    """Renderiza a seção de métricas internas respeitando as regras de comparabilidade."""
    st.header("Métricas internas por representação", anchor=False)
    internal = slice_internal_metrics(bundle, representation=representation, family=family)

    if representation == BGE_REPRESENTATION:
        st.caption(
            "Espaço semântico denso `bge-small-en-v1.5:384d_l2` (384 dimensões, normalização L2). "
            "Valores de Silhouette não são diretamente comparáveis aos do espaço esparso TF-IDF."
        )
        if not internal.full_partitions.empty:
            with st.container(border=True, gap="small"):
                st.subheader("BGE · Partições completas (`scope = full` · 5.000 artigos)", anchor=False)
                st.caption(
                    "Cobertura integral (100%, 0 ruído). Silhouette calculada com distância **cosseno** "
                    "sobre amostra determinística de **2.000 de 5.000 artigos** (`seed=42`). "
                    "Davies–Bouldin e Calinski–Harabasz calculados com geometria **euclidiana** nos 5.000 artigos."
                )
                if "agglomerative_average_k8" in set(internal.full_partitions["config_id"]):
                    st.info(
                        "**Diagnóstico de degenerescência (`agglomerative_average_k8`):** concentra "
                        "**4.983 de 5.000 artigos (99,66%)** em um único cluster e cria clusters unitários "
                        "(`cluster_unitario;cluster_dominante`). O baixo Davies–Bouldin (**1,6661**) decorre "
                        "desse colapso estrutural (`Calinski–Harabasz = 2,09`), não de boa separação temática."
                    )
                _show_chart(
                    build_bge_full_metrics_chart(internal.full_partitions, focus_config=focus_config),
                    key="experiments_bge_full_metrics",
                    alt="Comparação de Silhouette, Davies-Bouldin e Calinski-Harabasz nas partições BGE completas.",
                    height=340,
                )

        if not internal.grouped_only_partitions.empty:
            with st.container(border=True, gap="small"):
                st.subheader(
                    "BGE · Núcleos densos HDBSCAN (`scope = grouped_only` · cobertura parcial)",
                    anchor=False,
                )
                st.caption(
                    "No HDBSCAN, artigos com rótulo `-1` (ruído por baixa densidade local) são excluídos "
                    "das métricas internas. Cada configuração avalia um subconjunto diferente de artigos "
                    "(`840` a `2.840` de `5.000`) e possui um `comparability_group` próprio — portanto, "
                    "**não há ranking direto contra partições `full`**."
                )
                st.info(
                    "**Pares globalmente idênticos e cobertura:** `hdbscan_eom_mcs20_ms5` e "
                    "`hdbscan_eom_mcs30_ms5` produzem exatamente a mesma partição (`2.840` agrupados, "
                    "`56,80%`, `cluster_dominante` com `2.809` artigos e Silhouette amostrada em `2.000` pontos). "
                    "`hdbscan_eom_mcs50_ms10` e `hdbscan_eom_mcs100_ms10` também são idênticas (`1.298` "
                    "agrupados, `25,96%`). Nas 9 configurações com `<= 1.342` agrupados (`cobertura_baixa < 50%`), "
                    "a Silhouette cosseno é calculada de forma **exata (`full`)** sobre todos os artigos agrupados."
                )
                if internal.supplementary_eom_unavailable_reason is not None:
                    st.warning(
                        "Probabilidade média de pertinência do HDBSCAN EOM indisponível: "
                        f"{internal.supplementary_eom_unavailable_reason}"
                    )
                hdb_fig = build_hdbscan_tradeoff_chart(
                    internal.grouped_only_partitions, focus_config=focus_config
                )
                _show_chart(
                    hdb_fig,
                    key="experiments_bge_hdbscan_metrics",
                    alt="Cobertura, ruído e Silhouette grouped_only para as configurações HDBSCAN.",
                    height=int(hdb_fig.layout.height),
                )
    else:
        st.caption(
            "Espaço lexical esparso `tfidf:10000f_sparse` e `tfidf:20000f_sparse` (formato CSR, L2). "
            "A diferença de dimensionalidade e esparsidade impede comparação direta da Silhouette absoluta com o BGE."
        )
        with st.container(border=True, gap="small"):
            st.subheader("TF-IDF · Candidatos K-Means (`scope = full` · 5.000 artigos)", anchor=False)
            st.caption(
                "Cobertura integral (100%, 0 ruído). Silhouette calculada com distância **cosseno** "
                "sobre amostra determinística de **2.000 de 5.000 artigos** (`seed=42`)."
            )
            st.info(
                "**Métricas euclidianas indisponíveis por decisão metodológica:** "
                "Davies–Bouldin e Calinski–Harabasz estão registrados como "
                "**Indisponível (`matriz_esparsa_nao_densificada`)** porque exigem densificação "
                "das matrizes esparsas de 10.000 e 20.000 termos."
            )
            _show_chart(
                build_tfidf_metrics_chart(internal.full_partitions, focus_config=focus_config),
                key="experiments_tfidf_metrics",
                alt="Silhouette cosseno e tamanho do maior cluster nas configurações TF-IDF.",
                height=300,
            )


def render_kmeans_sensitivity_section(
    bundle: ExperimentsBundle,
    *,
    representation: str,
) -> None:
    """Renderiza as curvas k=2..15 e a sensibilidade do vetorizador TF-IDF."""
    st.header("Sensibilidade de hiperparâmetros (varredura K-Means)", anchor=False)
    sensitivity = slice_kmeans_sensitivity(bundle, representation=representation)

    with st.container(border=True, gap="small"):
        if representation == BGE_REPRESENTATION:
            st.subheader("Varredura `k = 2..15` no espaço BGE 384d", anchor=False)
            st.caption(
                "Indicadores extraídos de `clustering/v1/kmeans_metrics.csv`. Os marcadores em losango "
                "destacam as configurações com rótulos por artigo persistidos no catálogo (`k ∈ {5, 7, 8, 9}`). "
                "As métricas divergem quanto ao `k` ótimo: `k=2` maximiza Calinski–Harabasz (361,87), "
                "`k=8` maximiza Silhouette (0,1472) e `k=9` minimiza Davies–Bouldin (2,9904)."
            )
        else:
            st.subheader("Varredura `k = 2..15` no baseline TF-IDF (20.000 termos)", anchor=False)
            st.caption(
                "Indicadores extraídos de `tfidf_baseline/v1/kmeans_k_sensitivity.csv`. Os marcadores em "
                "losango destacam os candidatos promovidos ao catálogo (`k ∈ {5, 8, 13}`)."
            )

        if sensitivity.k_sweep is None:
            st.warning(
                "Varredura complementar `k = 2..15` indisponível. "
                f"{sensitivity.k_sweep_unavailable_reason}"
            )
        else:
            sweep_fig = build_kmeans_sweep_chart(sensitivity)
            _show_chart(
                sweep_fig,
                key=f"experiments_kmeans_sweep_{representation}",
                alt=f"Curva de sensibilidade para k de 2 a 15 na representação {representation}.",
                height=int(sweep_fig.layout.height),
            )

    if representation == TFIDF_REPRESENTATION:
        with st.container(border=True, gap="small"):
            st.subheader("Sensibilidade aos parâmetros do vetorizador TF-IDF (`k = 8`)", anchor=False)
            st.caption(
                "Comparação entre 4 parametrizações do vetorizador em `k = 8` "
                "(`tfidf_baseline/v1/tfidf_parameter_sensitivity.csv`). Os candidatos em destaque "
                "(`vocabulario_10k` → `tfidf_10k_k8` e `baseline` → `tfidf_20k_k8`) possuem rótulos persistidos."
            )
            if sensitivity.parameter_sensitivity is None:
                st.warning(
                    "Tabela complementar de sensibilidade do vetorizador TF-IDF indisponível. "
                    f"{sensitivity.parameter_sensitivity_unavailable_reason}"
                )
            else:
                _show_chart(
                    build_tfidf_parameter_sensitivity_chart(sensitivity.parameter_sensitivity),
                    key="experiments_tfidf_param_sensitivity",
                    alt="Comparação de Silhouette cosseno para quatro configurações do vetorizador TF-IDF.",
                    height=250,
                )


def render_seed_stability_section(
    bundle: ExperimentsBundle,
    *,
    focus_config: str,
) -> None:
    """Renderiza a seção de estabilidade entre sementes de inicialização do K-Means."""
    st.header("Estabilidade entre sementes de inicialização", anchor=False)
    stability = slice_seed_stability(bundle)

    with st.container(border=True, gap="small"):
        st.subheader("Sensibilidade à semente do K-Means (`seed_initialization`)", anchor=False)
        st.caption(
            "Calculada em `evaluation/v1/seed_stability.csv` sobre **5 sementes** (`11, 21, 42, 73, 101`, "
            "totalizando **10 pares** de execuções por configuração) para as 4 configurações K-Means BGE e "
            "as 3 configurações K-Means do vocabulário principal TF-IDF 10k."
        )
        st.info(
            "**Distinção metodológica obrigatória:** estes indicadores medem apenas a consistência entre "
            "inicializações do K-Means sobre o corpus fixo de 5.000 artigos. **Não foi executada estabilidade "
            "por reamostragem/bootstrap** (`resampling_stability_executed = false`), e estes valores não "
            "devem ser confundidos com a concordância estrutural entre configurações distintas."
        )
        _show_chart(
            build_seed_stability_chart(stability, focus_config=focus_config),
            key="experiments_seed_stability",
            alt="Gráfico de ARI médio e intervalo mínimo-máximo entre sementes do K-Means.",
            height=330,
        )

        display_df = pd.DataFrame({
            "Configuração": stability["config_id"],
            "Representação": stability["representation"],
            "k": stability["k"],
            "Sementes (pares)": [
                f"{int(n)} ({int(p)} pares)"
                for n, p in zip(stability["n_seeds"], stability["n_seed_pairs"], strict=True)
            ],
            "ARI médio": stability["ari_mean"].map(lambda v: _fmt_dec(v, 4)),
            "Desvio-padrão": stability["ari_std"].map(lambda v: _fmt_dec(v, 4)),
            "ARI mínimo": stability["ari_min"].map(lambda v: _fmt_dec(v, 4)),
            "ARI máximo": stability["ari_max"].map(lambda v: _fmt_dec(v, 4)),
        })
        st.dataframe(display_df, hide_index=True, width="stretch")


def render_concordance_section(
    bundle: ExperimentsBundle,
    *,
    focus_config: str,
) -> None:
    """Renderiza o heatmap 13x13 de partições completas, o explorador pareado e os pares idênticos."""
    st.header("Concordância estrutural entre partições (ARI)", anchor=False)
    st.caption(
        "O Adjusted Rand Index (ARI) compara a atribuição de pares de artigos alinhados por `openalex_id`. "
        "Por operar sobre rótulos combinatórios, permite comparar diferentes algoritmos e representações "
        "(BGE vs TF-IDF), desde que respeitado o escopo avaliado (`full` vs `grouped_intersection`)."
    )

    with st.container(border=True, gap="small"):
        st.subheader("Matriz ARI `13 × 13` · Partições completas (`scope = full`)", anchor=False)
        st.caption(
            "Todas as 13 partições completas avaliam 100% dos 5.000 artigos (`78` pares fora da diagonal, "
            "todos válidos). Observe a concordância entre `kmeans_k8` e `agglomerative_ward_k8` (**0,7139**), "
            "entre `kmeans_k8` e `tfidf_10k_k8` (**0,4420**), e o isolamento de `agglomerative_average_k8` (**≈ 0**)."
        )
        _show_chart(
            build_full_ari_heatmap(bundle.full_ari_matrix),
            key="experiments_full_ari_heatmap",
            alt="Heatmap 13 por 13 de concordância ARI entre todas as partições completas.",
            height=540,
        )

    with st.container(border=True, gap="small"):
        st.subheader(f"Comparações pareadas da configuração em foco (`{focus_config}`)", anchor=False)
        if st.session_state.get(_CONCORDANCE_TYPE_KEY) not in (None, *COMPARISON_TYPES):
            st.session_state.pop(_CONCORDANCE_TYPE_KEY, None)
        selected_type = st.selectbox(
            "Filtrar por tipo de comparação",
            [None, *COMPARISON_TYPES],
            index=0,
            format_func=_COMPARISON_TYPE_LABELS.__getitem__,
            key=_CONCORDANCE_TYPE_KEY,
        )

        concordance_slice = slice_concordance_for_config(
            bundle,
            focus_config,
            comparison_type=selected_type,
            include_invalid=True,
        )
        valid_count = int(concordance_slice["valid"].sum())
        invalid_count = int((~concordance_slice["valid"]).sum())
        st.caption(
            f"**{len(concordance_slice)} pares selecionados** para `{focus_config}`: "
            f"**{valid_count} válidos** e **{invalid_count} inválidos**. "
            "Nas comparações `grouped_intersection` (envolvendo HDBSCAN), o ARI é calculado "
            "**exclusivamente sobre os artigos agrupados simultaneamente por ambas as partições**."
        )

        if valid_count > 0:
            focus_fig = build_focus_concordance_chart(concordance_slice)
            _show_chart(
                focus_fig,
                key="experiments_focus_concordance_chart",
                alt=f"Concordância ARI entre {focus_config} e as demais configurações válidas.",
                height=int(focus_fig.layout.height),
            )

        if invalid_count > 0:
            st.warning(
                f"**{invalid_count} comparações inválidas (`menos_de_2_clusters_na_intersecao`):** "
                "quando uma das partições colapsa para apenas **1 cluster dentro da interseção agrupada**, "
                "o ARI não é definido e permanece ausente (nunca substituído por `0,0`)."
            )

        concordance_table = pd.DataFrame({
            "Partição comparada": concordance_slice["other_config"],
            "Representação": concordance_slice["other_representation"],
            "Tipo": concordance_slice["comparison_type"],
            "Escopo ARI": concordance_slice["comparison_scope"],
            "Interseção (n)": concordance_slice["n_intersection"].map(_fmt_int),
            "Cobertura interseção": concordance_slice["intersection_coverage_pct"].map(
                lambda v: _fmt_pct(v, 2)
            ),
            "Clusters na interseção (foco / outra)": [
                f"{int(fi)}/{int(ft)} · {int(oi)}/{int(ot)}"
                for fi, ft, oi, ot in zip(
                    concordance_slice["focus_clusters_intersection"],
                    concordance_slice["focus_clusters_total"],
                    concordance_slice["other_clusters_intersection"],
                    concordance_slice["other_clusters_total"],
                    strict=True,
                )
            ],
            "ARI / Status": concordance_slice["ari_status_label"],
            "Idêntica global?": concordance_slice["identical_partition"].map(
                lambda b: "Sim" if bool(b) else "Não"
            ),
        })
        st.dataframe(concordance_table, hide_index=True, width="stretch")

    with st.container(border=True, gap="small"):
        st.subheader("Configurações distintas com partições globalmente idênticas", anchor=False)
        st.caption(
            "Verificadas por assinatura canônica SHA-256 sobre os 5.000 artigos "
            "(`evaluation/v1/identical_partitions.csv`). Não devem ser contadas como soluções independentes."
        )
        identical = bundle.identical_partitions
        ident_display = pd.DataFrame({
            "Configuração A": identical["config_a"],
            "Configuração B": identical["config_b"],
            "Escopo": identical["scope"],
            "Clusters": identical["n_clusters"],
            "Agrupados": identical["grouped_articles"].map(_fmt_int),
            "Ruído (−1)": identical["noise_articles"].map(_fmt_int),
            "Cobertura": identical["coverage_pct"].map(lambda v: _fmt_pct(v, 2)),
            "ARI": identical["ari"].map(lambda v: _fmt_dec(v, 4)),
            "Assinatura SHA-256 (prefixo)": identical["partition_signature"].str.slice(0, 16) + "…",
        })
        st.dataframe(ident_display, hide_index=True, width="stretch")


def render_hyperparameters_and_limitations(
    bundle: ExperimentsBundle,
    *,
    representation: str,
    family: str | None,
) -> None:
    """Renderiza a tabela de hiperparâmetros e o painel recolhível de limitações metodológicas."""
    st.header("Hiperparâmetros e condições experimentais", anchor=False)
    show_all = st.toggle(
        "Exibir todas as 24 configurações na tabela (ignorar filtro da barra lateral)",
        value=False,
        key="experiments_show_all_hyperparameters",
    )
    table = format_hyperparameter_table(
        bundle,
        representation=None if show_all else representation,
        family=None if show_all else family,
    )

    prov = bundle.provenance
    params = prov.parameters
    st.caption(
        f"Mostrando **{len(table)} de {len(bundle.evaluation_metrics)} configurações** · "
        f"Modelo de embeddings `{prov.embedding_model}` · "
        f"Semente padrão `{params['random_seed']}` · "
        f"Amostra solicitada da Silhouette `{_fmt_int(params['silhouette_sample_size'])}` · "
        f"Run ID `{prov.run_id[:16]}…`"
    )

    display_table = pd.DataFrame({
        "Configuração": table["config_id"],
        "Espaço vetorial": table["feature_space"],
        "Algoritmo": table["algorithm"],
        "Hiperparâmetros": table["hyperparameters_display"],
        "Distância": table["clustering_distance"],
        "Escopo": table["scope"],
        "Clusters": table["n_clusters"],
        "Agrupados / Total": [
            f"{_fmt_int(g)} / {_fmt_int(t)} ({_fmt_pct(c, 2)})"
            for g, t, c in zip(
                table["grouped_articles"],
                table["n_articles"],
                table["coverage_pct"],
                strict=True,
            )
        ],
        "Maior cluster (% total)": [
            f"{_fmt_int(m)} ({_fmt_pct(p, 2)})"
            for m, p in zip(
                table["max_cluster_size"],
                table["largest_cluster_pct_total"],
                strict=True,
            )
        ],
        "Silhouette": table["silhouette"].map(lambda v: _fmt_dec(v, 4)),
        "Protocolo Silhouette": table["silhouette_protocol"],
        "Davies–Bouldin": [
            _fmt_dec(v, 4) if pd.notna(v) else status
            for v, status in zip(
                table["davies_bouldin"], table["davies_bouldin_status"], strict=True
            )
        ],
        "Calinski–Harabasz": [
            _fmt_dec(v, 2) if pd.notna(v) else status
            for v, status in zip(
                table["calinski_harabasz"], table["calinski_harabasz_status"], strict=True
            )
        ],
        "Par idêntico": table["identical_partner"].fillna("—"),
        "Avisos": table["warnings_display"],
    })
    st.dataframe(display_table, hide_index=True, width="stretch")

    with st.expander("Limitações metodológicas e regras de interpretação científica"):
        st.markdown("**Limitações registradas no manifesto oficial (`evaluation/v1/manifest.json`):**")
        for limitation in prov.limitations:
            st.markdown(f"- {limitation}")
        st.markdown(
            "\n**Regras de comparabilidade aplicadas nesta página:**\n"
            "- **Incomparabilidade geométrica entre espaços:** a Silhouette em `bge-small-en-v1.5:384d_l2` "
            "(384 dimensões densas) e em `tfidf:10000f_sparse` / `20000f_sparse` (alta dimensão esparsa) "
            "não mede a mesma geometria; a comparação entre representações deve ser lida pelo **ARI**.\n"
            "- **Denominadores e escopo (`full` vs `grouped_only`):** configurações HDBSCAN descartam "
            "`43,20%` a `83,20%` do corpus como ruído (`-1`); Silhouettes mais altas em `grouped_only` "
            "refletem apenas a compacidade dos núcleos densos remanescentes.\n"
            "- **ARI em interseção parcial (`grouped_intersection`):** um ARI alto entre K-Means e HDBSCAN "
            "(ou entre dois HDBSCAN) aplica-se apenas ao subconjunto `n_intersection` de artigos agrupados "
            "por ambos, sem implicar equivalência na base completa de 5.000 artigos."
        )
