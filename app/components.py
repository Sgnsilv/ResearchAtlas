"""Carregamento em cache, filtros e gráficos da visão geral."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from research_atlas.dashboard.loaders import (
    AREA,
    ASSIGNMENTS,
    CLUSTER_MANIFEST,
    DATASET,
    DATASET_MANIFEST,
    PROJECT_ROOT,
    REFERENCE_PARTITION,
    YEAR,
    DashboardDataError,
    DashboardLoader,
)
from research_atlas.dashboard.transforms import CorpusFilters, CorpusSummary

_DATASET_FILES = (DATASET, DATASET_MANIFEST)
_ASSIGNMENT_FILES = (ASSIGNMENTS, CLUSTER_MANIFEST)

_YEARS_KEY = "overview_years"
_AREAS_KEY = "overview_areas"
_CLUSTERS_KEY = "overview_clusters"

_AREA_COLORS = {
    "Astronomia": "#3868a6",
    "Biologia": "#2b8577",
    "Clima": "#b97827",
    "Engenharia": "#6c60a5",
    "Medicina": "#a34b67",
}
_CUSTOM_DATA = ["article_count", "denominator", "percentage"]

FileSignature = tuple[str, int | None, int | None, str | None]


def _file_signature(path: Path) -> FileSignature:
    try:
        if path.resolve() != path:
            return str(path), None, None, "redirecionado"
        status = path.stat()
    except (OSError, RuntimeError) as error:
        return str(path), None, None, type(error).__name__
    return str(path), status.st_size, status.st_mtime_ns, None


@st.cache_data(max_entries=8, show_spinner=False)
def _read_corpus(
    project_root: str, signatures: tuple[FileSignature, ...], *, with_clusters: bool
) -> tuple[pd.DataFrame | None, str | None]:
    loader = DashboardLoader(Path(project_root))
    try:
        corpus = loader.load_clustered_corpus() if with_clusters else loader.load_dataset()
    except DashboardDataError as error:
        # Guarda também falhas esperadas até que os arquivos mudem.
        return None, str(error)
    return corpus, None


def load_corpus(*, with_clusters: bool) -> tuple[pd.DataFrame | None, str | None]:
    """Usa metadados dos arquivos como chave, mantendo a verificação no loader."""
    root = PROJECT_ROOT.resolve()
    processed = root / "data" / "processed"
    artifacts = _DATASET_FILES + _ASSIGNMENT_FILES if with_clusters else _DATASET_FILES
    signatures = tuple(_file_signature(processed / artifact) for artifact in artifacts)
    return _read_corpus(str(root), signatures, with_clusters=with_clusters)


def _clear_filters() -> None:
    for key in (_YEARS_KEY, _AREAS_KEY, _CLUSTERS_KEY):
        st.session_state.pop(key, None)


def render_filters(corpus: pd.DataFrame) -> CorpusFilters:
    """Mostra as opções do corpus disponível e retorna o recorte solicitado."""
    years = sorted(corpus[YEAR].unique().tolist())
    areas = sorted(corpus[AREA].unique().tolist())
    clusters = (
        sorted(corpus[REFERENCE_PARTITION].unique().tolist())
        if REFERENCE_PARTITION in corpus else []
    )
    for key, options in (
        (_YEARS_KEY, years), (_AREAS_KEY, areas), (_CLUSTERS_KEY, clusters),
    ):
        options_key = f"{key}_options"
        if st.session_state.get(options_key) != options:
            st.session_state.pop(key, None)
            st.session_state[options_key] = options

    with st.sidebar:
        st.header("Filtros", anchor=False)
        year_range = None
        if len(years) > 1:
            year_range = st.select_slider(
                "Ano de publicação", options=years, value=(years[0], years[-1]),
                key=_YEARS_KEY, help="O intervalo inclui os dois anos selecionados.",
            )
        elif years:
            year_range = (years[0], years[0])
            st.caption(f"Ano de publicação: {years[0]}")

        selected_areas = st.multiselect(
            "Áreas de amostragem", options=areas, default=areas, key=_AREAS_KEY,
            placeholder="Selecione as áreas",
        )
        selected_clusters = st.multiselect(
            "Clusters", options=clusters, default=clusters, key=_CLUSTERS_KEY,
            disabled=not clusters, format_func=lambda value: f"Cluster {value}",
            placeholder="Selecione os clusters" if clusters else "Sem atribuições disponíveis",
        )
        st.button("Limpar filtros", on_click=_clear_filters, width="stretch")

    return CorpusFilters(
        year_range=year_range,
        sampling_areas=selected_areas,
        clusters=selected_clusters if clusters else None,
    )


def render_metrics(summary: CorpusSummary) -> None:
    metrics = (
        ("Artigos", summary.article_count),
        ("Áreas de amostragem", summary.sampling_area_count),
        ("Anos", summary.year_count),
        ("Clusters", summary.cluster_count),
    )
    for column, (label, value) in zip(st.columns(4), metrics, strict=True):
        display = f"{value:,}".replace(",", ".") if value is not None else "Indisponível"
        column.metric(label, display, border=True)


def render_distribution(
    table: pd.DataFrame,
    dimension: str,
    label: str,
    *,
    key: str,
    horizontal: bool = False,
) -> None:
    """Exibe uma tabela agregada de contagens com percentual e base no hover."""
    position = {"x": "article_count", "y": dimension} if horizontal else {
        "x": dimension, "y": "article_count",
    }
    fill = {"color": AREA, "color_discrete_map": _AREA_COLORS} if dimension == AREA else {
        "color_discrete_sequence": ["#3868a6"],
    }
    figure = px.bar(
        table, **position, **fill, labels={dimension: label, "article_count": "Artigos"},
        custom_data=_CUSTOM_DATA,
    )
    figure.update_layout(
        height=310, margin=dict(l=8, r=12, t=12, b=8), showlegend=False,
        separators=",.",
    )
    if horizontal:
        figure.update_yaxes(type="category", autorange="reversed", title=None)
    else:
        figure.update_xaxes(type="category")
    category = "%{y}" if horizontal else "%{x}"
    figure.update_traces(
        hovertemplate=(
            f"<b>{label}: {category}</b><br>"
            "%{customdata[0]:d} de %{customdata[1]:d} artigos"
            " (%{customdata[2]:.1f}% do recorte)<extra></extra>"
        )
    )
    st.plotly_chart(figure, key=key, width="stretch", config={"displaylogo": False})


def render_cluster_composition(table: pd.DataFrame) -> None:
    """Exibe a participação dos estratos dentro de cada cluster do recorte."""
    figure = px.bar(
        table, x=REFERENCE_PARTITION, y="percentage", color=AREA,
        custom_data=[*_CUSTOM_DATA, AREA],
        color_discrete_map=_AREA_COLORS,
        category_orders={
            AREA: sorted(table[AREA].unique().tolist()),
            REFERENCE_PARTITION: table[REFERENCE_PARTITION].unique().tolist(),
        },
        labels={
            REFERENCE_PARTITION: "Cluster", "percentage": "Artigos no cluster (%)",
            AREA: "Estrato de amostragem",
        },
    )
    figure.update_xaxes(type="category")
    figure.update_yaxes(range=[0, 100], ticksuffix="%")
    figure.update_layout(
        height=330, margin=dict(l=8, r=12, t=12, b=8), separators=",.",
        legend=dict(orientation="h", y=-0.24),
    )
    figure.update_traces(
        hovertemplate=(
            "<b>Cluster %{x} · %{customdata[3]}</b><br>"
            "%{customdata[0]:d} de %{customdata[1]:d} artigos"
            " (%{y:.1f}% do cluster no recorte)<extra></extra>"
        )
    )
    st.plotly_chart(figure, key="overview_composition", width="stretch", config={"displaylogo": False})


def render_overview_charts(summary: CorpusSummary) -> None:
    year_column, area_column = st.columns(2)
    with year_column:
        st.subheader("Artigos por ano", anchor=False)
        render_distribution(summary.by_year, YEAR, "Ano de publicação", key="overview_by_year")
    with area_column:
        st.subheader("Artigos por área de amostragem", anchor=False)
        render_distribution(
            summary.by_sampling_area, AREA, "Estrato de amostragem",
            key="overview_by_area", horizontal=True,
        )

    if summary.cluster_count is not None:
        cluster_column, composition_column = st.columns([2, 3])
        with cluster_column:
            st.subheader("Artigos por cluster", anchor=False)
            render_distribution(
                summary.by_cluster, REFERENCE_PARTITION, "Cluster", key="overview_by_cluster",
            )
        with composition_column:
            st.subheader("Composição por área", anchor=False)
            render_cluster_composition(summary.cluster_composition)
