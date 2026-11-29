"""Carregamento em cache, filtros e gráficos da visão geral."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from research_atlas.dashboard.loaders import (
    AREA,
    ASSIGNMENTS,
    BRIDGE_SUMMARY,
    CLUSTER_MANIFEST,
    DATASET,
    DATASET_MANIFEST,
    EVALUATION_MANIFEST,
    EVALUATION_METRICS,
    INTERPRETATION_MANIFEST,
    PROJECT_ROOT,
    REFERENCE_PARTITION,
    VALIDATION_SUMMARY,
    YEAR,
    DashboardDataError,
    DashboardLoader,
)
from research_atlas.dashboard.transforms import CorpusFilters, CorpusSummary

_DATASET_FILES = (DATASET, DATASET_MANIFEST)
_ASSIGNMENT_FILES = (ASSIGNMENTS, CLUSTER_MANIFEST)
_PUBLISHED_MANIFESTS = {
    EVALUATION_METRICS: EVALUATION_MANIFEST,
    BRIDGE_SUMMARY: INTERPRETATION_MANIFEST,
    VALIDATION_SUMMARY: INTERPRETATION_MANIFEST,
}

_YEARS_KEY = "overview_years"
_AREAS_KEY = "overview_areas"
_CLUSTERS_KEY = "overview_clusters"

_AREA_COLORS = {
    "Astronomia": "#7DBCF3",
    "Biologia": "#61D1AF",
    "Clima": "#F3C36B",
    "Engenharia": "#BEA4F7",
    "Medicina": "#EE93B0",
}
_AREA_PATTERNS = dict(zip(_AREA_COLORS, ("", "/", ".", "x", "-"), strict=True))
# Rótulos curtos e temas provisórios publicados em reports/experiments/cluster_interpretation.md.
CLUSTER_THEMES = {
    0: ("Falhas e manutenção", "Diagnóstico de falhas e manutenção industrial"),
    1: ("Estrutura e microscopia", "Estrutura molecular e microscopia eletrônica"),
    2: ("Objetos astronômicos", "Observação e caracterização de objetos astronômicos"),
    3: ("Controle e robótica", "Controle, robótica e sistemas autônomos"),
    4: ("Genética e genômica", "Genética e genômica"),
    5: ("Clima e sensoriamento", "Previsão climática e sensoriamento ambiental"),
    6: ("Diagnóstico e imagem", "Diagnóstico clínico e imagens médicas"),
    7: ("IA em saúde, ética e educação", "Panoramas de IA em saúde, ética e educação"),
}
_CHART_BACKGROUND = "#13262F"
_CHART_TEXT = "#EEF4F8"
_CHART_GRID = "#304853"
_COUNT_COLOR = "#81DDCF"
_CLUSTER_COLOR = "#BEA4F7"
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


@st.cache_data(max_entries=12, show_spinner=False)
def _read_published_aggregate(
    project_root: str, artifact: str, signatures: tuple[FileSignature, ...]
) -> tuple[pd.DataFrame | dict | None, str | None]:
    try:
        return DashboardLoader(Path(project_root)).load_public_aggregate(artifact), None
    except DashboardDataError as error:
        return None, str(error)


def load_published_aggregate(artifact: str) -> tuple[pd.DataFrame | dict | None, str | None]:
    """Lê somente o agregado da Home e seu manifesto, com cache independente."""
    manifest = _PUBLISHED_MANIFESTS[artifact]
    root = PROJECT_ROOT.resolve()
    processed = root / "data" / "processed"
    signatures = tuple(_file_signature(processed / name) for name in (artifact, manifest))
    return _read_published_aggregate(str(root), artifact, signatures)


def _clear_filters() -> None:
    for key in (_YEARS_KEY, _AREAS_KEY, _CLUSTERS_KEY):
        st.session_state.pop(key, None)


def _cluster_label(cluster: int) -> str:
    themes = CLUSTER_THEMES.get(cluster)
    return f"{cluster} · {themes[0]}" if themes else str(cluster)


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
        st.button("Limpar filtros", on_click=_clear_filters, width="stretch")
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
            placeholder="Selecione as áreas", wrap=False,
            help="Estratos usados na coleta dos artigos.",
        )
        selected_clusters = st.multiselect(
            "Clusters", options=clusters, default=clusters, key=_CLUSTERS_KEY,
            disabled=not clusters, format_func=_cluster_label, wrap=False,
            placeholder="Selecione os clusters" if clusters else "Sem atribuições disponíveis",
            help="Os nomes abreviam os temas provisórios da partição de referência.",
        )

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
    with st.container(key="overview_metrics"):
        for column, (label, value) in zip(st.columns(4), metrics, strict=True):
            display = f"{value:,}".replace(",", ".") if value is not None else "Indisponível"
            column.metric(label, display, border=True)


def _show_chart(figure, *, key: str, alt: str, height: int) -> None:
    figure.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=4, r=12, t=12, b=8),
        paper_bgcolor=_CHART_BACKGROUND,
        plot_bgcolor=_CHART_BACKGROUND,
        font=dict(color=_CHART_TEXT, size=12, family="system-ui, sans-serif"),
        hoverlabel=dict(bgcolor="#0B171E", bordercolor="#59737F", font_color=_CHART_TEXT),
        modebar=dict(bgcolor=_CHART_BACKGROUND, color="#A5B7C2", activecolor=_CHART_TEXT),
        separators=",.",
    )
    figure.update_xaxes(automargin=True, gridcolor=_CHART_GRID, zeroline=False)
    figure.update_yaxes(automargin=True, gridcolor=_CHART_GRID, zeroline=False)
    st.plotly_chart(
        figure, theme=None, key=key, width="stretch", alt=alt,
        config={
            "displaylogo": False, "displayModeBar": "hover", "scrollZoom": False,
            "modeBarButtonsToRemove": ["zoomIn2d", "zoomOut2d", "autoScale2d"],
        },
    )


def render_distribution(
    table: pd.DataFrame,
    dimension: str,
    label: str,
    *,
    key: str,
    height: int,
    horizontal: bool = False,
) -> None:
    """Exibe uma tabela agregada de contagens com percentual e base no hover."""
    position = {"x": "article_count", "y": dimension} if horizontal else {
        "x": dimension, "y": "article_count",
    }
    color = _CLUSTER_COLOR if dimension == REFERENCE_PARTITION else _COUNT_COLOR
    fill = (
        {"color": AREA, "color_discrete_map": _AREA_COLORS}
        if dimension == AREA else {"color_discrete_sequence": [color]}
    )
    figure = px.bar(
        table, **position, **fill, labels={dimension: label, "article_count": "Artigos"},
        custom_data=_CUSTOM_DATA,
    )
    figure.update_layout(showlegend=False, bargap=0.38)
    if horizontal:
        figure.update_yaxes(type="category", autorange="reversed", title=None, showgrid=False)
        figure.update_xaxes(showgrid=True, rangemode="tozero", tickformat=",d")
    else:
        figure.update_xaxes(type="category", showgrid=False)
        figure.update_yaxes(showgrid=True, rangemode="tozero", tickformat=",d")
    category = "%{y}" if horizontal else "%{x}"
    heading = f"{label}: {category}"
    if dimension == REFERENCE_PARTITION:
        ids = table[REFERENCE_PARTITION].tolist()
        names = [_cluster_label(cluster) for cluster in ids]
        figure.update_yaxes(tickvals=ids, ticktext=names)
        figure.update_traces(hovertext=names)
        heading = "Cluster %{hovertext}"
    figure.update_traces(
        hovertemplate=(
            f"<b>{heading}</b><br>"
            "%{customdata[0]:,d} de %{customdata[1]:,d} artigos"
            " (%{customdata[2]:.1f}% do recorte)<extra></extra>"
        )
    )
    _show_chart(figure, key=key, alt=f"Distribuição dos artigos por {label.lower()}.", height=height)


def render_cluster_composition(table: pd.DataFrame, *, height: int) -> None:
    """Exibe a participação dos estratos dentro de cada cluster do recorte."""
    labels = table[REFERENCE_PARTITION].map(_cluster_label)
    figure = px.bar(
        table.assign(cluster_label=labels),
        x=REFERENCE_PARTITION, y="percentage", color=AREA, pattern_shape=AREA,
        custom_data=[*_CUSTOM_DATA, AREA, "cluster_label"],
        color_discrete_map=_AREA_COLORS,
        pattern_shape_map=_AREA_PATTERNS,
        category_orders={
            AREA: sorted(table[AREA].unique().tolist()),
            REFERENCE_PARTITION: table[REFERENCE_PARTITION].unique().tolist(),
        },
        labels={
            REFERENCE_PARTITION: "Cluster", "percentage": "Artigos no cluster (%)",
            AREA: "Estrato de amostragem",
        },
    )
    figure.update_xaxes(type="category", showgrid=False)
    figure.update_yaxes(range=[0, 100], ticksuffix="%", showgrid=True)
    figure.update_layout(
        barmode="stack", bargap=0.38,
        legend=dict(orientation="h", x=0, y=-0.23, yanchor="top"),
    )
    figure.update_traces(
        hovertemplate=(
            "<b>Cluster %{customdata[4]}</b><br>%{customdata[3]}<br>"
            "%{customdata[0]:,d} de %{customdata[1]:,d} artigos"
            " (%{y:.1f}% do cluster no recorte)<extra></extra>"
        )
    )
    _show_chart(
        figure, key="overview_composition",
        alt="Composição percentual dos clusters por estrato de amostragem.", height=height,
    )


def render_overview_charts(summary: CorpusSummary) -> None:
    with st.container(key="overview_sampling"):
        year_column, area_column = st.columns(2)
        with year_column.container(border=True, gap="xxsmall"):
            st.subheader("Artigos por ano", anchor=False)
            render_distribution(
                summary.by_year, YEAR, "Ano de publicação", key="overview_by_year", height=258,
            )
        with area_column.container(border=True, gap="xxsmall"):
            st.subheader("Artigos por área de amostragem", anchor=False)
            render_distribution(
                summary.by_sampling_area, AREA, "Estrato de amostragem",
                key="overview_by_area", height=258, horizontal=True,
            )

    if summary.cluster_count is not None:
        st.header("Agrupamentos semânticos", anchor=False)
        st.caption(
            f"Partição de referência `{REFERENCE_PARTITION}`, com temas provisórios abreviados. "
            "Na composição, a base do percentual é o total de cada cluster no recorte."
        )
        with st.container(key="overview_clusters_charts"):
            cluster_column, composition_column = st.columns(2)
            with cluster_column.container(border=True, gap="xxsmall"):
                st.subheader("Artigos por cluster", anchor=False)
                render_distribution(
                    summary.by_cluster, REFERENCE_PARTITION, "Cluster",
                    key="overview_by_cluster", height=315, horizontal=True,
                )
            with composition_column.container(border=True, gap="xxsmall"):
                st.subheader("Composição dos clusters por área", anchor=False)
                render_cluster_composition(summary.cluster_composition, height=315)
