"""Cache, controles e mapa Plotly do Cluster Explorer."""

from html import escape
from pathlib import Path
from textwrap import wrap

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import (
    CLUSTER_THEMES,
    FileSignature,
    _AREA_COLORS,
    _CHART_BACKGROUND,
    _CHART_GRID,
    _CHART_TEXT,
    _file_signature,
)
from research_atlas.dashboard.explorer_loaders import (
    BGE_METADATA,
    CLUSTER_CONFIGURATIONS,
    NOISE_LABEL,
    PROJECTION,
    PROJECTION_MANIFEST,
    ExplorerLoader,
)
from research_atlas.dashboard.explorer_transforms import (
    LABEL,
    ConfigurationUnavailableError,
    ExplorerSlice,
    align_projection,
    dominant_cluster,
    observed_labels,
)
from research_atlas.dashboard.loaders import (
    AREA,
    ASSIGNMENTS,
    CLUSTER_MANIFEST,
    DATASET,
    DATASET_MANIFEST,
    ID,
    PROJECT_ROOT,
    REFERENCE_PARTITION,
    YEAR,
    DashboardDataError,
)
from research_atlas.dashboard.transforms import CorpusFilters

_MAP_FILES = (
    DATASET, DATASET_MANIFEST, ASSIGNMENTS, CLUSTER_MANIFEST,
    BGE_METADATA, PROJECTION, PROJECTION_MANIFEST,
)
_FAMILIES = {
    "kmeans": "K-Means",
    "agglomerative": "Agglomerative",
    "eom": "HDBSCAN EOM",
    "leaf": "HDBSCAN Leaf",
}
_CLUSTER_COLORS = (
    "#81DDCF", "#BEA4F7", "#F3C36B", "#7DBCF3", "#EE93B0", "#B7DB72",
    "#F6A278", "#B2C1EA", "#6ED8E9", "#DBA2DD", "#D8D68A", "#F59889",
    "#9FB0F6", "#96D8A1", "#E8C2F2", "#F4CFAC", "#D0AB76", "#8ED1B8",
)
_ALGORITHM_KEY = "explorer_algorithm"
_CONFIG_KEY = "explorer_configuration"
_YEARS_KEY = "explorer_years"
_AREAS_KEY = "explorer_areas"
_COLORS_KEY = "explorer_color"
_NOISE_KEY = "explorer_hide_noise"
_ARTICLE_KEY = "explorer_selected_article"
_SEARCH_KEY = "explorer_article_search"
_MAP_REVISION_KEY = "explorer_selection_revision"


@st.cache_data(max_entries=4, show_spinner=False)
def _read_map_corpus(
    project_root: Path, signatures: tuple[FileSignature, ...],
) -> tuple[pd.DataFrame | None, str | None]:
    loader = ExplorerLoader(project_root)
    try:
        corpus = loader.load_clustered_corpus()
    except DashboardDataError as error:
        problem = "Corpus indisponível" if error.artifact in (DATASET, DATASET_MANIFEST) else (
            "Configurações de cluster indisponíveis"
        )
        return None, f"{problem}. {error}"

    try:
        return align_projection(corpus, loader.load_projection()), None
    except DashboardDataError as error:
        return None, f"Projeção UMAP indisponível. {error}"


def load_map_corpus() -> tuple[pd.DataFrame | None, str | None]:
    root = PROJECT_ROOT.resolve()
    processed = root / "data" / "processed"
    signatures = tuple(_file_signature(processed / name) for name in _MAP_FILES)
    return _read_map_corpus(root, signatures)


def cluster_label(configuration: str, label: int) -> str:
    if label == NOISE_LABEL:
        return "Ruído (−1)"
    if configuration == REFERENCE_PARTITION and label in CLUSTER_THEMES:
        return f"{label} · {CLUSTER_THEMES[label][0]}"
    return f"Cluster {label}"


def _configuration_label(configuration: str) -> str:
    spec = CLUSTER_CONFIGURATIONS[configuration]
    if spec.k is None:
        return f"min_cluster_size={spec.min_cluster_size} · min_samples={spec.min_samples}"
    if spec.linkage is not None:
        return f"{spec.linkage.capitalize()} · k={spec.k}"
    return f"k={spec.k}"


def _restore_filters(label_key: str) -> None:
    for key in (_YEARS_KEY, _AREAS_KEY, label_key, _COLORS_KEY, _NOISE_KEY):
        st.session_state.pop(key, None)


def render_controls(
    corpus: pd.DataFrame,
) -> tuple[str, CorpusFilters, list[int], str, bool]:
    families: dict[str, list[str]] = {}
    for configuration, spec in CLUSTER_CONFIGURATIONS.items():
        if configuration in corpus:
            families.setdefault(spec.selection_method or spec.algorithm, []).append(configuration)
    if not families:
        raise ConfigurationUnavailableError("Nenhuma partição")

    with st.sidebar:
        st.subheader("Configuração do mapa", anchor=False)
        if st.session_state.get(_ALGORITHM_KEY) not in families:
            st.session_state.pop(_ALGORITHM_KEY, None)
        family = st.selectbox(
            "Algoritmo", list(families), format_func=_FAMILIES.__getitem__, key=_ALGORITHM_KEY,
        )
        options = families[family]
        default = REFERENCE_PARTITION if REFERENCE_PARTITION in options else options[0]
        if st.session_state.get(_CONFIG_KEY) not in options:
            st.session_state.pop(_CONFIG_KEY, None)
        configuration = st.selectbox(
            "Configuração", options, index=options.index(default),
            format_func=_configuration_label, key=_CONFIG_KEY,
        )
        st.caption(f"Partição `{configuration}`")

        observed = observed_labels(corpus, configuration)
        label_key = f"explorer_labels_{configuration}"
        label_domain = (configuration, observed)
        if st.session_state.get("explorer_label_domain") != label_domain:
            st.session_state.pop(label_key, None)
            st.session_state["explorer_label_domain"] = label_domain

        st.subheader("Filtros", anchor=False)
        st.button("Restaurar filtros", on_click=_restore_filters, args=(label_key,), width="stretch")
        years = sorted(corpus[YEAR].unique().tolist())
        year_range = st.select_slider(
            "Ano de publicação", years, value=(years[0], years[-1]), key=_YEARS_KEY,
            help="Os dois limites do intervalo são inclusivos.",
        )
        areas = sorted(corpus[AREA].unique().tolist())
        area_count = len(st.session_state.get(_AREAS_KEY, areas))
        with st.popover(f"Estratos de amostragem · {area_count}/{len(areas)}", width="stretch"):
            selected_areas = st.multiselect(
                "Estratos de amostragem", areas, default=areas, key=_AREAS_KEY, wrap=True,
            )
        label_count = len(st.session_state.get(label_key, observed))
        with st.popover(f"Rótulos da partição · {label_count}/{len(observed)}", width="stretch"):
            selected_labels = st.multiselect(
                "Rótulos da partição", observed, default=observed, key=label_key, wrap=True,
                format_func=lambda label: cluster_label(configuration, label), disabled=not observed,
            )
        color_by = st.radio(
            "Colorir por", [LABEL, AREA], key=_COLORS_KEY, horizontal=True,
            format_func={LABEL: "Cluster", AREA: "Estrato de amostragem"}.__getitem__,
        )
        hide_noise = CLUSTER_CONFIGURATIONS[configuration].algorithm == "hdbscan" and st.toggle(
            "Ocultar ruído", key=_NOISE_KEY,
            help="A cobertura continua usando o recorte antes desta ocultação.",
        )

    return configuration, CorpusFilters(year_range, selected_areas), selected_labels, color_by, hide_noise


def _count(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def render_map_summary(result: ExplorerSlice, configuration: str) -> None:
    st.caption(
        f"**{_count(len(result.visible))} de {_count(result.article_count)} artigos** "
        "do recorte visíveis no mapa."
    )
    if CLUSTER_CONFIGURATIONS[configuration].algorithm == "hdbscan":
        percentage = f"{100 * result.coverage:.2f}".replace(".", ",")
        total = _count(result.article_count)
        st.caption(
            f"Cobertura HDBSCAN **{percentage}%** "
            f"({_count(result.grouped_count)} de {total} artigos atribuídos) · "
            f"Ruído **{_count(result.noise_count)} de {total} artigos**. "
            "Base do recorte antes de ocultar pontos."
        )


def render_concentration(corpus: pd.DataFrame, configuration: str) -> None:
    dominance = dominant_cluster(corpus, configuration)
    if dominance is None:
        return
    label, count, total = dominance
    proportion = f"{100 * count / total:.2f}".replace(".", ",")
    st.info(
        f"No corpus integral, o Agglomerative Average atribuiu **{_count(count)} de {_count(total)} "
        f"artigos ({proportion}%)** ao **cluster {label}**. O mapa mantém os rótulos publicados."
    )


def _set_article(article_id: str | None) -> None:
    st.session_state[_ARTICLE_KEY] = article_id
    st.session_state[_SEARCH_KEY] = article_id


def _reset_map_selection() -> None:
    st.session_state[_MAP_REVISION_KEY] = st.session_state.get(_MAP_REVISION_KEY, 0) + 1


def clear_article_selection() -> None:
    if st.session_state.get(_ARTICLE_KEY) is not None:
        _set_article(None)
        _reset_map_selection()


def article_from_map_selection(selection: dict) -> str | None:
    for point in reversed(selection.get("selection", {}).get("points", [])):
        fields = point.get("customdata")
        if isinstance(fields, (tuple, list)) and fields and isinstance(fields[0], str):
            return fields[0]
    return None


def _select_on_map(map_key: str) -> None:
    article_id = article_from_map_selection(st.session_state[map_key])
    if article_id is not None:
        _set_article(article_id)


def _select_by_text() -> None:
    article_id = st.session_state[_SEARCH_KEY]
    if st.session_state.get(_ARTICLE_KEY) is not None:
        _reset_map_selection()
    st.session_state[_ARTICLE_KEY] = article_id


def render_article_search(articles: pd.DataFrame) -> str | None:
    selected = st.session_state.get(_ARTICLE_KEY)
    if selected is not None and not articles[ID].eq(selected).any():
        clear_article_selection()
        selected = None

    ordered = articles.sort_values(["title", YEAR, ID])
    labels = {
        article_id: f"{title} · {year} · {article_id.rsplit('/', 1)[-1]}"
        for article_id, title, year in ordered[[ID, "title", YEAR]].itertuples(index=False, name=None)
    }
    with st.container(key="explorer_article_controls"):
        search, clear = st.columns([4, 1], vertical_alignment="bottom")
        search.selectbox(
            "Buscar artigo no recorte", list(labels), index=None, format_func=labels.__getitem__,
            key=_SEARCH_KEY, on_change=_select_by_text, placeholder="Digite o título ou o ID OpenAlex",
            help="Também é possível selecionar um artigo clicando em um ponto do mapa.",
        )
        clear.button(
            "Limpar seleção", width="stretch", on_click=clear_article_selection, disabled=selected is None,
        )
        if selected is not None:
            st.markdown("[Ir aos detalhes do artigo selecionado](#detalhes-do-artigo)")
    return selected


def render_article_details(article: pd.Series, configuration: str, *, visible: bool) -> None:
    label = int(article[configuration])
    spec = CLUSTER_CONFIGURATIONS[configuration]
    algorithm = _FAMILIES[spec.selection_method or spec.algorithm]
    with st.container(border=True, key="explorer_article_details", gap="small"):
        st.header("Detalhes do artigo", anchor="detalhes-do-artigo")
        st.subheader(article["title"], anchor=False)
        st.markdown(f"**Publicação** {article[YEAR]} · **Estrato de amostragem** {article[AREA]}")
        cluster = "Ruído (−1)" if label == NOISE_LABEL else f"Cluster {label}"
        st.markdown(f"**Algoritmo** {algorithm} · **Configuração** `{configuration}` · **Rótulo** {cluster}")
        if configuration == REFERENCE_PARTITION and label in CLUSTER_THEMES:
            st.markdown(f"**Tema provisório** {CLUSTER_THEMES[label][1]}")
        if not visible:
            st.caption("O artigo pertence ao recorte e está oculto no mapa pelo controle de ruído.")
        topic = article["primary_topic_name"]
        if isinstance(topic, str) and topic.strip():
            st.markdown(f"**Tópico primário OpenAlex (classificação automática)** {topic}")
        links = [f"[OpenAlex](<{article[ID]}>)"]
        doi = article["doi"]
        if isinstance(doi, str) and doi.strip():
            links.insert(0, f"[DOI {doi.removeprefix('https://doi.org/')}](<{doi}>)")
        st.markdown(" · ".join(links))

        abstract = article["abstract"]
        if isinstance(abstract, str) and abstract.strip():
            with st.expander("Resumo"):
                st.write(abstract)
        else:
            st.caption("Resumo indisponível no corpus.")


def _extent(series: pd.Series) -> list[float]:
    lo, hi = float(series.min()), float(series.max())
    margin = 0.025 * (hi - lo) or 1.0
    return [lo - margin, hi + margin]


def build_map(
    visible: pd.DataFrame, corpus: pd.DataFrame, configuration: str, color_by: str,
) -> go.Figure:
    """Um ponto por artigo visível, com o ID persistido em customdata."""
    figure = go.Figure()

    def add_trace(points: pd.DataFrame, name: str, color: str, *, noise: bool = False) -> None:
        titles = points["title"].map(lambda title: "<br>".join(escape(line) for line in wrap(title, 64)))
        labels = points[LABEL].map(lambda label: cluster_label(configuration, label))
        opacity = 0.46 if noise else 0.6
        size = 4 if noise else 5
        figure.add_trace(go.Scattergl(
            name=name, x=points["x"], y=points["y"], mode="markers",
            customdata=list(zip(points[ID], titles, points[YEAR], points[AREA], labels, strict=True)),
            marker=dict(color=color, size=size, opacity=opacity, symbol="x" if noise else "circle"),
            selected=dict(marker=dict(opacity=1, size=9)),
            unselected=dict(marker=dict(opacity=opacity)),
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>Ano %{customdata[2]} · %{customdata[3]}"
                "<br>%{customdata[4]}<extra></extra>"
            ),
        ))

    noise = visible[LABEL].eq(NOISE_LABEL)
    for group, points in visible.loc[~noise].groupby(color_by, sort=True):
        if color_by == AREA:
            add_trace(points, group, _AREA_COLORS[group])
        else:
            color = _CLUSTER_COLORS[group % len(_CLUSTER_COLORS)]
            add_trace(points, cluster_label(configuration, group), color)
    if noise.any():
        add_trace(visible.loc[noise], "Ruído (−1)", "#C6D2D9", noise=True)

    legend = dict(orientation="h", x=0, y=-0.055, yanchor="top", maxheight=0.18)
    if len(figure.data) > 12:
        legend.update(entrywidth=92, entrywidthmode="pixels", font=dict(size=11))
    figure.update_layout(
        template="plotly_dark", paper_bgcolor=_CHART_BACKGROUND, plot_bgcolor=_CHART_BACKGROUND,
        font=dict(color=_CHART_TEXT, family="system-ui, sans-serif"),
        margin=dict(l=8, r=8, t=16, b=10), height=540, dragmode="pan",
        clickmode="event+select", legend=legend,
        uirevision=PROJECTION,
    )
    figure.update_xaxes(
        range=_extent(corpus["x"]), showticklabels=False,
        gridcolor=_CHART_GRID, zeroline=False, constrain="range",
    )
    figure.update_yaxes(
        range=_extent(corpus["y"]), showticklabels=False,
        gridcolor=_CHART_GRID, zeroline=False, scaleanchor="x", constrain="range",
    )
    return figure


def render_map(visible: pd.DataFrame, corpus: pd.DataFrame, configuration: str, color_by: str) -> None:
    map_key = f"explorer_map_{st.session_state.get(_MAP_REVISION_KEY, 0)}"
    st.plotly_chart(
        build_map(visible, corpus, configuration, color_by),
        theme=None, key=map_key, width="stretch", on_select=lambda: _select_on_map(map_key),
        selection_mode="points",
        config={
            "displaylogo": False, "doubleClick": "reset", "scrollZoom": False,
            "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
        },
        alt="Mapa UMAP com um ponto por artigo visível e símbolos de ruído no HDBSCAN.",
    )
