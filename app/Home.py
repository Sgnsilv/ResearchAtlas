"""Visão geral do corpus científico do ResearchAtlas."""

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parents[1]
for source in (str(_ROOT), str(_ROOT / "src")):
    if source not in sys.path:
        sys.path.insert(0, source)

from app.components import load_corpus, render_filters, render_metrics, render_overview_charts
from app.scientific_context import render_scientific_context
from research_atlas.dashboard.transforms import summarize_corpus


def _render_overview() -> None:
    corpus, assignment_error = load_corpus(with_clusters=True)
    if corpus is None:
        corpus, dataset_error = load_corpus(with_clusters=False)
        if corpus is None:
            st.warning(f"Corpus indisponível. {dataset_error}")
            return
        st.warning(
            "Atribuições de cluster indisponíveis. Os gráficos por ano e área "
            f"continuam disponíveis. {assignment_error}"
        )

    filters = render_filters(corpus)
    summary = summarize_corpus(corpus, filters)

    st.header("Visão geral do recorte", anchor=False)
    st.caption(
        "Contagens e percentuais se referem ao recorte selecionado. "
        "As áreas representam os estratos usados na coleta."
    )

    render_metrics(summary)
    if summary.article_count == 0:
        st.info("Nenhum artigo no recorte")
        return

    render_overview_charts(summary)


def _render_home() -> None:
    with st.container(key="overview_intro", gap="xsmall"):
        st.caption("Corpus v1 · OpenAlex")
        st.title("ResearchAtlas", anchor=False)
        st.markdown(
            "Publicações sobre inteligência artificial, organizadas por ano, "
            "estrato de amostragem e similaridade semântica."
        )

    _render_overview()
    render_scientific_context()


def main() -> None:
    st.set_page_config(page_title="ResearchAtlas", page_icon="🔬", layout="wide")
    st.html(Path(__file__).with_name("overview.css"))
    st.navigation([
        st.Page(_render_home, title="Visão geral", default=True),
        st.Page("Cluster_Explorer.py", title="Cluster Explorer", url_path="cluster-explorer"),
        st.Page("ML_Experiments.py", title="ML Experiments", url_path="ml-experiments"),
    ]).run()


if __name__ == "__main__":
    main()
