"""Visão geral do corpus científico do ResearchAtlas."""

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parents[1]
for source in (str(_ROOT), str(_ROOT / "src")):
    if source not in sys.path:
        sys.path.insert(0, source)

from app.components import load_corpus, render_filters, render_metrics, render_overview_charts
from research_atlas.dashboard.loaders import REFERENCE_PARTITION
from research_atlas.dashboard.transforms import summarize_corpus


def main() -> None:
    st.set_page_config(page_title="ResearchAtlas", page_icon="🔬", layout="wide")
    st.title("ResearchAtlas")
    st.markdown(
        "Explore o corpus de publicações sobre inteligência artificial recuperadas "
        "por área de amostragem e seus agrupamentos por similaridade semântica."
    )
    st.caption("Fonte dos artigos: OpenAlex · Corpus ResearchAtlas v1")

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

    st.header("Visão geral", anchor=False)
    st.caption(
        "As contagens e os percentuais descrevem o recorte selecionado. "
        "As áreas são estratos usados na coleta dos artigos."
    )
    if summary.cluster_count is not None:
        st.caption(
            f"Partição semântica de referência: `{REFERENCE_PARTITION}`. "
            "Na composição, o percentual usa o total de cada cluster no recorte."
        )

    render_metrics(summary)
    if summary.article_count == 0:
        st.info("Nenhum artigo no recorte")
        return

    render_overview_charts(summary)


if __name__ == "__main__":
    main()
