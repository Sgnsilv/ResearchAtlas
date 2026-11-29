"""Página interativa do Cluster Explorer."""

import streamlit as st

from app.explorer_components import (
    clear_article_selection,
    load_map_corpus,
    render_article_details,
    render_article_search,
    render_concentration,
    render_controls,
    render_map,
    render_map_summary,
)
from research_atlas.dashboard.explorer_transforms import (
    ConfigurationUnavailableError,
    slice_projection,
)
from research_atlas.dashboard.loaders import ID


def main() -> None:
    with st.container(key="explorer_intro", gap="xsmall"):
        st.title("Cluster Explorer", anchor=False)
        st.caption(
            "UMAP é uma projeção visual em 2D dos embeddings BGE. "
            "Proximidade no mapa não comprova interdisciplinaridade."
        )

    with st.spinner("Carregando a projeção publicada…", show_time=True):
        corpus, error = load_map_corpus()
    if corpus is None:
        clear_article_selection()
        st.warning(error)
        return

    try:
        configuration, filters, labels, color_by, hide_noise = render_controls(corpus)
        result = slice_projection(
            corpus, configuration, filters=filters, labels=labels, hide_noise=hide_noise,
        )
    except ConfigurationUnavailableError:
        clear_article_selection()
        st.warning("Configuração de cluster indisponível.")
        return

    st.header("Mapa UMAP", anchor=False)
    render_concentration(corpus, configuration)
    if not result.sampling_count:
        clear_article_selection()
        st.info("Nenhum artigo no recorte.")
        return
    if not result.article_count:
        clear_article_selection()
        st.info("Nenhum rótulo de cluster corresponde ao recorte e aos filtros selecionados.")
        return

    render_map_summary(result, configuration)
    selected = render_article_search(result.articles)
    if result.visible.empty:
        st.info("O recorte contém apenas ruído oculto. Desative «Ocultar ruído» para ver os artigos.")
    else:
        render_map(result.visible, corpus, configuration, color_by)
    if selected is not None:
        article = corpus.loc[corpus[ID].eq(selected)].iloc[0]
        render_article_details(article, configuration, visible=result.visible[ID].eq(selected).any())

    with st.expander("Como interpretar o mapa"):
        st.markdown(
            "Cada ponto representa um artigo. As coordenadas permanecem as mesmas ao trocar de configuração. "
            "Proximidades são aproximações de vizinhança nos embeddings. Distâncias globais, densidade "
            "e separação visual dependem da projeção. Os rótulos pertencem à partição selecionada. "
            "As áreas são estratos de amostragem. O tópico primário do OpenAlex é uma classificação automática."
        )


if __name__ == "__main__":
    main()
