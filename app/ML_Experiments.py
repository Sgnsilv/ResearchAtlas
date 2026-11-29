"""Página de experimentos comparativos de ML do ResearchAtlas."""

import streamlit as st

from app.experiments_components import (
    load_experiments,
    render_concordance_section,
    render_experiment_controls,
    render_experiment_overview_metrics,
    render_hyperparameters_and_limitations,
    render_internal_metrics_section,
    render_kmeans_sensitivity_section,
    render_seed_stability_section,
)


def main() -> None:
    with st.container(key="experiments_intro", gap="xsmall"):
        st.caption("Experimentos v1 · Avaliação determinística offline")
        st.title("ML Experiments", anchor=False)
        st.markdown(
            "Comparação sistemática entre representações (embeddings densos `bge-small-en-v1.5` vs. baseline "
            "léxico `TF-IDF`), famílias de algoritmos, sensibilidade de hiperparâmetros, estabilidade por sementes "
            "e concordância estrutural (ARI) nos 5.000 artigos do corpus."
        )

    with st.spinner("Carregando artefatos publicados dos experimentos…", show_time=True):
        bundle, error = load_experiments()
    if bundle is None:
        st.warning(error)
        return

    representation, family, focus_config = render_experiment_controls(bundle)
    render_experiment_overview_metrics(bundle)

    render_internal_metrics_section(
        bundle,
        representation=representation,
        family=family,
        focus_config=focus_config,
    )
    render_kmeans_sensitivity_section(
        bundle,
        representation=representation,
    )
    render_seed_stability_section(
        bundle,
        focus_config=focus_config,
    )
    render_concordance_section(
        bundle,
        focus_config=focus_config,
    )
    render_hyperparameters_and_limitations(
        bundle,
        representation=representation,
        family=family,
    )


if __name__ == "__main__":
    main()
