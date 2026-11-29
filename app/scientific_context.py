"""Resultados científicos publicados para a visão geral."""

import streamlit as st

from app.components import CLUSTER_THEMES, load_published_aggregate
from research_atlas.dashboard.loaders import (
    BRIDGE_SUMMARY,
    EVALUATION_METRICS,
    REFERENCE_PARTITION,
    VALIDATION_SUMMARY,
)


def _render_reference_partition() -> None:
    st.subheader("Partição de referência", anchor=False)
    st.markdown(f"`{REFERENCE_PARTITION}` · **{len(CLUSTER_THEMES)} clusters temáticos**")
    evaluation, error = load_published_aggregate(EVALUATION_METRICS)
    if evaluation is None:
        st.warning(f"Avaliação publicada da partição indisponível. {error}")
    else:
        row = evaluation.iloc[0]
        coverage = f"{row['coverage_pct']:g}".replace(".", ",")
        silhouette = f"{row['silhouette']:.4f}".replace(".", ",")
        sample_size = f"{row['silhouette_sample_size']:,}".replace(",", ".")
        st.markdown(f"Cobertura **{coverage}%** · Silhouette cosseno **{silhouette}**")
        st.caption(
            "Escopo `full` da avaliação, referente à partição do corpus completo. "
            f"A Silhouette cosseno foi estimada sobre uma amostra de {sample_size} artigos."
        )

    with st.expander("Temas provisórios publicados"):
        st.table(
            {"Cluster": list(CLUSTER_THEMES), "Tema provisório": [
                theme for _, theme in CLUSTER_THEMES.values()
            ]},
            hide_index=True, border="horizontal",
        )


def _render_bridges() -> None:
    st.subheader("Possíveis pontes interdisciplinares", anchor=False)
    bridges, error = load_published_aggregate(BRIDGE_SUMMARY)
    if bridges is None:
        st.warning(f"Resumo público de pontes indisponível. {error}")
        return

    st.markdown(
        f"**{bridges['candidates']} candidatos identificados** · "
        f"{bridges['strong']} fortes · {bridges['weak']} fracos"
    )
    st.caption(
        "A classificação forte ou fraca é uma hipótese exploratória de triagem "
        "que orienta a leitura qualitativa. A integração entre campos precisa ser verificada."
    )


def _render_validation() -> None:
    st.subheader("Validação humano–IA", anchor=False)
    validation, error = load_published_aggregate(VALIDATION_SUMMARY)
    if validation is None:
        st.warning(f"Resumo público da validação indisponível. {error}")
        return

    reviewers = " e ".join(validation["reviewers"])
    st.markdown(f"Concordância entre {reviewers}.")
    blocks = validation["blocks"]
    labels = {"A": "A · Coerência temática", "B": "B · Possíveis pontes"}
    for key, label in labels.items():
        block = blocks[key]
        percentage = f"{block['agreement_percent']:.2f}".replace(".", ",")
        st.markdown(
            f"**Bloco {label}**: {block['exact_matches']}/{block['items']} ({percentage}% de concordância exata)"
        )

    resolved = blocks["A"]["resolved"] + blocks["B"]["resolved"]
    pending = blocks["A"]["pending"] + blocks["B"]["pending"]
    st.caption(
        f"{resolved} consensos registrados · {pending} divergências pendentes. "
        "A concordância refere-se às avaliações originais da amostra."
    )


def render_scientific_context() -> None:
    """Mostra agregados publicados sem depender de filtros ou dados por artigo."""
    st.divider()
    with st.container(key="published_scientific_results"):
        st.header("Resultados científicos publicados", anchor=False)
        st.caption(
            "Resultados da v0.1.0 com escopo histórico. "
            "Os filtros da barra lateral afetam apenas a visão geral do recorte."
        )
        with st.container(border=True, gap="small"):
            _render_reference_partition()
        with st.container(border=True, gap="small"):
            _render_bridges()
        with st.container(border=True, gap="small"):
            _render_validation()
