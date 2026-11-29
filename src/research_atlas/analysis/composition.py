"""Composição dos clusters por área de amostragem e campo OpenAlex (Issue #09).

Etapa 1 da interpretação dos clusters: descreve, de forma quantitativa e
somente leitura, como os artigos de cada cluster se distribuem entre duas
dimensões que **não** devem ser confundidas:

- ``sampling_area``: estrato de coleta definido pelos termos de busca usados
  na construção do dataset. Não é uma classificação científica independente.
- ``openalex_field``: campo do tópico primário atribuído pelo OpenAlex
  (``topics[0].field``). É um metadado externo automático, não uma validação
  humana.

Os limiares de mistura são heurísticas exploratórias. Um cluster sinalizado
como misto **não** é, por isso, uma comunidade interdisciplinar: a sinalização
apenas prioriza clusters para inspeção qualitativa posterior.

Este módulo não executa clusterização, não lê embeddings e não escreve nada
em ``data/processed/``.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research_atlas.evaluation.pipeline import (
    ID_COLUMNS,
    PROCESSED_DIR,
    label_columns,
    validate_ids,
    validate_order,
    verify_sha256,
)

PRIMARY_CONFIG = "kmeans_k8"

NOISE_LABEL = -1

MIN_CLUSTER_SIZE = 50
MINORITY_MIN_SHARE = 0.10
MINORITY_MIN_ARTICLES = 10

TOP_CATEGORIES = 3

SUMMARY_COLUMNS = [
    "cluster",
    "size",
    "size_eligible",
    "dominant_category",
    "dominant_count",
    "purity",
    "entropy_norm",
    "effective_number",
    "dominant_lift",
    "minority_categories",
    "n_minority_categories",
    "mixture_signal",
    "top_categories",
]


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def extract_primary_field(topics_json: str) -> str:
    """Retorna o campo OpenAlex do tópico primário (``topics[0]``)."""
    topics = json.loads(topics_json)

    if not topics:
        raise ValueError("Artigo sem tópicos OpenAlex")

    field = topics[0].get("field")
    name = field.get("display_name") if isinstance(field, dict) else None

    if not name:
        raise ValueError("Tópico primário sem campo OpenAlex")

    return name


def load_composition_inputs(
    processed_dir: Path = PROCESSED_DIR,
) -> pd.DataFrame:
    """Alinha dataset, metadados de embeddings e rótulos dos clusters.

    Verifica os hashes SHA-256 do dataset e das atribuições contra os
    manifestos das Issues #05 e #07, a ordem de ``embedding_index``, a
    igualdade posicional de ``openalex_id`` e a coincidência de
    ``sampling_area`` entre os três artefatos. Não lê embeddings.

    Retorna uma linha por artigo com ``embedding_index``, ``openalex_id``,
    ``sampling_area``, ``openalex_field`` e uma coluna por configuração de
    rótulos de ``cluster_assignments.parquet``.
    """
    processed_dir = Path(processed_dir)
    embedding_dir = processed_dir / "embeddings/bge-small-en-v1.5-v1"
    clustering_dir = processed_dir / "clustering/v1"
    dataset_path = processed_dir / "dataset_selected.parquet"
    assignments_path = clustering_dir / "cluster_assignments.parquet"

    embedding_manifest = _read_json(embedding_dir / "manifest.json")
    clustering_manifest = _read_json(clustering_dir / "manifest.json")

    verify_sha256(dataset_path, embedding_manifest["dataset_sha256"])
    verify_sha256(
        assignments_path,
        clustering_manifest["files_sha256"]["cluster_assignments.parquet"],
    )

    if (
        clustering_manifest["embedding_sha256"]
        != embedding_manifest["embedding_file_sha256"]
    ):
        raise ValueError("Embeddings divergentes entre manifestos")

    dataset = pd.read_parquet(
        dataset_path,
        columns=[
            "openalex_id",
            "sampling_area",
            "primary_topic_id",
            "topics",
        ],
    )
    metadata = pd.read_parquet(
        embedding_dir / "metadata.parquet",
        columns=["embedding_index", "openalex_id", "sampling_area"],
    )
    assignments = pd.read_parquet(assignments_path)

    n_articles = int(embedding_manifest["article_count"])

    if int(clustering_manifest["dataset_articles"]) != n_articles:
        raise ValueError("Quantidade de artigos divergente entre manifestos")

    validate_order(metadata, n_articles)
    validate_order(assignments, n_articles)

    dataset_ids = validate_ids(dataset["openalex_id"], n_articles)
    validate_ids(metadata["openalex_id"], n_articles, dataset_ids)
    validate_ids(assignments["openalex_id"], n_articles, dataset_ids)

    dataset_areas = dataset["sampling_area"].reset_index(drop=True)

    for name, frame in (("metadados", metadata), ("atribuições", assignments)):
        if not dataset_areas.equals(frame["sampling_area"].reset_index(drop=True)):
            raise ValueError(f"sampling_area divergente em {name}")

    if dataset_areas.isna().any() or (dataset_areas == "").any():
        raise ValueError("sampling_area ausente")

    topics = dataset["topics"].map(json.loads)
    primary_ids = topics.map(lambda items: items[0]["id"] if items else None)

    if not dataset["primary_topic_id"].reset_index(drop=True).equals(
        primary_ids.reset_index(drop=True)
    ):
        raise ValueError("primary_topic_id divergente de topics[0]")

    columns = label_columns(assignments)

    frame = pd.DataFrame(
        {
            "embedding_index": assignments["embedding_index"].to_numpy(),
            "openalex_id": dataset_ids.to_numpy(),
            "sampling_area": dataset_areas.to_numpy(),
            "openalex_field": dataset["topics"]
            .map(extract_primary_field)
            .to_numpy(),
        }
    )

    for column in columns:
        frame[column] = assignments[column].to_numpy()

    return frame


def ordered_categories(values: pd.Series) -> list[str]:
    """Categorias por frequência decrescente e nome (ordem determinística)."""
    counts = values.value_counts()
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))

    return [name for name, _ in ordered]


def count_table(
    labels: pd.Series,
    categories: pd.Series,
    *,
    category_order: list[str] | None = None,
    noise_label: int | None = NOISE_LABEL,
) -> pd.DataFrame:
    """Contagem de artigos por cluster (linhas) e categoria (colunas).

    Artigos com ``noise_label`` são excluídos; qualquer outro rótulo deve ser
    não negativo.
    """
    labels = pd.Series(labels).reset_index(drop=True)
    categories = pd.Series(categories).reset_index(drop=True)

    if len(labels) != len(categories):
        raise ValueError("Rótulos e categorias com tamanhos diferentes")

    if labels.isna().any() or categories.isna().any():
        raise ValueError("Valores ausentes em rótulos ou categorias")

    if not pd.api.types.is_integer_dtype(labels):
        raise ValueError("Rótulos de cluster devem ser inteiros")

    order = (
        list(category_order)
        if category_order is not None
        else ordered_categories(categories)
    )

    unknown = set(categories.unique()) - set(order)

    if unknown:
        raise ValueError(f"Categorias fora da ordem informada: {sorted(unknown)}")

    mask = (
        labels != noise_label
        if noise_label is not None
        else pd.Series(True, index=labels.index)
    )

    if (labels[mask] < 0).any():
        raise ValueError("Rótulos negativos além do rótulo de ruído")

    counts = pd.crosstab(labels[mask], categories[mask])
    counts = counts.reindex(columns=order, fill_value=0).astype(int)
    counts.index.name = "cluster"
    counts.columns.name = None

    return counts.sort_index()


def proportion_table(counts: pd.DataFrame) -> pd.DataFrame:
    """Proporção de cada categoria dentro de cada cluster."""
    totals = counts.sum(axis=1)

    if (totals <= 0).any():
        raise ValueError("Cluster sem artigos")

    return counts.div(totals, axis=0)


def normalized_entropy(counts: np.ndarray, n_categories: int) -> float:
    """Entropia de Shannon normalizada por ``ln(n_categories)`` (0 a 1)."""
    if n_categories < 2:
        raise ValueError("A entropia normalizada exige ao menos 2 categorias")

    counts = np.asarray(counts, dtype=float)
    total = counts.sum()

    if total <= 0:
        raise ValueError("Contagens vazias")

    proportions = counts[counts > 0] / total
    entropy = -float(np.sum(proportions * np.log(proportions)))

    return min(max(entropy / math.log(n_categories), 0.0), 1.0)


def effective_number(counts: np.ndarray) -> float:
    """Número efetivo de categorias, ``1 / sum(p^2)`` (inverso de Simpson)."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()

    if total <= 0:
        raise ValueError("Contagens vazias")

    return float(1.0 / np.sum((counts / total) ** 2))


def lift_table(
    counts: pd.DataFrame,
    reference_counts: pd.Series,
) -> pd.DataFrame:
    """Lift: proporção da categoria no cluster / proporção no corpus.

    Valores acima de 1 indicam sobrerrepresentação em relação à distribuição
    de referência; não indicam, por si só, relevância científica.
    """
    reference = reference_counts.reindex(counts.columns)

    if reference.isna().any() or (reference <= 0).any():
        raise ValueError("Categoria sem ocorrência na distribuição de referência")

    reference_share = reference / reference.sum()

    return proportion_table(counts).div(reference_share, axis=1)


def summarize_composition(
    counts: pd.DataFrame,
    reference_counts: pd.Series,
    *,
    min_cluster_size: int = MIN_CLUSTER_SIZE,
    minority_min_share: float = MINORITY_MIN_SHARE,
    minority_min_articles: int = MINORITY_MIN_ARTICLES,
    top_categories: int = TOP_CATEGORIES,
) -> pd.DataFrame:
    """Resume cada cluster em uma linha.

    - ``dominant_category``: categoria mais frequente (empates resolvidos pela
      ordem das colunas).
    - ``purity``: proporção da categoria dominante.
    - ``entropy_norm``: entropia normalizada pelo total de categorias do corpus.
    - ``effective_number``: ``1 / sum(p^2)``.
    - ``minority_categories``: categorias não dominantes com pelo menos
      ``minority_min_share`` do cluster **e** ``minority_min_articles``
      artigos (heurística exploratória).
    - ``mixture_signal``: existe ao menos uma categoria minoritária relevante.
      Não implica interdisciplinaridade.
    - ``size_eligible``: cluster com ao menos ``min_cluster_size`` artigos
      (critério exploratório, não requisito).
    """
    n_categories = counts.shape[1]
    proportions = proportion_table(counts)
    lifts = lift_table(counts, reference_counts)
    rows = []

    for cluster, row in counts.iterrows():
        values = row.to_numpy()
        size = int(values.sum())
        dominant_position = int(np.argmax(values))
        dominant = counts.columns[dominant_position]
        shares = proportions.loc[cluster]

        minorities = [
            f"{name} ({int(row[name])}; {shares[name]:.1%})"
            for name in counts.columns
            if name != dominant
            and row[name] >= minority_min_articles
            and shares[name] >= minority_min_share
        ]

        ranking = sorted(
            counts.columns,
            key=lambda name: (-int(row[name]), counts.columns.get_loc(name)),
        )[:top_categories]
        top = "; ".join(
            f"{name} ({int(row[name])}; {shares[name]:.1%})"
            for name in ranking
            if row[name] > 0
        )

        rows.append(
            {
                "cluster": int(cluster),
                "size": size,
                "size_eligible": size >= min_cluster_size,
                "dominant_category": dominant,
                "dominant_count": int(values[dominant_position]),
                "purity": float(values[dominant_position] / size),
                "entropy_norm": normalized_entropy(values, n_categories),
                "effective_number": effective_number(values),
                "dominant_lift": float(lifts.loc[cluster, dominant]),
                "minority_categories": "; ".join(minorities),
                "n_minority_categories": len(minorities),
                "mixture_signal": bool(minorities),
                "top_categories": top,
            }
        )

    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def global_summary(summary: pd.DataFrame, n_articles: int) -> dict:
    """Indicadores globais ponderados pelo tamanho dos clusters."""
    clustered = int(summary["size"].sum())
    weights = summary["size"] / clustered

    return {
        "n_articles": int(n_articles),
        "n_clustered": clustered,
        "n_noise": int(n_articles) - clustered,
        "n_clusters": int(len(summary)),
        "weighted_purity": float((summary["purity"] * weights).sum()),
        "weighted_entropy_norm": float(
            (summary["entropy_norm"] * weights).sum()
        ),
        "n_mixture_signal": int(summary["mixture_signal"].sum()),
    }


def build_cluster_composition(
    frame: pd.DataFrame,
    config_id: str = PRIMARY_CONFIG,
    *,
    noise_label: int | None = NOISE_LABEL,
    min_cluster_size: int = MIN_CLUSTER_SIZE,
    minority_min_share: float = MINORITY_MIN_SHARE,
    minority_min_articles: int = MINORITY_MIN_ARTICLES,
) -> dict:
    """Calcula as tabelas de composição de uma configuração de clusters.

    O lift usa como referência a distribuição de **todos** os artigos do
    corpus (incluindo ruído, quando houver).
    """
    if config_id not in frame.columns:
        raise ValueError(f"Configuração inexistente: {config_id}")

    if config_id in ID_COLUMNS or config_id in ("openalex_field",):
        raise ValueError(f"Coluna não é uma configuração de rótulos: {config_id}")

    labels = frame[config_id]
    results: dict = {"config_id": config_id}

    for dimension, column in (
        ("area", "sampling_area"),
        ("field", "openalex_field"),
    ):
        order = ordered_categories(frame[column])
        reference = frame[column].value_counts().reindex(order)
        counts = count_table(
            labels,
            frame[column],
            category_order=order,
            noise_label=noise_label,
        )
        summary = summarize_composition(
            counts,
            reference,
            min_cluster_size=min_cluster_size,
            minority_min_share=minority_min_share,
            minority_min_articles=minority_min_articles,
        )

        results[f"counts_{dimension}"] = counts
        results[f"proportions_{dimension}"] = proportion_table(counts)
        results[f"lift_{dimension}"] = lift_table(counts, reference)
        results[f"summary_{dimension}"] = summary
        results[f"reference_{dimension}"] = reference

    results["global"] = global_summary(results["summary_area"], len(frame))
    results["area_by_field"] = pd.crosstab(
        frame["openalex_field"], frame["sampling_area"]
    ).reindex(
        index=ordered_categories(frame["openalex_field"]),
        columns=ordered_categories(frame["sampling_area"]),
        fill_value=0,
    )

    return results


def format_summary_table(
    summary: pd.DataFrame,
    *,
    include_mixture: bool = True,
) -> str:
    """Tabela textual de tamanho, categoria dominante, pureza e entropia.

    ``include_mixture=False`` omite o sinal de mistura, que só é definido
    para ``sampling_area`` (com 26 campos OpenAlex quase todo cluster teria
    alguma minoria acima dos limiares, o que o tornaria pouco informativo).
    """
    table = pd.DataFrame(
        {
            "cluster": summary["cluster"],
            "n": summary["size"],
            "n>=50": summary["size_eligible"].map({True: "sim", False: "nao"}),
            "dominante": summary["dominant_category"],
            "pureza": summary["purity"].map("{:.1%}".format),
            "entropia": summary["entropy_norm"].map("{:.3f}".format),
            "n_efetivo": summary["effective_number"].map("{:.2f}".format),
            "lift_dom": summary["dominant_lift"].map("{:.2f}".format),
        }
    )

    if include_mixture:
        table["mistura"] = summary["mixture_signal"].map(
            {True: "sinal", False: "-"}
        )

    return table.to_string(index=False)


def format_report(results: dict) -> str:
    """Relatório textual (stdout) da composição de uma configuração."""
    glob = results["global"]
    lines = [
        f"=== Composição dos clusters: {results['config_id']} ===",
        (
            f"Artigos: {glob['n_articles']} | agrupados: {glob['n_clustered']}"
            f" | ruído: {glob['n_noise']} | clusters: {glob['n_clusters']}"
        ),
        (
            f"Pureza ponderada: {glob['weighted_purity']:.1%}"
            f" | entropia normalizada ponderada: "
            f"{glob['weighted_entropy_norm']:.3f}"
            f" | clusters com sinal de mistura: {glob['n_mixture_signal']}"
        ),
        "",
        "-- Área de amostragem (estrato de coleta, não classificação independente)",
        format_summary_table(results["summary_area"]),
        "",
        "Contagens (cluster x área de amostragem):",
        results["counts_area"].to_string(),
        "",
        "Minorias relevantes (>=10% e >=10 artigos; sinal exploratório):",
    ]

    summary = results["summary_area"]
    mixed = summary[summary["mixture_signal"]]

    if mixed.empty:
        lines.append("  nenhuma")

    for _, row in mixed.iterrows():
        lines.append(
            f"  cluster {row['cluster']} ({row['dominant_category']}, "
            f"{row['size']} artigos): {row['minority_categories']}"
        )

    field_summary = results["summary_field"]
    lines += [
        "",
        "-- Campo OpenAlex do tópico primário (metadado automático externo)",
        format_summary_table(field_summary, include_mixture=False),
        "",
        "Campos principais por cluster:",
    ]

    for _, row in field_summary.iterrows():
        lines.append(f"  cluster {row['cluster']}: {row['top_categories']}")

    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Composição de clusters por área e campo OpenAlex."
    )
    parser.add_argument("--config", default=PRIMARY_CONFIG)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    started = time.perf_counter()

    frame = load_composition_inputs(args.processed_dir)
    results = build_cluster_composition(frame, args.config)

    print(format_report(results))
    print(f"\nTempo de execução: {time.perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
