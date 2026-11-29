"""Triagem exploratória de possíveis pontes usando os artefatos da Issue #09."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from research_atlas.analysis.composition import PRIMARY_CONFIG, count_table
from research_atlas.analysis.representatives import load_representative_inputs
from research_atlas.evaluation.pipeline import PROCESSED_DIR, validate_ids, validate_order

CONFIRMATION_CONFIGS = ("agglomerative_ward_k8", "kmeans_k5")
N_NEIGHBORS = 15
MIN_OTHER_AREA_SHARE = 0.40
# Corte exploratório para admitir tópicos secundários, cujos scores tendem
# a ser menores. Os scores originais permitem inspecionar outros cortes.
MIN_TOPIC_SCORE = 0.10
MIXED_CLUSTER = 7

LIMITATIONS = (
    "S1 e S2 compartilham os embeddings BGE e o estrato de coleta sampling_area.",
    "S1 confirma a discordância em outra partição, mesmo se a área dominante mudar.",
    "S2 pode captar vocabulário ou métodos comuns, inclusive em textos genéricos.",
    "S3 usa tópicos automáticos do OpenAlex. O score mede associação ao tópico, "
    "sem validação humana da integração entre campos.",
    "Os cortes e as classes são heurísticas de triagem exploratória.",
)

EVIDENCE_COLUMNS = (
    "sampling_areas",
    "partition_evidence",
    "other_neighbor_areas",
    "neighbor_evidence",
    "openalex_fields",
    "topic_evidence",
)


def _partition_evidence(articles: pd.DataFrame, config: str) -> list[dict]:
    counts = count_table(articles[config], articles["sampling_area"])
    by_cluster = {}
    for cluster, row in counts.iterrows():
        size = int(row.sum())
        dominant = row[row == row.max()].index.tolist()
        by_cluster[cluster] = {
            "size": size,
            "dominant_area": dominant[0] if len(dominant) == 1 else None,
            "dominant_share": float(row.max() / size),
        }

    evidence = []
    for cluster, area in zip(articles[config], articles["sampling_area"]):
        stats = by_cluster.get(cluster, {})
        dominant_area = stats.get("dominant_area")
        evidence.append(
            {
                "config": config,
                "cluster": int(cluster),
                **stats,
                "discordant": dominant_area is not None and dominant_area != area,
            }
        )
    return evidence


def cosine_neighbors(
    embeddings: np.ndarray, *, k: int = N_NEIGHBORS, batch_size: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Vizinhos exatos por cosseno, excluindo a própria linha.

    A busca compara cada bloco com o corpus e guarda só os k vizinhos por
    artigo. O custo das comparações é quadrático, com memória O(batch_size * n)
    para as similaridades. Empates usam a ordem de embedding_index.
    """
    vectors = np.asarray(embeddings, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] == 0:
        raise ValueError("Embeddings devem ser uma matriz com ao menos uma coluna")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Embeddings devem ter normas finitas e positivas")

    n = len(vectors)
    if k < 1 or batch_size < 1 or n < 2:
        raise ValueError("k e batch_size devem ser positivos e o corpus ter ao menos 2 artigos")
    k = min(k, n - 1)
    batch_size = min(batch_size, n - 1)
    vectors = vectors / norms[:, None]
    neighbors = np.empty((n, k), dtype=int)
    similarities = np.empty((n, k))

    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        scores = vectors[start:stop] @ vectors.T
        np.clip(scores, -1.0, 1.0, out=scores)
        rows = np.arange(stop - start)
        scores[rows, start + rows] = -np.inf
        ranked = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        neighbors[start:stop] = ranked
        similarities[start:stop] = scores[rows[:, None], ranked]

    return neighbors, similarities


def openalex_topic_evidence(topics_json: str, min_score: float) -> list[dict]:
    """Retém scores e papéis de todos os tópicos, inclusive abaixo do corte."""
    evidence = []
    for position, topic in enumerate(json.loads(topics_json)):
        field = topic.get("field") or {}
        field_id = field.get("id")
        score = topic.get("score")
        if not isinstance(score, (int, float)) or not 0 <= score <= 1:
            score = None
        evidence.append(
            {
                "role": "primary" if position == 0 else "secondary",
                "topic_id": topic.get("id"),
                "topic": topic.get("display_name"),
                "field_id": field_id,
                "field": field.get("display_name"),
                "score": score,
                "eligible": bool(field_id) and score is not None and score >= min_score,
            }
        )
    return evidence


def build_bridge_analysis(
    articles: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    min_topic_score: float = MIN_TOPIC_SCORE,
) -> dict:
    """Calcula os três sinais por artigo e ordena os candidatos para inspeção.

    S1 ou S2 habilita a candidatura. S3 distingue forte de fraca. Dentro de
    cada classe, artigos fora do cluster 7 aparecem primeiro. A matriz
    simétrica conta cada artigo uma vez por par associado a S1 ou S2, com
    sua própria área de amostragem como um dos extremos.
    """
    if not 0 <= min_topic_score <= 1:
        raise ValueError("O corte de score OpenAlex deve estar entre 0 e 1")
    validate_order(articles, len(embeddings))
    ids = validate_ids(articles["openalex_id"], len(embeddings)).to_numpy()
    areas = articles["sampling_area"].to_numpy()
    partitions = [
        _partition_evidence(articles, config)
        for config in (PRIMARY_CONFIG, *CONFIRMATION_CONFIGS)
    ]
    neighbors, similarities = cosine_neighbors(embeddings)
    pair_counts = pd.DataFrame(0, index=sorted(set(areas)), columns=sorted(set(areas)))
    pair_counts.index.name = "sampling_area"
    rows = []

    for i, (primary, *alternatives) in enumerate(zip(*partitions)):
        area = areas[i]
        confirming = [item for item in alternatives if item["discordant"]]
        s1 = primary["discordant"] and bool(confirming)

        neighbor_areas = areas[neighbors[i]]
        other_counts = dict(sorted(Counter(a for a in neighbor_areas if a != area).items()))
        other_count = sum(other_counts.values())
        neighbor_count = len(neighbors[i])
        other_share = other_count / neighbor_count
        s2 = other_share >= MIN_OTHER_AREA_SHARE

        topics = openalex_topic_evidence(articles["topics"].iloc[i], min_topic_score)
        fields = {
            topic["field_id"]: topic["field"]
            for topic in topics
            if topic["eligible"]
        }
        s3 = len(fields) >= 2

        if not (s1 or s2):
            continue

        justification = []
        connected_areas = set()
        if s1:
            configs = ", ".join(item["config"] for item in confirming)
            justification.append(f"S1: discordância em {PRIMARY_CONFIG} e {configs}.")
            connected_areas.update(item["dominant_area"] for item in [primary, *confirming])
        if s2:
            justification.append(f"S2: {other_count}/{neighbor_count} vizinhos de outras áreas.")
            connected_areas.update(other_counts)
        if s3:
            justification.append(f"S3: {len(fields)} campos OpenAlex com score ≥ {min_topic_score:g}.")

        for other_area in connected_areas:
            pair_counts.at[area, other_area] += 1
            pair_counts.at[other_area, area] += 1

        rows.append(
            {
                "openalex_id": ids[i],
                "embedding_index": i,
                "title": articles["title"].iloc[i],
                "publication_year": articles["publication_year"].iloc[i],
                "cluster": primary["cluster"],
                "in_cluster_7": primary["cluster"] == MIXED_CLUSTER,
                "sampling_area": area,
                "candidate_class": "forte" if s3 else "fraca",
                "s1": s1,
                "s2": s2,
                "s3": s3,
                "signal_count": int(s1) + int(s2) + int(s3),
                "sampling_areas": sorted({area, *connected_areas}),
                "partition_evidence": [primary, *alternatives],
                "neighbor_count": neighbor_count,
                "other_neighbor_count": other_count,
                "other_neighbor_share": other_share,
                "other_neighbor_areas": other_counts,
                "neighbor_evidence": [
                    {
                        "openalex_id": ids[index],
                        "sampling_area": areas[index],
                        "cosine_similarity": score,
                    }
                    for index, score in zip(neighbors[i], similarities[i])
                ],
                "openalex_fields": [
                    {"id": field_id, "name": name} for field_id, name in sorted(fields.items())
                ],
                "topic_evidence": topics,
                "justification": " ".join(justification),
            }
        )

    columns = [
        "openalex_id", "embedding_index", "title", "publication_year", "cluster",
        "in_cluster_7", "sampling_area", "candidate_class", "s1", "s2", "s3",
        "signal_count", "sampling_areas", "partition_evidence", "neighbor_count",
        "other_neighbor_count", "other_neighbor_share", "other_neighbor_areas",
        "neighbor_evidence", "openalex_fields", "topic_evidence", "justification",
    ]
    candidates = pd.DataFrame(rows, columns=columns).sort_values(
        ["candidate_class", "in_cluster_7", "signal_count", "other_neighbor_share",
         "embedding_index"],
        ascending=[True, True, False, False, True],
        ignore_index=True,
    )

    return {
        "candidates": candidates,
        "area_pairs": pair_counts,
        "parameters": {
            "primary_config": PRIMARY_CONFIG,
            "confirmation_configs": CONFIRMATION_CONFIGS,
            "k": N_NEIGHBORS,
            "min_other_area_share": MIN_OTHER_AREA_SHARE,
            "min_topic_score": min_topic_score,
        },
        "limitations": LIMITATIONS,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--min-topic-score", type=float, default=MIN_TOPIC_SCORE)
    parser.add_argument("--output", type=Path, help="Caminho para exportar a tabela CSV")
    args = parser.parse_args(argv)
    started = time.perf_counter()

    articles, embeddings = load_representative_inputs(args.processed_dir)
    result = build_bridge_analysis(articles, embeddings, min_topic_score=args.min_topic_score)
    candidates = result["candidates"]
    print(f"{len(candidates)} candidatos exploratórios de {len(articles)} artigos")
    print(f"Parâmetros: {result['parameters']}")
    print(candidates.groupby(["candidate_class", "in_cluster_7"]).size().to_string())
    print("\nPares de áreas de amostragem (um artigo por par, matriz simétrica):")
    print(result["area_pairs"].to_string())
    print("\nExemplos priorizados:")
    print(candidates[["openalex_id", "cluster", "candidate_class", "s1", "s2", "s3", "title"]]
          .head(10).to_string(index=False))
    for limitation in result["limitations"]:
        print(f"- {limitation}")

    if args.output is not None:
        export = candidates.copy()
        for column in EVIDENCE_COLUMNS:
            export[column] = export[column].map(lambda value: json.dumps(value, ensure_ascii=False))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        export.to_csv(args.output, index=False, encoding="utf-8-sig", mode="x")
        print(f"Tabela exportada em {args.output}")

    print(f"Tempo de execução: {time.perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
