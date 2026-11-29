"""Transformações puras e regras de comparabilidade científica para ML Experiments."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from research_atlas.dashboard.experiments_loaders import (
    BGE_HDBSCAN_EOM_METRICS,
    BGE_KMEANS_METRICS,
    EXPECTED_CONFIGURATIONS,
    TFIDF_K_SENSITIVITY,
    TFIDF_PARAMETER_SENSITIVITY,
    ExperimentsBundle,
)
from research_atlas.evaluation.pipeline import (
    BGE_REPRESENTATION,
    TFIDF_REPRESENTATION,
)

REPRESENTATIONS = (BGE_REPRESENTATION, TFIDF_REPRESENTATION)

BGE_FAMILIES = ("kmeans", "agglomerative", "eom", "leaf")
TFIDF_FAMILIES = ("kmeans", "tfidf_10k", "tfidf_20k")
ALL_FAMILIES = (*BGE_FAMILIES, "tfidf_10k", "tfidf_20k")

COMPARISON_TYPES = (
    "hyperparameter_sensitivity",
    "cross_algorithm",
    "cross_representation",
)

WARNING_LABELS = {
    "cluster_unitario": "Cluster unitário (1 artigo)",
    "cluster_dominante": "Cluster dominante (> 80% dos agrupados)",
    "cobertura_baixa": "Cobertura baixa (< 50% do corpus)",
    "intersecao_parcial": "Interseção parcial (apenas artigos agrupados)",
    "cobertura_intersecao_baixa": "Cobertura da interseção baixa (< 50% do corpus)",
    "clusters_ausentes_na_intersecao": "Clusters ausentes na interseção",
}

UNAVAILABLE_REASON_LABELS = {
    "matriz_esparsa_nao_densificada": "Indisponível (matriz esparsa não densificada)",
    "menos_de_2_clusters_na_intersecao": "Inválido (menos de 2 clusters na interseção)",
    "particao_invalida": "Indisponível (partição inválida)",
    "amostra_invalida_sem_fallback": "Indisponível (amostra inválida sem fallback)",
}

INTERNAL_METRICS_COLUMNS = [
    "config_id",
    "representation",
    "feature_space",
    "n_features",
    "algorithm",
    "family",
    "k",
    "linkage",
    "selection_method",
    "hdbscan_min_cluster_size",
    "hdbscan_min_samples",
    "clustering_distance",
    "scope",
    "n_articles",
    "n_clusters",
    "grouped_articles",
    "noise_articles",
    "n_evaluated",
    "coverage_pct",
    "noise_pct",
    "min_cluster_size",
    "max_cluster_size",
    "largest_cluster_pct_total",
    "largest_cluster_pct_grouped",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "silhouette_unavailable_reason",
    "davies_bouldin_unavailable_reason",
    "calinski_harabasz_unavailable_reason",
    "silhouette_metric",
    "davies_bouldin_geometry",
    "calinski_harabasz_geometry",
    "silhouette_sampling",
    "silhouette_sample_size",
    "silhouette_sampled",
    "sample_size_requested",
    "seed",
    "mean_membership_probability",
    "valid",
    "reasons",
    "warnings",
    "has_unit_cluster",
    "has_dominant_cluster",
    "has_low_coverage",
    "is_degenerate",
    "is_duplicate_partition",
    "identical_partner",
    "partition_signature",
    "comparability_group",
]

KMEANS_SWEEP_COLUMNS = [
    "k",
    "representation",
    "feature_space",
    "n_features",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "inertia",
    "min_cluster_size",
    "max_cluster_size",
    "largest_cluster_pct",
    "has_persisted_labels",
    "persisted_config_id",
]

TFIDF_PARAMETER_SWEEP_COLUMNS = [
    "config",
    "ngram_range",
    "max_features",
    "min_df",
    "actual_features",
    "k",
    "silhouette",
    "inertia",
    "min_cluster_size",
    "max_cluster_size",
    "largest_cluster_pct",
    "has_persisted_labels",
    "persisted_config_id",
]

SEED_STABILITY_SLICE_COLUMNS = [
    "config_id",
    "representation",
    "feature_space",
    "algorithm",
    "k",
    "stability_type",
    "n_seeds",
    "n_seed_pairs",
    "seeds",
    "ari_mean",
    "ari_std",
    "ari_min",
    "ari_max",
    "ari_range",
    "error_minus",
    "error_plus",
    "resampling_executed",
    "source_artifact",
]

CONCORDANCE_SLICE_COLUMNS = [
    "focus_config",
    "other_config",
    "focus_representation",
    "other_representation",
    "focus_algorithm",
    "other_algorithm",
    "focus_scope",
    "other_scope",
    "comparison_type",
    "comparison_scope",
    "n_articles",
    "focus_grouped_articles",
    "other_grouped_articles",
    "n_intersection",
    "intersection_coverage_pct",
    "focus_clusters_total",
    "other_clusters_total",
    "focus_clusters_intersection",
    "other_clusters_intersection",
    "focus_clusters_lost",
    "other_clusters_lost",
    "identical_partition",
    "exact_label_match",
    "valid",
    "reasons",
    "warnings",
    "ari",
    "ari_unavailable_reason",
    "ari_status_label",
]

HYPERPARAMETER_TABLE_COLUMNS = [
    "config_id",
    "representation",
    "feature_space",
    "n_features",
    "algorithm",
    "family",
    "hyperparameters_display",
    "clustering_distance",
    "scope",
    "n_articles",
    "grouped_articles",
    "noise_articles",
    "coverage_pct",
    "noise_pct",
    "n_clusters",
    "min_cluster_size",
    "max_cluster_size",
    "largest_cluster_pct_total",
    "silhouette",
    "silhouette_protocol",
    "davies_bouldin",
    "davies_bouldin_status",
    "calinski_harabasz",
    "calinski_harabasz_status",
    "is_degenerate",
    "is_duplicate_partition",
    "identical_partner",
    "warnings",
    "warnings_display",
    "comparability_group",
]


@dataclass(frozen=True)
class ExperimentsOverviewSummary:
    """Indicadores globais consolidados dos experimentos offline v1."""

    dataset_articles: int
    total_configurations: int
    bge_configurations: int
    tfidf_configurations: int
    full_scope_configurations: int
    grouped_only_configurations: int
    seed_stability_configurations: int
    partition_pairs_total: int
    partition_pairs_valid: int
    partition_pairs_invalid: int
    full_ari_matrix_size: int
    identical_partition_pairs: int
    resampling_stability_executed: bool
    run_id: str


@dataclass(frozen=True)
class InternalMetricsSlice:
    """Recorte de métricas internas isolado por representação e separado por escopo."""

    representation: str
    family: str | None
    full_partitions: pd.DataFrame
    grouped_only_partitions: pd.DataFrame
    all_partitions: pd.DataFrame
    db_ch_available: bool
    db_ch_unavailable_reason: str | None
    supplementary_eom_unavailable_reason: str | None


@dataclass(frozen=True)
class KMeansSensitivitySlice:
    """Curvas de sensibilidade a k (k=2..15) e parâmetros do vetorizador TF-IDF."""

    representation: str
    k_sweep: pd.DataFrame | None
    k_sweep_unavailable_reason: str | None
    parameter_sensitivity: pd.DataFrame | None
    parameter_sensitivity_unavailable_reason: str | None
    persisted_k_values: tuple[int, ...]


def _validate_representation(representation: str) -> str:
    if not isinstance(representation, str) or representation not in REPRESENTATIONS:
        raise ValueError(f"Representação inválida: {representation!r}")
    return representation


def _config_family(row: pd.Series) -> str:
    if row["representation"] == TFIDF_REPRESENTATION:
        return "tfidf_10k" if int(row["n_features"]) == 10000 else "tfidf_20k"
    if row["algorithm"] == "hdbscan":
        return str(row["selection_method"])
    return str(row["algorithm"])


def _validate_family(representation: str, family: str | None) -> str | None:
    if family is None:
        return None
    allowed = BGE_FAMILIES if representation == BGE_REPRESENTATION else TFIDF_FAMILIES
    if not isinstance(family, str) or family not in allowed:
        raise ValueError(
            f"Família {family!r} incompatível com a representação {representation!r}"
        )
    return family


def _split_tags(value: object) -> set[str]:
    if not isinstance(value, str) or not value.strip():
        return set()
    return {item.strip() for item in value.split(";") if item.strip()}


def _format_warnings(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        return "Nenhum"
    tags = [item.strip() for item in value.split(";") if item.strip()]
    return "; ".join(WARNING_LABELS.get(tag, tag) for tag in tags)


def _canonical_config_order(series: pd.Series) -> pd.Series:
    order_map = {cid: idx for idx, cid in enumerate(EXPECTED_CONFIGURATIONS)}
    return series.map(lambda cid: order_map.get(cid, len(order_map)))


def _identical_lookup(identical_partitions: pd.DataFrame) -> dict[str, tuple[str, str]]:
    lookup: dict[str, tuple[str, str]] = {}
    for row in identical_partitions.itertuples(index=False):
        sig = str(row.partition_signature)
        lookup[str(row.config_a)] = (str(row.config_b), sig)
        lookup[str(row.config_b)] = (str(row.config_a), sig)
    return lookup


def _eom_probability_lookup(bundle: ExperimentsBundle) -> dict[tuple[int, int], float]:
    eom = bundle.supplementary.bge_hdbscan_eom_metrics
    if eom is None:
        return {}
    return {
        (int(row.min_cluster_size), int(row.min_samples)): float(row.mean_membership_probability)
        for row in eom.itertuples(index=False)
    }


def summarize_experiments(bundle: ExperimentsBundle) -> ExperimentsOverviewSummary:
    """Resume as contagens verificadas dos artefatos de avaliação e concordância."""
    metrics = bundle.evaluation_metrics
    concordance = bundle.partition_concordance
    prov = bundle.provenance

    total_configs = len(metrics)
    bge_configs = int(metrics["representation"].eq(BGE_REPRESENTATION).sum())
    tfidf_configs = int(metrics["representation"].eq(TFIDF_REPRESENTATION).sum())
    full_configs = int(metrics["scope"].eq("full").sum())
    grouped_configs = int(metrics["scope"].eq("grouped_only").sum())
    valid_pairs = int(concordance["valid"].sum())
    invalid_pairs = int((~concordance["valid"]).sum())

    return ExperimentsOverviewSummary(
        dataset_articles=int(prov.dataset_articles),
        total_configurations=total_configs,
        bge_configurations=bge_configs,
        tfidf_configurations=tfidf_configs,
        full_scope_configurations=full_configs,
        grouped_only_configurations=grouped_configs,
        seed_stability_configurations=len(bundle.seed_stability),
        partition_pairs_total=len(concordance),
        partition_pairs_valid=valid_pairs,
        partition_pairs_invalid=invalid_pairs,
        full_ari_matrix_size=len(bundle.full_ari_matrix),
        identical_partition_pairs=len(bundle.identical_partitions),
        resampling_stability_executed=bool(prov.parameters["resampling_stability_executed"]),
        run_id=prov.run_id,
    )


def _enrich_evaluation_metrics(bundle: ExperimentsBundle) -> pd.DataFrame:
    frame = bundle.evaluation_metrics.copy()
    frame["_order"] = _canonical_config_order(frame["config_id"])
    frame = frame.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)

    frame["warnings"] = frame["warnings"].astype("string").fillna("").astype(str)
    frame["reasons"] = frame["reasons"].astype("string").fillna("").astype(str)
    frame["family"] = frame.apply(_config_family, axis=1)
    frame["largest_cluster_pct_grouped"] = (
        100.0
        * frame["max_cluster_size"].to_numpy(dtype="float64")
        / frame["grouped_articles"].to_numpy(dtype="float64")
    )

    warning_sets = frame["warnings"].map(_split_tags)
    frame["has_unit_cluster"] = warning_sets.map(lambda tags: "cluster_unitario" in tags)
    frame["has_dominant_cluster"] = warning_sets.map(lambda tags: "cluster_dominante" in tags)
    frame["has_low_coverage"] = warning_sets.map(lambda tags: "cobertura_baixa" in tags)
    frame["is_degenerate"] = frame["has_unit_cluster"] | frame["has_dominant_cluster"]

    ident_map = _identical_lookup(bundle.identical_partitions)
    frame["is_duplicate_partition"] = frame["config_id"].isin(ident_map)
    frame["identical_partner"] = frame["config_id"].map(
        lambda cid: ident_map[cid][0] if cid in ident_map else None
    )
    frame["partition_signature"] = frame["config_id"].map(
        lambda cid: ident_map[cid][1] if cid in ident_map else None
    )

    eom_probs = _eom_probability_lookup(bundle)
    probs = []
    for row in frame.itertuples(index=False):
        if row.algorithm == "hdbscan" and row.selection_method == "eom":
            key = (int(row.hdbscan_min_cluster_size), int(row.hdbscan_min_samples))
            probs.append(eom_probs.get(key, np.nan))
        else:
            probs.append(np.nan)
    frame["mean_membership_probability"] = pd.Series(probs, dtype="float64")

    return frame[INTERNAL_METRICS_COLUMNS].copy()


def slice_internal_metrics(
    bundle: ExperimentsBundle,
    *,
    representation: str = BGE_REPRESENTATION,
    family: str | None = None,
) -> InternalMetricsSlice:
    """
    Filtra métricas internas para uma única representação, separando `full` e `grouped_only`.

    Nunca combina BGE e TF-IDF no mesmo recorte de métricas internas.
    """
    rep = _validate_representation(representation)
    fam = _validate_family(rep, family)

    enriched = _enrich_evaluation_metrics(bundle)
    rep_slice = enriched.loc[enriched["representation"].eq(rep)].copy()

    if fam is not None:
        if rep == TFIDF_REPRESENTATION and fam == "kmeans":
            pass
        else:
            rep_slice = rep_slice.loc[rep_slice["family"].eq(fam)].copy()

    rep_slice = rep_slice.reset_index(drop=True)
    full_partitions = rep_slice.loc[rep_slice["scope"].eq("full")].reset_index(drop=True)
    grouped_partitions = rep_slice.loc[rep_slice["scope"].eq("grouped_only")].reset_index(drop=True)

    is_bge = rep == BGE_REPRESENTATION
    eom_unavail = bundle.supplementary.unavailable.get(BGE_HDBSCAN_EOM_METRICS) if is_bge else None

    return InternalMetricsSlice(
        representation=rep,
        family=fam,
        full_partitions=full_partitions,
        grouped_only_partitions=grouped_partitions,
        all_partitions=rep_slice,
        db_ch_available=is_bge,
        db_ch_unavailable_reason=None if is_bge else "matriz_esparsa_nao_densificada",
        supplementary_eom_unavailable_reason=eom_unavail,
    )


def slice_kmeans_sensitivity(
    bundle: ExperimentsBundle,
    *,
    representation: str = BGE_REPRESENTATION,
) -> KMeansSensitivitySlice:
    """Prepara as varreduras k=2..15 e a sensibilidade de parâmetros do TF-IDF."""
    rep = _validate_representation(representation)
    supp = bundle.supplementary
    metrics = bundle.evaluation_metrics

    if rep == BGE_REPRESENTATION:
        persisted = (
            metrics.loc[
                metrics["representation"].eq(BGE_REPRESENTATION)
                & metrics["algorithm"].eq("kmeans"),
                ["k", "config_id"],
            ]
            .set_index("k")["config_id"]
            .to_dict()
        )
        persisted_k = tuple(sorted(int(k) for k in persisted))
        raw_sweep = supp.bge_kmeans_metrics
        unavail_reason = supp.unavailable.get(BGE_KMEANS_METRICS)

        if raw_sweep is None:
            return KMeansSensitivitySlice(
                representation=rep,
                k_sweep=None,
                k_sweep_unavailable_reason=unavail_reason,
                parameter_sensitivity=None,
                parameter_sensitivity_unavailable_reason=None,
                persisted_k_values=persisted_k,
            )

        sweep = raw_sweep.sort_values("k", kind="stable").reset_index(drop=True).copy()
        sweep["representation"] = BGE_REPRESENTATION
        sweep["feature_space"] = f"{BGE_REPRESENTATION}:384d_l2"
        sweep["n_features"] = 384
        sweep["largest_cluster_pct"] = (
            100.0 * sweep["max_cluster_size"].to_numpy(dtype="float64") / float(bundle.provenance.dataset_articles)
        )
        sweep["has_persisted_labels"] = sweep["k"].isin(persisted)
        sweep["persisted_config_id"] = sweep["k"].map(lambda k: persisted.get(int(k)))

        return KMeansSensitivitySlice(
            representation=rep,
            k_sweep=sweep[KMEANS_SWEEP_COLUMNS].copy(),
            k_sweep_unavailable_reason=None,
            parameter_sensitivity=None,
            parameter_sensitivity_unavailable_reason=None,
            persisted_k_values=persisted_k,
        )

    persisted_20k = (
        metrics.loc[
            metrics["representation"].eq(TFIDF_REPRESENTATION)
            & metrics["n_features"].eq(20000),
            ["k", "config_id"],
        ]
        .set_index("k")["config_id"]
        .to_dict()
    )
    persisted_k = tuple(sorted(int(k) for k in persisted_20k))
    raw_tfidf_sweep = supp.tfidf_k_sensitivity
    sweep_unavail = supp.unavailable.get(TFIDF_K_SENSITIVITY)

    if raw_tfidf_sweep is None:
        tfidf_sweep = None
    else:
        tfidf_sweep = raw_tfidf_sweep.sort_values("k", kind="stable").reset_index(drop=True).copy()
        tfidf_sweep["representation"] = TFIDF_REPRESENTATION
        tfidf_sweep["feature_space"] = f"{TFIDF_REPRESENTATION}:20000f_sparse"
        tfidf_sweep["n_features"] = 20000
        tfidf_sweep["davies_bouldin"] = pd.Series(np.nan, index=tfidf_sweep.index, dtype="float64")
        tfidf_sweep["calinski_harabasz"] = pd.Series(np.nan, index=tfidf_sweep.index, dtype="float64")
        tfidf_sweep["has_persisted_labels"] = tfidf_sweep["k"].isin(persisted_20k)
        tfidf_sweep["persisted_config_id"] = tfidf_sweep["k"].map(
            lambda k: persisted_20k.get(int(k))
        )
        tfidf_sweep = tfidf_sweep[KMEANS_SWEEP_COLUMNS].copy()

    raw_param = supp.tfidf_parameter_sensitivity
    param_unavail = supp.unavailable.get(TFIDF_PARAMETER_SENSITIVITY)
    if raw_param is None:
        param_table = None
    else:
        param_order = {"baseline": 0, "unigramas": 1, "vocabulario_10k": 2, "min_df_5": 3}
        param_table = raw_param.copy()
        param_table["_order"] = param_table["config"].map(lambda c: param_order.get(str(c), 99))
        param_table = param_table.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)
        param_table["k"] = 8
        config_map = {
            "baseline": "tfidf_20k_k8",
            "vocabulario_10k": "tfidf_10k_k8",
        }
        param_table["persisted_config_id"] = param_table["config"].map(config_map)
        param_table["has_persisted_labels"] = param_table["persisted_config_id"].notna()
        param_table = param_table[TFIDF_PARAMETER_SWEEP_COLUMNS].copy()

    return KMeansSensitivitySlice(
        representation=rep,
        k_sweep=tfidf_sweep,
        k_sweep_unavailable_reason=sweep_unavail if tfidf_sweep is None else None,
        parameter_sensitivity=param_table,
        parameter_sensitivity_unavailable_reason=param_unavail if param_table is None else None,
        persisted_k_values=persisted_k,
    )


def slice_seed_stability(
    bundle: ExperimentsBundle,
    *,
    representation: str | None = None,
) -> pd.DataFrame:
    """
    Prepara os resultados de estabilidade entre sementes do K-Means (`seed_initialization`).

    Preserva `ari_mean`, `ari_std`, `ari_min`, `ari_max` e registra explicitamente
    que estabilidade por reamostragem não foi executada.
    """
    if representation is not None:
        _validate_representation(representation)

    frame = bundle.seed_stability.copy()
    frame["_order"] = _canonical_config_order(frame["config_id"])
    frame = frame.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)

    if representation is not None:
        frame = frame.loc[frame["representation"].eq(representation)].reset_index(drop=True)

    frame["ari_range"] = frame["ari_max"] - frame["ari_min"]
    frame["error_minus"] = frame["ari_mean"] - frame["ari_min"]
    frame["error_plus"] = frame["ari_max"] - frame["ari_mean"]
    frame["resampling_executed"] = bool(
        bundle.provenance.parameters["resampling_stability_executed"]
    )
    return frame[SEED_STABILITY_SLICE_COLUMNS].copy()


def slice_concordance_for_config(
    bundle: ExperimentsBundle,
    config_id: str,
    *,
    comparison_type: str | None = None,
    include_invalid: bool = True,
) -> pd.DataFrame:
    """
    Simetriza e filtra as 23 comparações de ARI envolvendo `config_id`.

    Garante que `focus_config == config_id` em todas as linhas retornadas e preserva
    `ari = NaN` com justificativa explícita nos pares inválidos.
    """
    if not isinstance(config_id, str) or config_id not in EXPECTED_CONFIGURATIONS:
        raise ValueError(f"Configuração desconhecida: {config_id!r}")
    if comparison_type is not None and (
        not isinstance(comparison_type, str) or comparison_type not in COMPARISON_TYPES
    ):
        raise ValueError(f"Tipo de comparação inválido: {comparison_type!r}")

    concordance = bundle.partition_concordance
    mask = concordance["config_a"].eq(config_id) | concordance["config_b"].eq(config_id)
    subset = concordance.loc[mask].copy()

    rows = []
    for row in subset.itertuples(index=False):
        is_a = row.config_a == config_id
        focus_cfg = row.config_a if is_a else row.config_b
        other_cfg = row.config_b if is_a else row.config_a
        focus_rep = row.representation_a if is_a else row.representation_b
        other_rep = row.representation_b if is_a else row.representation_a
        focus_alg = row.algorithm_a if is_a else row.algorithm_b
        other_alg = row.algorithm_b if is_a else row.algorithm_a
        focus_scope = row.scope_a if is_a else row.scope_b
        other_scope = row.scope_b if is_a else row.scope_a
        focus_grouped = int(row.n_grouped_a if is_a else row.n_grouped_b)
        other_grouped = int(row.n_grouped_b if is_a else row.n_grouped_a)
        focus_clusters_tot = int(row.n_clusters_a_total if is_a else row.n_clusters_b_total)
        other_clusters_tot = int(row.n_clusters_b_total if is_a else row.n_clusters_a_total)
        focus_clusters_int = int(
            row.n_clusters_a_intersection if is_a else row.n_clusters_b_intersection
        )
        other_clusters_int = int(
            row.n_clusters_b_intersection if is_a else row.n_clusters_a_intersection
        )

        valid = bool(row.valid)
        ari_val = float(row.ari) if valid and pd.notna(row.ari) else np.nan
        unavail_reason = (
            str(row.ari_unavailable_reason)
            if not valid and pd.notna(row.ari_unavailable_reason)
            else None
        )
        status_label = (
            f"{ari_val:.4f}"
            if valid
            else UNAVAILABLE_REASON_LABELS.get(
                unavail_reason or "", f"Inválido ({unavail_reason})"
            )
        )

        rows.append(
            {
                "focus_config": focus_cfg,
                "other_config": other_cfg,
                "focus_representation": focus_rep,
                "other_representation": other_rep,
                "focus_algorithm": focus_alg,
                "other_algorithm": other_alg,
                "focus_scope": focus_scope,
                "other_scope": other_scope,
                "comparison_type": str(row.comparison_type),
                "comparison_scope": str(row.comparison_scope),
                "n_articles": int(row.n_articles),
                "focus_grouped_articles": focus_grouped,
                "other_grouped_articles": other_grouped,
                "n_intersection": int(row.n_intersection),
                "intersection_coverage_pct": float(row.intersection_coverage_pct),
                "focus_clusters_total": focus_clusters_tot,
                "other_clusters_total": other_clusters_tot,
                "focus_clusters_intersection": focus_clusters_int,
                "other_clusters_intersection": other_clusters_int,
                "focus_clusters_lost": focus_clusters_tot - focus_clusters_int,
                "other_clusters_lost": other_clusters_tot - other_clusters_int,
                "identical_partition": bool(row.identical_partition),
                "exact_label_match": bool(row.exact_label_match),
                "valid": valid,
                "reasons": "" if pd.isna(row.reasons) else str(row.reasons),
                "warnings": "" if pd.isna(row.warnings) else str(row.warnings),
                "ari": ari_val,
                "ari_unavailable_reason": unavail_reason,
                "ari_status_label": status_label,
            }
        )

    result = pd.DataFrame(rows, columns=CONCORDANCE_SLICE_COLUMNS)
    result["_order"] = _canonical_config_order(result["other_config"])
    result = result.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)

    if comparison_type is not None:
        result = result.loc[result["comparison_type"].eq(comparison_type)].reset_index(drop=True)
    if not include_invalid:
        result = result.loc[result["valid"]].reset_index(drop=True)

    return result


def _format_hyperparameters(row: pd.Series) -> str:
    alg = str(row["algorithm"])
    if row["representation"] == TFIDF_REPRESENTATION:
        return f"k={int(row['k'])}, max_features={int(row['n_features'])}, ngram=(1, 2), min_df=3"
    if alg == "kmeans":
        return f"k={int(row['k'])}, n_init=10, seed={int(row['seed'])}"
    if alg == "agglomerative":
        return f"k={int(row['k'])}, linkage={row['linkage']}"
    return (
        f"selection={row['selection_method']}, "
        f"min_cluster_size={int(row['hdbscan_min_cluster_size'])}, "
        f"min_samples={int(row['hdbscan_min_samples'])}"
    )


def _format_silhouette_protocol(row: pd.Series) -> str:
    metric = str(row["silhouette_metric"])
    sample_size = int(row["silhouette_sample_size"])
    n_eval = int(row["n_evaluated"])
    if bool(row["silhouette_sampled"]):
        return f"{metric} · amostrada ({sample_size} de {n_eval}, seed={int(row['seed'])})"
    return f"{metric} · exata ({n_eval} de {n_eval} agrupados)"


def _format_db_ch_status(
    value: object, geometry: object, unavailable_reason: object
) -> str:
    if pd.notna(value):
        geom = str(geometry) if pd.notna(geometry) else "euclidean"
        return f"{geom} · calculada"
    reason = str(unavailable_reason) if pd.notna(unavailable_reason) else ""
    return UNAVAILABLE_REASON_LABELS.get(reason, f"Indisponível ({reason})")


def format_hyperparameter_table(
    bundle: ExperimentsBundle,
    *,
    representation: str | None = None,
    family: str | None = None,
) -> pd.DataFrame:
    """
    Formata a tabela de hiperparâmetros, condições geométricas, amostragem e avisos.
    """
    if representation is not None:
        _validate_representation(representation)
        _validate_family(representation, family)
    elif family is not None:
        if not isinstance(family, str) or family not in ALL_FAMILIES:
            raise ValueError(f"Família inválida: {family!r}")

    enriched = _enrich_evaluation_metrics(bundle)
    if representation is not None:
        enriched = enriched.loc[enriched["representation"].eq(representation)].copy()
    if family is not None:
        if representation == TFIDF_REPRESENTATION and family == "kmeans":
            pass
        elif representation is None and family == "kmeans":
            enriched = enriched.loc[enriched["algorithm"].eq("kmeans")].copy()
        else:
            enriched = enriched.loc[enriched["family"].eq(family)].copy()

    enriched = enriched.reset_index(drop=True)
    enriched["hyperparameters_display"] = enriched.apply(_format_hyperparameters, axis=1)
    enriched["silhouette_protocol"] = enriched.apply(_format_silhouette_protocol, axis=1)
    enriched["davies_bouldin_status"] = [
        _format_db_ch_status(val, geom, reason)
        for val, geom, reason in zip(
            enriched["davies_bouldin"],
            enriched["davies_bouldin_geometry"],
            enriched["davies_bouldin_unavailable_reason"],
            strict=True,
        )
    ]
    enriched["calinski_harabasz_status"] = [
        _format_db_ch_status(val, geom, reason)
        for val, geom, reason in zip(
            enriched["calinski_harabasz"],
            enriched["calinski_harabasz_geometry"],
            enriched["calinski_harabasz_unavailable_reason"],
            strict=True,
        )
    ]
    enriched["warnings_display"] = enriched["warnings"].map(_format_warnings)

    return enriched[HYPERPARAMETER_TABLE_COLUMNS].copy()
