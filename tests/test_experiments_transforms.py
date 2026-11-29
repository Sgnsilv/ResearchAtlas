"""Testes das transformações puras e regras de comparabilidade de ML Experiments."""

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from research_atlas.dashboard.experiments_loaders import (
    BGE_HDBSCAN_EOM_METRICS,
    BGE_KMEANS_METRICS,
    EXPECTED_BGE_CONFIG_COUNT,
    EXPECTED_CONCORDANCE_PAIRS,
    EXPECTED_CONFIG_COUNT,
    EXPECTED_CONFIGURATIONS,
    EXPECTED_FULL_SCOPE_COUNT,
    EXPECTED_GROUPED_SCOPE_COUNT,
    EXPECTED_IDENTICAL_PAIRS,
    EXPECTED_INVALID_CONCORDANCE_PAIRS,
    EXPECTED_SEED_STABILITY_COUNT,
    EXPECTED_TFIDF_CONFIG_COUNT,
    EXPECTED_VALID_CONCORDANCE_PAIRS,
    TFIDF_K_SENSITIVITY,
    TFIDF_PARAMETER_SENSITIVITY,
    ExperimentsBundle,
    ExperimentsLoader,
)
from research_atlas.dashboard.experiments_transforms import (
    CONCORDANCE_SLICE_COLUMNS,
    HYPERPARAMETER_TABLE_COLUMNS,
    INTERNAL_METRICS_COLUMNS,
    KMEANS_SWEEP_COLUMNS,
    SEED_STABILITY_SLICE_COLUMNS,
    TFIDF_PARAMETER_SWEEP_COLUMNS,
    format_hyperparameter_table,
    slice_concordance_for_config,
    slice_internal_metrics,
    slice_kmeans_sensitivity,
    slice_seed_stability,
    summarize_experiments,
)
from research_atlas.evaluation.pipeline import (
    BGE_REPRESENTATION,
    TFIDF_REPRESENTATION,
)


@pytest.fixture(scope="module")
def real_bundle() -> ExperimentsBundle:
    return ExperimentsLoader().load_experiments_bundle()


def _clone_bundle(
    bundle: ExperimentsBundle,
    *,
    shuffle_rows: bool = False,
    missing_supplementary: tuple[str, ...] = (),
) -> ExperimentsBundle:
    eval_df = bundle.evaluation_metrics.copy(deep=True)
    seed_df = bundle.seed_stability.copy(deep=True)
    conc_df = bundle.partition_concordance.copy(deep=True)
    ident_df = bundle.identical_partitions.copy(deep=True)
    ari_df = bundle.full_ari_matrix.copy(deep=True)

    supp = bundle.supplementary
    bge_km = supp.bge_kmeans_metrics.copy(deep=True) if supp.bge_kmeans_metrics is not None else None
    bge_eom = supp.bge_hdbscan_eom_metrics.copy(deep=True) if supp.bge_hdbscan_eom_metrics is not None else None
    tfidf_k = supp.tfidf_k_sensitivity.copy(deep=True) if supp.tfidf_k_sensitivity is not None else None
    tfidf_p = (
        supp.tfidf_parameter_sensitivity.copy(deep=True)
        if supp.tfidf_parameter_sensitivity is not None
        else None
    )

    if shuffle_rows:
        eval_df = eval_df.iloc[::-1].reset_index(drop=True)
        seed_df = seed_df.iloc[::-1].reset_index(drop=True)
        conc_df = conc_df.iloc[::-1].reset_index(drop=True)
        ident_df = ident_df.iloc[::-1].reset_index(drop=True)
        if bge_km is not None:
            bge_km = bge_km.iloc[::-1].reset_index(drop=True)
        if tfidf_k is not None:
            tfidf_k = tfidf_k.iloc[::-1].reset_index(drop=True)
        if tfidf_p is not None:
            tfidf_p = tfidf_p.iloc[::-1].reset_index(drop=True)

    unavail = dict(supp.unavailable)
    if BGE_KMEANS_METRICS in missing_supplementary:
        bge_km = None
        unavail[BGE_KMEANS_METRICS] = f"{BGE_KMEANS_METRICS}: Arquivo ausente"
    if BGE_HDBSCAN_EOM_METRICS in missing_supplementary:
        bge_eom = None
        unavail[BGE_HDBSCAN_EOM_METRICS] = f"{BGE_HDBSCAN_EOM_METRICS}: Arquivo ausente"
    if TFIDF_K_SENSITIVITY in missing_supplementary:
        tfidf_k = None
        unavail[TFIDF_K_SENSITIVITY] = f"{TFIDF_K_SENSITIVITY}: Arquivo ausente"
    if TFIDF_PARAMETER_SENSITIVITY in missing_supplementary:
        tfidf_p = None
        unavail[TFIDF_PARAMETER_SENSITIVITY] = f"{TFIDF_PARAMETER_SENSITIVITY}: Arquivo ausente"

    new_supp = replace(
        supp,
        bge_kmeans_metrics=bge_km,
        bge_hdbscan_eom_metrics=bge_eom,
        tfidf_k_sensitivity=tfidf_k,
        tfidf_parameter_sensitivity=tfidf_p,
        unavailable=MappingProxyType(unavail),
    )
    return ExperimentsBundle(
        evaluation_metrics=eval_df,
        seed_stability=seed_df,
        partition_concordance=conc_df,
        full_ari_matrix=ari_df,
        identical_partitions=ident_df,
        provenance=bundle.provenance,
        supplementary=new_supp,
    )


def test_summarize_experiments_confirms_exact_global_counts(real_bundle):
    summary = summarize_experiments(real_bundle)
    assert summary.dataset_articles == 5000
    assert summary.total_configurations == EXPECTED_CONFIG_COUNT == 24
    assert summary.bge_configurations == EXPECTED_BGE_CONFIG_COUNT == 18
    assert summary.tfidf_configurations == EXPECTED_TFIDF_CONFIG_COUNT == 6
    assert summary.full_scope_configurations == EXPECTED_FULL_SCOPE_COUNT == 13
    assert summary.grouped_only_configurations == EXPECTED_GROUPED_SCOPE_COUNT == 11
    assert summary.seed_stability_configurations == EXPECTED_SEED_STABILITY_COUNT == 7
    assert summary.partition_pairs_total == EXPECTED_CONCORDANCE_PAIRS == 276
    assert summary.partition_pairs_valid == EXPECTED_VALID_CONCORDANCE_PAIRS == 249
    assert summary.partition_pairs_invalid == EXPECTED_INVALID_CONCORDANCE_PAIRS == 27
    assert summary.full_ari_matrix_size == 13
    assert summary.identical_partition_pairs == EXPECTED_IDENTICAL_PAIRS == 2
    assert summary.resampling_stability_executed is False
    assert len(summary.run_id) == 64


def test_slice_internal_metrics_bge_separates_full_and_grouped_and_flags_diagnostics(real_bundle):
    result = slice_internal_metrics(real_bundle, representation=BGE_REPRESENTATION)

    assert result.representation == BGE_REPRESENTATION
    assert result.family is None
    assert result.db_ch_available is True
    assert result.db_ch_unavailable_reason is None
    assert result.supplementary_eom_unavailable_reason is None
    assert list(result.all_partitions.columns) == INTERNAL_METRICS_COLUMNS

    assert len(result.all_partitions) == 18
    assert (result.all_partitions["representation"] == BGE_REPRESENTATION).all()
    assert len(result.full_partitions) == 7
    assert len(result.grouped_only_partitions) == 11

    assert (result.full_partitions["scope"] == "full").all()
    assert (result.full_partitions["grouped_articles"] == 5000).all()
    assert (result.full_partitions["noise_articles"] == 0).all()
    assert (result.full_partitions["coverage_pct"] == 100.0).all()
    assert (result.full_partitions["silhouette_sampled"]).all()
    assert (result.full_partitions["silhouette_sample_size"] == 2000).all()

    assert (result.grouped_only_partitions["scope"] == "grouped_only").all()
    assert (result.grouped_only_partitions["noise_articles"] > 0).all()
    assert (
        result.grouped_only_partitions["grouped_articles"]
        + result.grouped_only_partitions["noise_articles"]
        == 5000
    ).all()
    assert (
        result.grouped_only_partitions["n_evaluated"]
        == result.grouped_only_partitions["grouped_articles"]
    ).all()

    sampled_hdbscan = result.grouped_only_partitions.loc[
        result.grouped_only_partitions["silhouette_sampled"]
    ]
    exact_hdbscan = result.grouped_only_partitions.loc[
        ~result.grouped_only_partitions["silhouette_sampled"]
    ]
    assert sampled_hdbscan["config_id"].tolist() == [
        "hdbscan_eom_mcs20_ms5",
        "hdbscan_eom_mcs30_ms5",
    ]
    assert (sampled_hdbscan["silhouette_sample_size"] == 2000).all()
    assert len(exact_hdbscan) == 9
    assert (exact_hdbscan["silhouette_sampling"] == "full").all()
    assert (
        exact_hdbscan["silhouette_sample_size"] == exact_hdbscan["grouped_articles"]
    ).all()

    indexed = result.all_partitions.set_index("config_id")
    avg_row = indexed.loc["agglomerative_average_k8"]
    assert bool(avg_row["has_unit_cluster"]) is True
    assert bool(avg_row["has_dominant_cluster"]) is True
    assert bool(avg_row["is_degenerate"]) is True
    assert avg_row["largest_cluster_pct_total"] == pytest.approx(99.66)

    degenerate_ids = result.all_partitions.loc[
        result.all_partitions["is_degenerate"], "config_id"
    ].tolist()
    assert degenerate_ids == [
        "agglomerative_average_k8",
        "hdbscan_eom_mcs20_ms5",
        "hdbscan_eom_mcs30_ms5",
    ]

    low_cov_ids = result.all_partitions.loc[
        result.all_partitions["has_low_coverage"], "config_id"
    ].tolist()
    assert len(low_cov_ids) == 9
    assert "hdbscan_eom_mcs20_ms5" not in low_cov_ids
    assert "hdbscan_eom_mcs30_ms5" not in low_cov_ids

    dup_rows = result.all_partitions.loc[result.all_partitions["is_duplicate_partition"]]
    assert dup_rows["config_id"].tolist() == [
        "hdbscan_eom_mcs20_ms5",
        "hdbscan_eom_mcs30_ms5",
        "hdbscan_eom_mcs50_ms10",
        "hdbscan_eom_mcs100_ms10",
    ]
    assert indexed.at["hdbscan_eom_mcs20_ms5", "identical_partner"] == "hdbscan_eom_mcs30_ms5"
    assert indexed.at["hdbscan_eom_mcs30_ms5", "identical_partner"] == "hdbscan_eom_mcs20_ms5"
    assert indexed.at["hdbscan_eom_mcs50_ms10", "identical_partner"] == "hdbscan_eom_mcs100_ms10"
    assert indexed.at["hdbscan_eom_mcs100_ms10", "identical_partner"] == "hdbscan_eom_mcs50_ms10"
    assert len(indexed.at["hdbscan_eom_mcs20_ms5", "partition_signature"]) == 64

    eom_rows = result.grouped_only_partitions.loc[
        result.grouped_only_partitions["family"].eq("eom")
    ]
    leaf_rows = result.grouped_only_partitions.loc[
        result.grouped_only_partitions["family"].eq("leaf")
    ]
    assert eom_rows["mean_membership_probability"].notna().all()
    assert leaf_rows["mean_membership_probability"].isna().all()


@pytest.mark.parametrize("family, expected_full, expected_grouped", [
    ("kmeans", 4, 0),
    ("agglomerative", 3, 0),
    ("eom", 0, 9),
    ("leaf", 0, 2),
])
def test_slice_internal_metrics_bge_filters_by_family(
    real_bundle, family, expected_full, expected_grouped
):
    result = slice_internal_metrics(
        real_bundle, representation=BGE_REPRESENTATION, family=family
    )
    assert result.family == family
    assert len(result.full_partitions) == expected_full
    assert len(result.grouped_only_partitions) == expected_grouped
    assert (result.all_partitions["family"] == family).all()


@pytest.mark.parametrize("family, expected_count", [
    (None, 6),
    ("kmeans", 6),
    ("tfidf_10k", 3),
    ("tfidf_20k", 3),
])
def test_slice_internal_metrics_tfidf_preserves_missing_db_ch_and_reasons(
    real_bundle, family, expected_count
):
    result = slice_internal_metrics(
        real_bundle, representation=TFIDF_REPRESENTATION, family=family
    )
    assert result.representation == TFIDF_REPRESENTATION
    assert result.db_ch_available is False
    assert result.db_ch_unavailable_reason == "matriz_esparsa_nao_densificada"
    assert len(result.full_partitions) == expected_count
    assert result.grouped_only_partitions.empty

    df = result.full_partitions
    assert (df["representation"] == TFIDF_REPRESENTATION).all()
    assert df["silhouette"].notna().all()
    assert df["davies_bouldin"].isna().all()
    assert df["calinski_harabasz"].isna().all()
    assert (df["davies_bouldin_unavailable_reason"] == "matriz_esparsa_nao_densificada").all()
    assert (df["calinski_harabasz_unavailable_reason"] == "matriz_esparsa_nao_densificada").all()


@pytest.mark.parametrize("representation, family", [
    ("unknown_rep", None),
    (BGE_REPRESENTATION, "tfidf_10k"),
    (TFIDF_REPRESENTATION, "eom"),
    (TFIDF_REPRESENTATION, "agglomerative"),
])
def test_slice_internal_metrics_rejects_invalid_representation_or_family(
    real_bundle, representation, family
):
    with pytest.raises(ValueError):
        slice_internal_metrics(real_bundle, representation=representation, family=family)


def test_slice_kmeans_sensitivity_bge_and_tfidf(real_bundle):
    bge = slice_kmeans_sensitivity(real_bundle, representation=BGE_REPRESENTATION)
    assert bge.representation == BGE_REPRESENTATION
    assert bge.persisted_k_values == (5, 7, 8, 9)
    assert bge.k_sweep_unavailable_reason is None
    assert bge.parameter_sensitivity is None
    assert list(bge.k_sweep.columns) == KMEANS_SWEEP_COLUMNS
    assert bge.k_sweep["k"].tolist() == list(range(2, 16))
    assert bge.k_sweep.loc[bge.k_sweep["has_persisted_labels"], "k"].tolist() == [5, 7, 8, 9]
    assert bge.k_sweep.loc[bge.k_sweep["has_persisted_labels"], "persisted_config_id"].tolist() == [
        "kmeans_k5",
        "kmeans_k7",
        "kmeans_k8",
        "kmeans_k9",
    ]
    assert bge.k_sweep["davies_bouldin"].notna().all()
    assert bge.k_sweep["calinski_harabasz"].notna().all()
    assert bge.k_sweep["inertia"].is_monotonic_decreasing

    tfidf = slice_kmeans_sensitivity(real_bundle, representation=TFIDF_REPRESENTATION)
    assert tfidf.representation == TFIDF_REPRESENTATION
    assert tfidf.persisted_k_values == (5, 8, 13)
    assert tfidf.k_sweep_unavailable_reason is None
    assert tfidf.parameter_sensitivity_unavailable_reason is None
    assert list(tfidf.k_sweep.columns) == KMEANS_SWEEP_COLUMNS
    assert tfidf.k_sweep["k"].tolist() == list(range(2, 16))
    assert tfidf.k_sweep["davies_bouldin"].isna().all()
    assert tfidf.k_sweep["calinski_harabasz"].isna().all()
    assert tfidf.k_sweep.loc[tfidf.k_sweep["has_persisted_labels"], "persisted_config_id"].tolist() == [
        "tfidf_20k_k5",
        "tfidf_20k_k8",
        "tfidf_20k_k13",
    ]

    param = tfidf.parameter_sensitivity
    assert list(param.columns) == TFIDF_PARAMETER_SWEEP_COLUMNS
    assert param["config"].tolist() == ["baseline", "unigramas", "vocabulario_10k", "min_df_5"]
    assert (param["k"] == 8).all()
    assert param.loc[param["has_persisted_labels"], "persisted_config_id"].tolist() == [
        "tfidf_20k_k8",
        "tfidf_10k_k8",
    ]


def test_missing_supplementary_artifacts_are_surfaced_without_breaking_slices(real_bundle):
    degraded = _clone_bundle(
        real_bundle,
        missing_supplementary=(
            BGE_KMEANS_METRICS,
            BGE_HDBSCAN_EOM_METRICS,
            TFIDF_K_SENSITIVITY,
            TFIDF_PARAMETER_SENSITIVITY,
        ),
    )

    bge_internal = slice_internal_metrics(degraded, representation=BGE_REPRESENTATION, family="eom")
    assert len(bge_internal.grouped_only_partitions) == 9
    assert bge_internal.grouped_only_partitions["mean_membership_probability"].isna().all()
    assert "Arquivo ausente" in bge_internal.supplementary_eom_unavailable_reason

    bge_sweep = slice_kmeans_sensitivity(degraded, representation=BGE_REPRESENTATION)
    assert bge_sweep.k_sweep is None
    assert "Arquivo ausente" in bge_sweep.k_sweep_unavailable_reason
    assert bge_sweep.persisted_k_values == (5, 7, 8, 9)

    tfidf_sweep = slice_kmeans_sensitivity(degraded, representation=TFIDF_REPRESENTATION)
    assert tfidf_sweep.k_sweep is None
    assert tfidf_sweep.parameter_sensitivity is None
    assert "Arquivo ausente" in tfidf_sweep.k_sweep_unavailable_reason
    assert "Arquivo ausente" in tfidf_sweep.parameter_sensitivity_unavailable_reason


def test_slice_seed_stability_preserves_protocol_and_bounds(real_bundle):
    all_stab = slice_seed_stability(real_bundle)
    assert list(all_stab.columns) == SEED_STABILITY_SLICE_COLUMNS
    assert len(all_stab) == 7
    assert (all_stab["stability_type"] == "seed_initialization").all()
    assert (all_stab["n_seeds"] == 5).all()
    assert (all_stab["n_seed_pairs"] == 10).all()
    assert (~all_stab["resampling_executed"]).all()
    np.testing.assert_allclose(
        all_stab["ari_min"] + all_stab["error_minus"],
        all_stab["ari_mean"],
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        all_stab["ari_mean"] + all_stab["error_plus"],
        all_stab["ari_max"],
        rtol=0.0,
        atol=1e-15,
    )

    bge_stab = slice_seed_stability(real_bundle, representation=BGE_REPRESENTATION)
    assert bge_stab["config_id"].tolist() == ["kmeans_k5", "kmeans_k7", "kmeans_k8", "kmeans_k9"]

    tfidf_stab = slice_seed_stability(real_bundle, representation=TFIDF_REPRESENTATION)
    assert tfidf_stab["config_id"].tolist() == ["tfidf_10k_k5", "tfidf_10k_k8", "tfidf_10k_k13"]


def test_slice_concordance_for_config_symmetrizes_and_preserves_invalid_pairs(real_bundle):
    for config_id in EXPECTED_CONFIGURATIONS:
        concordance = slice_concordance_for_config(real_bundle, config_id)
        assert list(concordance.columns) == CONCORDANCE_SLICE_COLUMNS
        assert len(concordance) == 23
        assert (concordance["focus_config"] == config_id).all()
        assert config_id not in set(concordance["other_config"])
        assert concordance["other_config"].is_unique

    km8 = slice_concordance_for_config(real_bundle, "kmeans_k8")
    km8_indexed = km8.set_index("other_config")
    assert km8_indexed.at["kmeans_k5", "ari"] == pytest.approx(0.7178674285826437)
    assert km8_indexed.at["kmeans_k5", "comparison_type"] == "hyperparameter_sensitivity"
    assert km8_indexed.at["kmeans_k5", "comparison_scope"] == "full"
    assert km8_indexed.at["agglomerative_ward_k8", "ari"] == pytest.approx(0.7139315049882077)
    assert km8_indexed.at["agglomerative_ward_k8", "comparison_type"] == "cross_algorithm"
    assert km8_indexed.at["tfidf_10k_k8", "ari"] == pytest.approx(0.4419885667709459)
    assert km8_indexed.at["tfidf_10k_k8", "comparison_type"] == "cross_representation"

    hdb_row = km8_indexed.loc["hdbscan_eom_mcs50_ms10"]
    assert hdb_row["comparison_scope"] == "grouped_intersection"
    assert hdb_row["focus_grouped_articles"] == 5000
    assert hdb_row["other_grouped_articles"] == 1298
    assert hdb_row["n_intersection"] == 1298
    assert hdb_row["intersection_coverage_pct"] == pytest.approx(25.96)
    assert hdb_row["focus_clusters_total"] == 8
    assert hdb_row["focus_clusters_intersection"] == 7
    assert hdb_row["focus_clusters_lost"] == 1

    # Verifica simetria exata invertendo focus e other
    reverse = slice_concordance_for_config(real_bundle, "hdbscan_eom_mcs50_ms10").set_index(
        "other_config"
    ).loc["kmeans_k8"]
    assert reverse["ari"] == pytest.approx(hdb_row["ari"])
    assert reverse["focus_grouped_articles"] == 1298
    assert reverse["other_grouped_articles"] == 5000
    assert reverse["focus_clusters_total"] == 3
    assert reverse["other_clusters_total"] == 8
    assert reverse["other_clusters_lost"] == 1

    # Verifica os pares inválidos de agglomerative_average_k8 (11 pares com HDBSCAN)
    avg_all = slice_concordance_for_config(real_bundle, "agglomerative_average_k8")
    avg_invalid = avg_all.loc[~avg_all["valid"]]
    assert len(avg_invalid) == 11
    assert avg_invalid["ari"].isna().all()
    assert not (avg_invalid["ari"].fillna(-1.0) == 0.0).any()
    assert (avg_invalid["ari_unavailable_reason"] == "menos_de_2_clusters_na_intersecao").all()
    assert (avg_invalid["focus_clusters_intersection"] == 1).all()
    assert (avg_invalid["focus_clusters_lost"] == 7).all()
    assert (
        avg_invalid["ari_status_label"] == "Inválido (menos de 2 clusters na interseção)"
    ).all()

    avg_valid_only = slice_concordance_for_config(
        real_bundle, "agglomerative_average_k8", include_invalid=False
    )
    assert len(avg_valid_only) == 12
    assert avg_valid_only["valid"].all()

    cross_rep = slice_concordance_for_config(
        real_bundle, "kmeans_k8", comparison_type="cross_representation"
    )
    assert len(cross_rep) == 6
    assert (cross_rep["other_representation"] == TFIDF_REPRESENTATION).all()


@pytest.mark.parametrize("config_id, comparison_type", [
    ("unknown_config", None),
    ("kmeans_k8", "invalid_type"),
])
def test_slice_concordance_rejects_invalid_arguments(real_bundle, config_id, comparison_type):
    with pytest.raises(ValueError):
        slice_concordance_for_config(real_bundle, config_id, comparison_type=comparison_type)


def test_format_hyperparameter_table_protocols_and_filters(real_bundle):
    table = format_hyperparameter_table(real_bundle)
    assert list(table.columns) == HYPERPARAMETER_TABLE_COLUMNS
    assert len(table) == 24

    indexed = table.set_index("config_id")
    assert "amostrada (2000 de 5000, seed=42)" in indexed.at["kmeans_k8", "silhouette_protocol"]
    assert indexed.at["kmeans_k8", "davies_bouldin_status"] == "euclidean · calculada"
    assert indexed.at["kmeans_k8", "warnings_display"] == "Nenhum"

    assert (
        "exata (840 de 840 agrupados)"
        in indexed.at["hdbscan_leaf_mcs20_ms5", "silhouette_protocol"]
    )
    assert (
        indexed.at["tfidf_10k_k8", "davies_bouldin_status"]
        == "Indisponível (matriz esparsa não densificada)"
    )
    assert (
        indexed.at["tfidf_10k_k8", "calinski_harabasz_status"]
        == "Indisponível (matriz esparsa não densificada)"
    )
    assert "Cluster dominante" in indexed.at["agglomerative_average_k8", "warnings_display"]
    assert "Cluster unitário" in indexed.at["agglomerative_average_k8", "warnings_display"]

    bge_only = format_hyperparameter_table(real_bundle, representation=BGE_REPRESENTATION)
    assert len(bge_only) == 18
    leaf_only = format_hyperparameter_table(
        real_bundle, representation=BGE_REPRESENTATION, family="leaf"
    )
    assert len(leaf_only) == 2
    tfidf_10k = format_hyperparameter_table(
        real_bundle, representation=TFIDF_REPRESENTATION, family="tfidf_10k"
    )
    assert len(tfidf_10k) == 3


def test_row_order_independence_and_no_input_mutation(real_bundle):
    eval_before = real_bundle.evaluation_metrics.copy(deep=True)
    seed_before = real_bundle.seed_stability.copy(deep=True)
    conc_before = real_bundle.partition_concordance.copy(deep=True)
    ident_before = real_bundle.identical_partitions.copy(deep=True)

    shuffled = _clone_bundle(real_bundle, shuffle_rows=True)

    assert summarize_experiments(real_bundle) == summarize_experiments(shuffled)

    for rep in (BGE_REPRESENTATION, TFIDF_REPRESENTATION):
        s1 = slice_internal_metrics(real_bundle, representation=rep)
        s2 = slice_internal_metrics(shuffled, representation=rep)
        pd.testing.assert_frame_equal(s1.full_partitions, s2.full_partitions)
        pd.testing.assert_frame_equal(s1.grouped_only_partitions, s2.grouped_only_partitions)

        k1 = slice_kmeans_sensitivity(real_bundle, representation=rep)
        k2 = slice_kmeans_sensitivity(shuffled, representation=rep)
        pd.testing.assert_frame_equal(k1.k_sweep, k2.k_sweep)
        if k1.parameter_sensitivity is not None:
            pd.testing.assert_frame_equal(k1.parameter_sensitivity, k2.parameter_sensitivity)

    pd.testing.assert_frame_equal(
        slice_seed_stability(real_bundle),
        slice_seed_stability(shuffled),
    )
    pd.testing.assert_frame_equal(
        slice_concordance_for_config(real_bundle, "hdbscan_eom_mcs20_ms5"),
        slice_concordance_for_config(shuffled, "hdbscan_eom_mcs20_ms5"),
    )
    pd.testing.assert_frame_equal(
        format_hyperparameter_table(real_bundle),
        format_hyperparameter_table(shuffled),
    )

    pd.testing.assert_frame_equal(real_bundle.evaluation_metrics, eval_before)
    pd.testing.assert_frame_equal(real_bundle.seed_stability, seed_before)
    pd.testing.assert_frame_equal(real_bundle.partition_concordance, conc_before)
    pd.testing.assert_frame_equal(real_bundle.identical_partitions, ident_before)
