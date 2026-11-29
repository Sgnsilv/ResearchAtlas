"""Contratos de leitura e validação offline para a página ML Experiments."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_float_dtype, is_integer_dtype, is_string_dtype

from research_atlas.dashboard.explorer_loaders import (
    BGE_EMBEDDINGS,
    CLUSTER_CONFIGURATIONS,
    CORPUS_SIZE,
    _require_corpus_size,
)
from research_atlas.dashboard.loaders import (
    ASSIGNMENTS,
    CLUSTER_MANIFEST,
    DATASET,
    DATASET_MANIFEST,
    EVALUATION_MANIFEST,
    EVALUATION_METRICS,
    PROJECT_ROOT,
    ArtifactIntegrityError,
    ArtifactMissingError,
    ArtifactSchemaError,
    DashboardLoader,
    _require_keys,
    _require_text,
)
from research_atlas.evaluation.pipeline import (
    BGE_REPRESENTATION,
    BOOLEAN_COLUMNS,
    INTEGER_COLUMNS,
    TABLE_COLUMNS,
    TFIDF_REPRESENTATION,
)
from research_atlas.evaluation.stability import (
    CONCORDANCE_BOOLEAN_COLUMNS,
    CONCORDANCE_COLUMNS,
    CONCORDANCE_INTEGER_COLUMNS,
    IDENTICAL_PAIR_COLUMNS,
    SEED_STABILITY_COLUMNS,
)

SEED_STABILITY = "evaluation/v1/seed_stability.csv"
PARTITION_CONCORDANCE = "evaluation/v1/partition_concordance.csv"
FULL_ARI_MATRIX = "evaluation/v1/full_ari_matrix.csv"
IDENTICAL_PARTITIONS = "evaluation/v1/identical_partitions.csv"

BGE_KMEANS_METRICS = "clustering/v1/kmeans_metrics.csv"
BGE_KMEANS_STABILITY = "clustering/v1/kmeans_stability.csv"
BGE_AGGLOMERATIVE_METRICS = "clustering/v1/agglomerative_metrics.csv"
BGE_HDBSCAN_EOM_METRICS = "clustering/v1/hdbscan_eom_metrics.csv"
BGE_HDBSCAN_LEAF_METRICS = "clustering/v1/hdbscan_leaf_metrics.csv"

TFIDF_MANIFEST = "tfidf_baseline/v1/manifest.json"
TFIDF_ASSIGNMENTS = "tfidf_baseline/v1/tfidf_assignments.parquet"
TFIDF_K_SENSITIVITY = "tfidf_baseline/v1/kmeans_k_sensitivity.csv"
TFIDF_PARAMETER_SENSITIVITY = "tfidf_baseline/v1/tfidf_parameter_sensitivity.csv"
TFIDF_FINAL_CANDIDATES = "tfidf_baseline/v1/tfidf_final_candidates.csv"
TFIDF_STABILITY = "tfidf_baseline/v1/tfidf_stability.csv"

ESSENTIAL_EVALUATION_CSVS = (
    EVALUATION_METRICS,
    SEED_STABILITY,
    PARTITION_CONCORDANCE,
    FULL_ARI_MATRIX,
    IDENTICAL_PARTITIONS,
)
SUPPLEMENTARY_CSVS = (
    BGE_KMEANS_METRICS,
    BGE_KMEANS_STABILITY,
    BGE_AGGLOMERATIVE_METRICS,
    BGE_HDBSCAN_EOM_METRICS,
    BGE_HDBSCAN_LEAF_METRICS,
    TFIDF_K_SENSITIVITY,
    TFIDF_PARAMETER_SENSITIVITY,
    TFIDF_FINAL_CANDIDATES,
    TFIDF_STABILITY,
)
EXPERIMENTS_MANIFESTS = (
    DATASET_MANIFEST,
    CLUSTER_MANIFEST,
    TFIDF_MANIFEST,
    EVALUATION_MANIFEST,
)
ALLOWED_EXPERIMENTS_ARTIFACTS = frozenset({
    *EXPERIMENTS_MANIFESTS,
    *ESSENTIAL_EVALUATION_CSVS,
    *SUPPLEMENTARY_CSVS,
})

EXPECTED_CONFIG_COUNT = 24
EXPECTED_BGE_CONFIG_COUNT = 18
EXPECTED_TFIDF_CONFIG_COUNT = 6
EXPECTED_FULL_SCOPE_COUNT = 13
EXPECTED_GROUPED_SCOPE_COUNT = 11
EXPECTED_SEED_STABILITY_COUNT = 7
EXPECTED_CONCORDANCE_PAIRS = 276
EXPECTED_VALID_CONCORDANCE_PAIRS = 249
EXPECTED_INVALID_CONCORDANCE_PAIRS = 27
EXPECTED_IDENTICAL_PAIRS = 2
EXPECTED_K_SWEEP_VALUES = tuple(range(2, 16))
EXPECTED_STABILITY_SEEDS = (11, 21, 42, 73, 101)

TFIDF_CONFIGURATIONS = (
    "tfidf_10k_k5",
    "tfidf_10k_k8",
    "tfidf_10k_k13",
    "tfidf_20k_k5",
    "tfidf_20k_k8",
    "tfidf_20k_k13",
)
EXPECTED_CONFIGURATIONS = (
    *CLUSTER_CONFIGURATIONS.keys(),
    *TFIDF_CONFIGURATIONS,
)
EXPECTED_FULL_CONFIGURATIONS = (
    "kmeans_k5",
    "kmeans_k7",
    "kmeans_k8",
    "kmeans_k9",
    "agglomerative_average_k8",
    "agglomerative_complete_k8",
    "agglomerative_ward_k8",
    *TFIDF_CONFIGURATIONS,
)
EXPECTED_SEED_STABILITY_CONFIGURATIONS = (
    "kmeans_k5",
    "kmeans_k7",
    "kmeans_k8",
    "kmeans_k9",
    "tfidf_10k_k5",
    "tfidf_10k_k8",
    "tfidf_10k_k13",
)
EXPECTED_IDENTICAL_PARTITION_PAIRS = (
    ("hdbscan_eom_mcs20_ms5", "hdbscan_eom_mcs30_ms5"),
    ("hdbscan_eom_mcs50_ms10", "hdbscan_eom_mcs100_ms10"),
)

_SUPPLEMENTARY_COLUMNS = {
    BGE_KMEANS_METRICS: (
        "k", "silhouette", "davies_bouldin", "calinski_harabasz",
        "inertia", "min_cluster_size", "max_cluster_size",
    ),
    BGE_KMEANS_STABILITY: ("k", "ari_mean", "ari_std", "ari_min", "ari_max"),
    BGE_AGGLOMERATIVE_METRICS: (
        "linkage", "metric", "silhouette", "davies_bouldin",
        "calinski_harabasz", "ari_vs_kmeans", "min_cluster_size",
        "max_cluster_size", "largest_cluster_pct",
    ),
    BGE_HDBSCAN_EOM_METRICS: (
        "min_cluster_size", "min_samples", "n_clusters", "grouped_articles",
        "noise_articles", "noise_pct", "min_cluster_size_found",
        "max_cluster_size_found", "mean_membership_probability",
    ),
    BGE_HDBSCAN_LEAF_METRICS: (
        "min_cluster_size", "min_samples", "n_clusters", "grouped_articles",
        "coverage_pct", "min_size", "max_size",
        "largest_cluster_pct_total", "silhouette_grouped_only",
    ),
    TFIDF_K_SENSITIVITY: (
        "k", "silhouette", "inertia", "min_cluster_size",
        "max_cluster_size", "largest_cluster_pct",
    ),
    TFIDF_PARAMETER_SENSITIVITY: (
        "config", "ngram_range", "max_features", "min_df",
        "actual_features", "silhouette", "inertia",
        "min_cluster_size", "max_cluster_size", "largest_cluster_pct",
    ),
    TFIDF_FINAL_CANDIDATES: (
        "k", "silhouette", "ari_mean", "ari_min",
        "min_cluster_size", "max_cluster_size", "largest_cluster_pct",
    ),
    TFIDF_STABILITY: ("k", "ari_mean", "ari_std", "ari_min", "ari_max"),
}


@dataclass(frozen=True)
class ExperimentsProvenance:
    """Metadados verificados de proveniência e protocolo experimental."""

    version: str
    issue: str
    run_id: str
    dataset_articles: int
    embedding_model: str
    representations: tuple[str, ...]
    parameters: MappingProxyType
    summary: MappingProxyType
    limitations: tuple[str, ...]
    tfidf_primary_configuration: MappingProxyType
    kmeans_stability_seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, MappingProxyType):
            object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        if not isinstance(self.summary, MappingProxyType):
            object.__setattr__(self, "summary", MappingProxyType(dict(self.summary)))
        if not isinstance(self.tfidf_primary_configuration, MappingProxyType):
            object.__setattr__(
                self,
                "tfidf_primary_configuration",
                MappingProxyType(dict(self.tfidf_primary_configuration)),
            )

    def __reduce__(self) -> tuple[type, tuple]:
        return (
            self.__class__,
            (
                self.version,
                self.issue,
                self.run_id,
                self.dataset_articles,
                self.embedding_model,
                self.representations,
                dict(self.parameters),
                dict(self.summary),
                self.limitations,
                dict(self.tfidf_primary_configuration),
                self.kmeans_stability_seeds,
            ),
        )


@dataclass(frozen=True)
class SupplementaryExperiments:
    """Tabelas complementares das Issues #06 e #07 com registro de indisponibilidades."""

    bge_kmeans_metrics: pd.DataFrame | None = None
    bge_kmeans_stability: pd.DataFrame | None = None
    bge_agglomerative_metrics: pd.DataFrame | None = None
    bge_hdbscan_eom_metrics: pd.DataFrame | None = None
    bge_hdbscan_leaf_metrics: pd.DataFrame | None = None
    tfidf_k_sensitivity: pd.DataFrame | None = None
    tfidf_parameter_sensitivity: pd.DataFrame | None = None
    tfidf_final_candidates: pd.DataFrame | None = None
    tfidf_stability: pd.DataFrame | None = None
    unavailable: MappingProxyType = MappingProxyType({})

    def __post_init__(self) -> None:
        if not isinstance(self.unavailable, MappingProxyType):
            object.__setattr__(self, "unavailable", MappingProxyType(dict(self.unavailable)))

    def __reduce__(self) -> tuple[type, tuple]:
        return (
            self.__class__,
            (
                self.bge_kmeans_metrics,
                self.bge_kmeans_stability,
                self.bge_agglomerative_metrics,
                self.bge_hdbscan_eom_metrics,
                self.bge_hdbscan_leaf_metrics,
                self.tfidf_k_sensitivity,
                self.tfidf_parameter_sensitivity,
                self.tfidf_final_candidates,
                self.tfidf_stability,
                dict(self.unavailable),
            ),
        )


@dataclass(frozen=True)
class ExperimentsBundle:
    """Pacote validado de artefatos essenciais, complementos e proveniência."""

    evaluation_metrics: pd.DataFrame
    seed_stability: pd.DataFrame
    partition_concordance: pd.DataFrame
    full_ari_matrix: pd.DataFrame
    identical_partitions: pd.DataFrame
    provenance: ExperimentsProvenance
    supplementary: SupplementaryExperiments


def _require_exact_columns(
    columns: Iterable[str], expected: tuple[str, ...] | list[str], artifact: str
) -> None:
    actual = list(columns)
    if len(actual) != len(set(actual)):
        raise ArtifactSchemaError(artifact, "CSV contém nomes de colunas duplicados")
    _require_keys(actual, tuple(expected), artifact)
    if actual != list(expected):
        raise ArtifactSchemaError(artifact, "Ordem ou conjunto de colunas incompatível com o contrato")


def _require_int_series(
    series: pd.Series, artifact: str, *, allow_na: bool = False
) -> pd.Series:
    if is_bool_dtype(series):
        raise ArtifactSchemaError(artifact, f"{series.name} deve conter inteiros")
    if not allow_na and series.isna().any():
        raise ArtifactSchemaError(artifact, f"{series.name} não pode conter valores ausentes")
    if is_integer_dtype(series):
        return series.astype("Int64") if allow_na else series.astype("int64")
    if is_float_dtype(series):
        non_null = series.dropna()
        if not np.isfinite(non_null.to_numpy(dtype="float64")).all():
            raise ArtifactSchemaError(artifact, f"{series.name} contém valores não finitos")
        if not (non_null % 1 == 0).all():
            raise ArtifactSchemaError(artifact, f"{series.name} deve conter inteiros exatos")
        return series.astype("Int64") if allow_na else series.astype("int64")
    raise ArtifactSchemaError(artifact, f"{series.name} deve conter inteiros")


def _require_bool_series(
    series: pd.Series, artifact: str, *, allow_na: bool = False
) -> pd.Series:
    if not allow_na and series.isna().any():
        raise ArtifactSchemaError(artifact, f"{series.name} não pode conter valores ausentes")
    if is_bool_dtype(series) or str(series.dtype) == "boolean":
        return series.astype("boolean") if allow_na else series.astype(bool)
    raise ArtifactSchemaError(artifact, f"{series.name} deve conter valores booleanos")


def _require_float_series(
    series: pd.Series,
    artifact: str,
    *,
    allow_na: bool = False,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
) -> pd.Series:
    if is_bool_dtype(series) or not (is_float_dtype(series) or is_integer_dtype(series)):
        raise ArtifactSchemaError(artifact, f"{series.name} deve conter valores numéricos")
    if not allow_na and series.isna().any():
        raise ArtifactSchemaError(artifact, f"{series.name} não pode conter valores ausentes")
    values = series.dropna().to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise ArtifactSchemaError(artifact, f"{series.name} contém valores não finitos")
    if lo is not None:
        invalid = values <= lo if strict_lo else values < lo
        if invalid.any():
            raise ArtifactSchemaError(artifact, f"{series.name} fora do domínio mínimo esperado")
    if hi is not None and (values > hi).any():
        raise ArtifactSchemaError(artifact, f"{series.name} fora do domínio máximo esperado")
    return series.astype("float64")


class ExperimentsLoader(DashboardLoader):
    """Carrega e valida os artefatos públicos offline da página ML Experiments."""

    _allowed_artifacts = ALLOWED_EXPERIMENTS_ARTIFACTS

    def _csv(
        self,
        artifact: str,
        checksum: str,
        columns: tuple[str, ...] | list[str],
        *,
        index_col: int | None = None,
    ) -> pd.DataFrame:
        try:
            with self._open(artifact, checksum) as source:
                frame = pd.read_csv(source, index_col=index_col)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError, ValueError) as exc:
            raise ArtifactIntegrityError(artifact, "CSV ilegível") from exc

        if index_col is None:
            _require_exact_columns(frame.columns, columns, artifact)
        return frame

    def _load_verified_manifests(self) -> tuple[dict, dict | None, dict | None]:
        eval_manifest = self._manifest(
            EVALUATION_MANIFEST,
            (
                "issue", "run_id", "run_id_method", "dataset_articles",
                "embedding_model", "representations", "parameters",
                "provenance", "summary", "inputs_sha256", "files_sha256",
                "limitations",
            ),
        )
        _require_corpus_size(eval_manifest["dataset_articles"], EVALUATION_MANIFEST)
        if eval_manifest["issue"] != "#08":
            raise ArtifactSchemaError(EVALUATION_MANIFEST, "Esperado manifesto da Issue #08")
        if (
            not isinstance(eval_manifest["run_id"], str)
            or len(eval_manifest["run_id"]) != 64
            or eval_manifest["run_id_method"] != "sha256_canonical_payload"
        ):
            raise ArtifactSchemaError(EVALUATION_MANIFEST, "run_id ausente ou inválido")
        if eval_manifest["representations"] != [BGE_REPRESENTATION, TFIDF_REPRESENTATION]:
            raise ArtifactSchemaError(EVALUATION_MANIFEST, "Representações inesperadas no manifesto")

        inputs = eval_manifest["inputs_sha256"]
        if not isinstance(inputs, dict):
            raise ArtifactSchemaError(EVALUATION_MANIFEST, "inputs_sha256 deve ser um objeto JSON")

        bge_manifest_hash = self._checksum(inputs, DATASET_MANIFEST, EVALUATION_MANIFEST)
        dataset_hash = self._checksum(inputs, DATASET, EVALUATION_MANIFEST)
        embedding_hash = self._checksum(inputs, BGE_EMBEDDINGS, EVALUATION_MANIFEST)
        cluster_manifest_hash = self._checksum(inputs, CLUSTER_MANIFEST, EVALUATION_MANIFEST)
        tfidf_manifest_hash = self._checksum(inputs, TFIDF_MANIFEST, EVALUATION_MANIFEST)

        try:
            bge_manifest = self._json(
                DATASET_MANIFEST,
                ("article_count", "dataset_sha256", "embedding_file_sha256", "model"),
                bge_manifest_hash,
            )
        except ArtifactMissingError:
            bge_manifest = None
        else:
            _require_corpus_size(bge_manifest["article_count"], DATASET_MANIFEST)
            if (
                self._checksum(bge_manifest, "dataset_sha256", DATASET_MANIFEST) != dataset_hash
                or self._checksum(bge_manifest, "embedding_file_sha256", DATASET_MANIFEST) != embedding_hash
                or bge_manifest["model"] != eval_manifest["embedding_model"]
            ):
                raise ArtifactIntegrityError(
                    DATASET_MANIFEST, "Proveniência divergente entre manifesto BGE e avaliação"
                )

        try:
            with self._open(CLUSTER_MANIFEST, cluster_manifest_hash):
                pass
            cluster_manifest = self._manifest(
                CLUSTER_MANIFEST,
                ("dataset_articles", "embedding_sha256", "files_sha256", "kmeans_stability_seeds"),
            )
        except ArtifactMissingError:
            cluster_manifest = None
        else:
            _require_corpus_size(cluster_manifest["dataset_articles"], CLUSTER_MANIFEST)
            if self._checksum(cluster_manifest, "embedding_sha256", CLUSTER_MANIFEST) != embedding_hash:
                raise ArtifactIntegrityError(
                    CLUSTER_MANIFEST, "Embedding divergente entre clusterização e avaliação"
                )
            for rel_path in (
                ASSIGNMENTS, BGE_KMEANS_METRICS, BGE_KMEANS_STABILITY,
                BGE_AGGLOMERATIVE_METRICS, BGE_HDBSCAN_EOM_METRICS, BGE_HDBSCAN_LEAF_METRICS,
            ):
                expected = self._checksum(inputs, rel_path, EVALUATION_MANIFEST)
                actual = self._checksum(
                    cluster_manifest["files_sha256"], Path(rel_path).name, CLUSTER_MANIFEST
                )
                if actual != expected:
                    raise ArtifactIntegrityError(
                        CLUSTER_MANIFEST, f"Hash de {Path(rel_path).name} diverge do manifesto de avaliação"
                    )

        try:
            with self._open(TFIDF_MANIFEST, tfidf_manifest_hash):
                pass
            tfidf_manifest = self._manifest(
                TFIDF_MANIFEST,
                (
                    "dataset_articles", "dataset_sha256", "primary_configuration",
                    "stability_seeds", "files_sha256",
                ),
            )
        except ArtifactMissingError:
            tfidf_manifest = None
        else:
            _require_corpus_size(tfidf_manifest["dataset_articles"], TFIDF_MANIFEST)
            if self._checksum(tfidf_manifest, "dataset_sha256", TFIDF_MANIFEST) != dataset_hash:
                raise ArtifactIntegrityError(
                    TFIDF_MANIFEST, "Dataset divergente entre baseline TF-IDF e avaliação"
                )
            for rel_path in (
                TFIDF_ASSIGNMENTS, TFIDF_K_SENSITIVITY, TFIDF_FINAL_CANDIDATES, TFIDF_STABILITY,
            ):
                expected = self._checksum(inputs, rel_path, EVALUATION_MANIFEST)
                actual = self._checksum(
                    tfidf_manifest["files_sha256"], Path(rel_path).name, TFIDF_MANIFEST
                )
                if actual != expected:
                    raise ArtifactIntegrityError(
                        TFIDF_MANIFEST, f"Hash de {Path(rel_path).name} diverge do manifesto de avaliação"
                    )
            self._checksum(
                tfidf_manifest["files_sha256"],
                Path(TFIDF_PARAMETER_SENSITIVITY).name,
                TFIDF_MANIFEST,
            )

        return eval_manifest, cluster_manifest, tfidf_manifest

    @staticmethod
    def _build_provenance(eval_manifest: dict) -> ExperimentsProvenance:
        params = eval_manifest["parameters"]
        summary = eval_manifest["summary"]
        provenance = eval_manifest["provenance"]
        limitations = eval_manifest["limitations"]

        if not isinstance(params, dict) or not isinstance(summary, dict) or not isinstance(provenance, dict):
            raise ArtifactSchemaError(EVALUATION_MANIFEST, "Seções parameters, summary e provenance devem ser objetos")
        _require_keys(
            params,
            (
                "random_seed", "silhouette_metric", "silhouette_sample_size",
                "silhouette_full_fallback_max", "davies_bouldin_geometry",
                "calinski_harabasz_geometry", "tfidf_sparse_only_cosine_silhouette",
                "low_coverage_pct_operational", "max_cluster_share",
                "min_intersection_size", "resampling_stability_executed",
                "hdbscan_ari_protocol",
            ),
            EVALUATION_MANIFEST,
        )
        expected_summary = {
            "evaluation_configurations": EXPECTED_CONFIG_COUNT,
            "bge_configurations": EXPECTED_BGE_CONFIG_COUNT,
            "tfidf_configurations": EXPECTED_TFIDF_CONFIG_COUNT,
            "full_scope_configurations": EXPECTED_FULL_SCOPE_COUNT,
            "grouped_only_configurations": EXPECTED_GROUPED_SCOPE_COUNT,
            "seed_stability_configurations": EXPECTED_SEED_STABILITY_COUNT,
            "partition_pairs_total": EXPECTED_CONCORDANCE_PAIRS,
            "partition_pairs_valid": EXPECTED_VALID_CONCORDANCE_PAIRS,
            "partition_pairs_invalid": EXPECTED_INVALID_CONCORDANCE_PAIRS,
            "full_ari_matrix_size": EXPECTED_FULL_SCOPE_COUNT,
            "identical_partition_pairs": EXPECTED_IDENTICAL_PAIRS,
        }
        _require_keys(summary, tuple(expected_summary), EVALUATION_MANIFEST)
        for key, expected_val in expected_summary.items():
            if type(summary[key]) is not int or summary[key] != expected_val:
                raise ArtifactSchemaError(EVALUATION_MANIFEST, f"Resumo inconsistente em {key}")

        _require_keys(
            provenance,
            ("tfidf_primary_configuration", "kmeans_stability_seeds"),
            EVALUATION_MANIFEST,
        )
        seeds = provenance["kmeans_stability_seeds"]
        if not isinstance(seeds, list) or tuple(seeds) != EXPECTED_STABILITY_SEEDS:
            raise ArtifactSchemaError(EVALUATION_MANIFEST, "Sementes de estabilidade inesperadas")
        if (
            not isinstance(limitations, list)
            or not limitations
            or not all(isinstance(item, str) and item.strip() for item in limitations)
        ):
            raise ArtifactSchemaError(EVALUATION_MANIFEST, "Limitações metodológicas ausentes ou inválidas")

        return ExperimentsProvenance(
            version=eval_manifest["version"],
            issue=eval_manifest["issue"],
            run_id=eval_manifest["run_id"],
            dataset_articles=eval_manifest["dataset_articles"],
            embedding_model=eval_manifest["embedding_model"],
            representations=tuple(eval_manifest["representations"]),
            parameters=MappingProxyType(dict(params)),
            summary=MappingProxyType(dict(summary)),
            limitations=tuple(limitations),
            tfidf_primary_configuration=MappingProxyType(dict(provenance["tfidf_primary_configuration"])),
            kmeans_stability_seeds=tuple(seeds),
        )

    def _load_evaluation_metrics(self, checksum: str) -> pd.DataFrame:
        frame = self._csv(EVALUATION_METRICS, checksum, TABLE_COLUMNS)
        if len(frame) != EXPECTED_CONFIG_COUNT:
            raise ArtifactSchemaError(
                EVALUATION_METRICS, f"Esperadas {EXPECTED_CONFIG_COUNT} configurações"
            )
        _require_text(frame["config_id"], EVALUATION_METRICS)
        if not frame["config_id"].is_unique:
            raise ArtifactSchemaError(EVALUATION_METRICS, "config_id duplicado")
        if tuple(frame["config_id"]) != EXPECTED_CONFIGURATIONS:
            raise ArtifactSchemaError(
                EVALUATION_METRICS, "Catálogo de config_id incompatível com as 24 configurações publicadas"
            )

        for col in ("representation", "feature_space", "algorithm", "clustering_distance", "scope", "comparability_group"):
            _require_text(frame[col], EVALUATION_METRICS)

        nullable_int_cols = {"k", "hdbscan_min_cluster_size", "hdbscan_min_samples"}
        for col in INTEGER_COLUMNS:
            frame[col] = _require_int_series(
                frame[col], EVALUATION_METRICS, allow_na=col in nullable_int_cols
            )
        for col in BOOLEAN_COLUMNS:
            frame[col] = _require_bool_series(frame[col], EVALUATION_METRICS)

        if not frame["valid"].all():
            raise ArtifactSchemaError(EVALUATION_METRICS, "Todas as 24 configurações publicadas devem ser válidas")
        if not frame["n_articles"].eq(CORPUS_SIZE).all():
            raise ArtifactSchemaError(EVALUATION_METRICS, f"n_articles deve ser {CORPUS_SIZE}")
        if not (frame["grouped_articles"] + frame["noise_articles"] == frame["n_articles"]).all():
            raise ArtifactSchemaError(
                EVALUATION_METRICS, "grouped_articles + noise_articles diverge de n_articles"
            )
        if not (frame["n_evaluated"] == frame["grouped_articles"]).all():
            raise ArtifactSchemaError(EVALUATION_METRICS, "n_evaluated deve coincidir com grouped_articles")
        if not (frame["n_clusters"] >= 2).all():
            raise ArtifactSchemaError(EVALUATION_METRICS, "n_clusters deve ser >= 2")
        if not ((frame["min_cluster_size"] >= 1) & (frame["min_cluster_size"] <= frame["max_cluster_size"])).all():
            raise ArtifactSchemaError(EVALUATION_METRICS, "Tamanhos mínimo e máximo de cluster inconsistentes")

        frame["coverage_pct"] = _require_float_series(frame["coverage_pct"], EVALUATION_METRICS, lo=0.0, hi=100.0)
        frame["noise_pct"] = _require_float_series(frame["noise_pct"], EVALUATION_METRICS, lo=0.0, hi=100.0)
        frame["largest_cluster_pct_total"] = _require_float_series(
            frame["largest_cluster_pct_total"], EVALUATION_METRICS, lo=0.0, hi=100.0, strict_lo=True
        )
        if not np.allclose(
            frame["coverage_pct"] + frame["noise_pct"], 100.0, rtol=0.0, atol=1e-6
        ):
            raise ArtifactSchemaError(EVALUATION_METRICS, "coverage_pct + noise_pct deve somar 100%")
        expected_coverage = 100.0 * frame["grouped_articles"].to_numpy(dtype="float64") / CORPUS_SIZE
        if not np.allclose(frame["coverage_pct"].to_numpy(dtype="float64"), expected_coverage, rtol=0.0, atol=1e-6):
            raise ArtifactSchemaError(EVALUATION_METRICS, "coverage_pct inconsistente com grouped_articles")

        hdbscan_mask = frame["algorithm"].eq("hdbscan")
        if not frame.loc[hdbscan_mask, "scope"].eq("grouped_only").all():
            raise ArtifactSchemaError(EVALUATION_METRICS, "HDBSCAN deve ter escopo grouped_only")
        if not frame.loc[~hdbscan_mask, "scope"].eq("full").all():
            raise ArtifactSchemaError(EVALUATION_METRICS, "Partições sem ruído devem ter escopo full")
        if not frame.loc[~hdbscan_mask, "noise_articles"].eq(0).all():
            raise ArtifactSchemaError(EVALUATION_METRICS, "Partições full não podem ter noise_articles > 0")
        if not (frame.loc[hdbscan_mask, "noise_articles"] > 0).all():
            raise ArtifactSchemaError(EVALUATION_METRICS, "Partições grouped_only devem registrar ruído > 0")

        frame["silhouette"] = _require_float_series(
            frame["silhouette"], EVALUATION_METRICS, lo=-1.0, hi=1.0
        )
        if not frame["silhouette_metric"].eq("cosine").all():
            raise ArtifactSchemaError(EVALUATION_METRICS, "silhouette_metric deve ser cosine")
        if not frame["silhouette_sampling"].isin(("sampled", "full")).all():
            raise ArtifactSchemaError(EVALUATION_METRICS, "silhouette_sampling inválido")
        if not (frame["silhouette_sampled"] == frame["silhouette_sampling"].eq("sampled")).all():
            raise ArtifactSchemaError(EVALUATION_METRICS, "silhouette_sampled inconsistente com silhouette_sampling")

        bge_mask = frame["representation"].eq(BGE_REPRESENTATION)
        tfidf_mask = frame["representation"].eq(TFIDF_REPRESENTATION)
        if int(bge_mask.sum()) != EXPECTED_BGE_CONFIG_COUNT or int(tfidf_mask.sum()) != EXPECTED_TFIDF_CONFIG_COUNT:
            raise ArtifactSchemaError(EVALUATION_METRICS, "Contagem de configurações por representação inválida")

        frame["davies_bouldin"] = _require_float_series(
            frame["davies_bouldin"], EVALUATION_METRICS, allow_na=True, lo=0.0, strict_lo=True
        )
        frame["calinski_harabasz"] = _require_float_series(
            frame["calinski_harabasz"], EVALUATION_METRICS, allow_na=True, lo=0.0, strict_lo=True
        )
        if frame.loc[bge_mask, "davies_bouldin"].isna().any() or frame.loc[bge_mask, "calinski_harabasz"].isna().any():
            raise ArtifactSchemaError(EVALUATION_METRICS, "Davies-Bouldin e Calinski-Harabasz são obrigatórios para BGE")
        if not frame.loc[tfidf_mask, "davies_bouldin"].isna().all() or not frame.loc[tfidf_mask, "calinski_harabasz"].isna().all():
            raise ArtifactSchemaError(
                EVALUATION_METRICS, "Matrizes TF-IDF esparsas não devem conter Davies-Bouldin ou Calinski-Harabasz"
            )
        for reason_col in ("davies_bouldin_unavailable_reason", "calinski_harabasz_unavailable_reason"):
            if not frame.loc[tfidf_mask, reason_col].eq("matriz_esparsa_nao_densificada").all():
                raise ArtifactSchemaError(
                    EVALUATION_METRICS, f"{reason_col} deve justificar matriz_esparsa_nao_densificada no TF-IDF"
                )
            if frame.loc[bge_mask, reason_col].notna().any():
                raise ArtifactSchemaError(EVALUATION_METRICS, f"{reason_col} deve estar vazio para BGE")

        grouped_groups = frame.loc[hdbscan_mask, "comparability_group"]
        if not grouped_groups.is_unique:
            raise ArtifactSchemaError(
                EVALUATION_METRICS, "Cada configuração grouped_only deve ter um comparability_group exclusivo"
            )
        return frame

    def _load_seed_stability(self, checksum: str) -> pd.DataFrame:
        frame = self._csv(SEED_STABILITY, checksum, SEED_STABILITY_COLUMNS)
        if len(frame) != EXPECTED_SEED_STABILITY_COUNT:
            raise ArtifactSchemaError(
                SEED_STABILITY, f"Esperadas {EXPECTED_SEED_STABILITY_COUNT} configurações de estabilidade"
            )
        _require_text(frame["config_id"], SEED_STABILITY)
        if not frame["config_id"].is_unique:
            raise ArtifactSchemaError(SEED_STABILITY, "config_id duplicado em seed_stability.csv")
        if tuple(frame["config_id"]) != EXPECTED_SEED_STABILITY_CONFIGURATIONS:
            raise ArtifactSchemaError(SEED_STABILITY, "Configurações de estabilidade inesperadas")

        for col in ("representation", "feature_space", "algorithm", "stability_type", "seeds", "source_artifact"):
            _require_text(frame[col], SEED_STABILITY)
        if not frame["algorithm"].eq("kmeans").all():
            raise ArtifactSchemaError(SEED_STABILITY, "Estabilidade por semente deve conter apenas kmeans")
        if not frame["stability_type"].eq("seed_initialization").all():
            raise ArtifactSchemaError(SEED_STABILITY, "stability_type deve ser seed_initialization")
        if not frame["seeds"].eq(";".join(map(str, EXPECTED_STABILITY_SEEDS))).all():
            raise ArtifactSchemaError(SEED_STABILITY, "Lista de sementes divergente do protocolo")

        for col in ("k", "n_seeds", "n_seed_pairs"):
            frame[col] = _require_int_series(frame[col], SEED_STABILITY)
        if not frame["n_seeds"].eq(5).all() or not frame["n_seed_pairs"].eq(10).all():
            raise ArtifactSchemaError(SEED_STABILITY, "Esperadas 5 sementes e 10 pares por configuração")

        for col in ("ari_mean", "ari_min", "ari_max"):
            frame[col] = _require_float_series(frame[col], SEED_STABILITY, lo=-1.0, hi=1.0)
        frame["ari_std"] = _require_float_series(frame["ari_std"], SEED_STABILITY, lo=0.0, hi=1.0)
        if not ((frame["ari_min"] <= frame["ari_mean"] + 1e-12) & (frame["ari_mean"] <= frame["ari_max"] + 1e-12)).all():
            raise ArtifactSchemaError(SEED_STABILITY, "Invariante ari_min <= ari_mean <= ari_max violada")
        return frame

    def _load_partition_concordance(self, checksum: str) -> pd.DataFrame:
        frame = self._csv(PARTITION_CONCORDANCE, checksum, CONCORDANCE_COLUMNS)
        if len(frame) != EXPECTED_CONCORDANCE_PAIRS:
            raise ArtifactSchemaError(
                PARTITION_CONCORDANCE, f"Esperados {EXPECTED_CONCORDANCE_PAIRS} pares de partições"
            )
        for col in (
            "config_a", "config_b", "representation_a", "representation_b",
            "algorithm_a", "algorithm_b", "scope_a", "scope_b",
            "comparison_type", "comparison_scope",
        ):
            _require_text(frame[col], PARTITION_CONCORDANCE)

        config_set = set(EXPECTED_CONFIGURATIONS)
        if not frame["config_a"].isin(config_set).all() or not frame["config_b"].isin(config_set).all():
            raise ArtifactSchemaError(PARTITION_CONCORDANCE, "Configuração desconhecida em partition_concordance.csv")
        if (frame["config_a"] == frame["config_b"]).any():
            raise ArtifactSchemaError(PARTITION_CONCORDANCE, "Auto-comparação não permitida em partition_concordance.csv")

        canonical_pairs = {
            tuple(sorted((a, b))) for a, b in zip(frame["config_a"], frame["config_b"], strict=True)
        }
        if len(canonical_pairs) != EXPECTED_CONCORDANCE_PAIRS:
            raise ArtifactSchemaError(PARTITION_CONCORDANCE, "Pares duplicados em partition_concordance.csv")

        if not frame["comparison_type"].isin((
            "hyperparameter_sensitivity", "cross_algorithm", "cross_representation",
        )).all():
            raise ArtifactSchemaError(PARTITION_CONCORDANCE, "comparison_type inválido")
        if not frame["comparison_scope"].isin(("full", "grouped_intersection")).all():
            raise ArtifactSchemaError(PARTITION_CONCORDANCE, "comparison_scope inválido")

        for col in CONCORDANCE_INTEGER_COLUMNS:
            frame[col] = _require_int_series(frame[col], PARTITION_CONCORDANCE)
        for col in CONCORDANCE_BOOLEAN_COLUMNS:
            frame[col] = _require_bool_series(frame[col], PARTITION_CONCORDANCE)

        if not frame["n_articles"].eq(CORPUS_SIZE).all():
            raise ArtifactSchemaError(PARTITION_CONCORDANCE, f"n_articles deve ser {CORPUS_SIZE}")
        if not (
            (frame["n_intersection"] >= 0)
            & (frame["n_intersection"] <= frame["n_grouped_a"])
            & (frame["n_intersection"] <= frame["n_grouped_b"])
        ).all():
            raise ArtifactSchemaError(PARTITION_CONCORDANCE, "n_intersection incompatível com n_grouped_a/b")
        frame["intersection_coverage_pct"] = _require_float_series(
            frame["intersection_coverage_pct"], PARTITION_CONCORDANCE, lo=0.0, hi=100.0
        )
        expected_cov = 100.0 * frame["n_intersection"].to_numpy(dtype="float64") / CORPUS_SIZE
        if not np.allclose(
            frame["intersection_coverage_pct"].to_numpy(dtype="float64"), expected_cov, rtol=0.0, atol=1e-6
        ):
            raise ArtifactSchemaError(
                PARTITION_CONCORDANCE, "intersection_coverage_pct inconsistente com n_intersection"
            )

        involves_grouped = frame["scope_a"].eq("grouped_only") | frame["scope_b"].eq("grouped_only")
        if not frame.loc[involves_grouped, "comparison_scope"].eq("grouped_intersection").all():
            raise ArtifactSchemaError(
                PARTITION_CONCORDANCE, "Comparações com HDBSCAN devem usar escopo grouped_intersection"
            )
        if not frame.loc[~involves_grouped, "comparison_scope"].eq("full").all():
            raise ArtifactSchemaError(
                PARTITION_CONCORDANCE, "Comparações entre partições completas devem usar escopo full"
            )

        valid_mask = frame["valid"]
        if (
            int(valid_mask.sum()) != EXPECTED_VALID_CONCORDANCE_PAIRS
            or int((~valid_mask).sum()) != EXPECTED_INVALID_CONCORDANCE_PAIRS
        ):
            raise ArtifactSchemaError(
                PARTITION_CONCORDANCE, "Contagem de pares válidos/inválidos diverge do manifesto"
            )

        frame["ari"] = _require_float_series(
            frame["ari"], PARTITION_CONCORDANCE, allow_na=True, lo=-1.0, hi=1.0
        )
        if frame.loc[valid_mask, "ari"].isna().any():
            raise ArtifactSchemaError(PARTITION_CONCORDANCE, "Pares válidos devem possuir ARI calculado")
        if frame.loc[valid_mask, "ari_unavailable_reason"].notna().any():
            raise ArtifactSchemaError(
                PARTITION_CONCORDANCE, "Pares válidos não devem ter ari_unavailable_reason"
            )
        if frame.loc[~valid_mask, "ari"].notna().any():
            raise ArtifactSchemaError(
                PARTITION_CONCORDANCE, "Pares inválidos não podem ter valor numérico de ARI"
            )
        _require_text(frame.loc[~valid_mask, "ari_unavailable_reason"], PARTITION_CONCORDANCE)
        return frame

    def _load_full_ari_matrix(self, checksum: str, concordance: pd.DataFrame) -> pd.DataFrame:
        matrix = self._csv(FULL_ARI_MATRIX, checksum, (), index_col=0)
        expected_names = list(EXPECTED_FULL_CONFIGURATIONS)
        if matrix.index.name != "config_id":
            raise ArtifactSchemaError(FULL_ARI_MATRIX, "Índice da matriz ARI deve ser config_id")
        if list(matrix.index) != expected_names or list(matrix.columns) != expected_names:
            raise ArtifactSchemaError(
                FULL_ARI_MATRIX, "Linhas ou colunas da matriz ARI 13x13 incompatíveis com as partições full"
            )
        for col in matrix.columns:
            matrix[col] = _require_float_series(matrix[col], FULL_ARI_MATRIX, lo=-1.0, hi=1.0)

        values = matrix.to_numpy(dtype="float64")
        if not np.allclose(values, values.T, rtol=0.0, atol=1e-12):
            raise ArtifactSchemaError(FULL_ARI_MATRIX, "Matriz ARI deve ser simétrica")
        if not np.allclose(np.diag(values), 1.0, rtol=0.0, atol=1e-12):
            raise ArtifactSchemaError(FULL_ARI_MATRIX, "Diagonal da matriz ARI deve ser igual a 1.0")

        full_pairs = concordance.loc[concordance["comparison_scope"].eq("full")]
        for row in full_pairs.itertuples(index=False):
            cell = matrix.at[row.config_a, row.config_b]
            if not np.isclose(cell, float(row.ari), rtol=0.0, atol=1e-12):
                raise ArtifactIntegrityError(
                    FULL_ARI_MATRIX, f"ARI de ({row.config_a}, {row.config_b}) diverge de partition_concordance.csv"
                )
        return matrix

    def _load_identical_partitions(self, checksum: str, concordance: pd.DataFrame) -> pd.DataFrame:
        frame = self._csv(IDENTICAL_PARTITIONS, checksum, IDENTICAL_PAIR_COLUMNS)
        if len(frame) != EXPECTED_IDENTICAL_PAIRS:
            raise ArtifactSchemaError(
                IDENTICAL_PARTITIONS, f"Esperados {EXPECTED_IDENTICAL_PAIRS} pares de partições idênticas"
            )
        for col in (
            "config_a", "config_b", "representation_a", "representation_b",
            "algorithm_a", "algorithm_b", "scope", "partition_signature",
        ):
            _require_text(frame[col], IDENTICAL_PARTITIONS)
        for col in ("n_articles", "grouped_articles", "noise_articles", "n_clusters"):
            frame[col] = _require_int_series(frame[col], IDENTICAL_PARTITIONS)
        frame["exact_label_match"] = _require_bool_series(frame["exact_label_match"], IDENTICAL_PARTITIONS)
        frame["coverage_pct"] = _require_float_series(
            frame["coverage_pct"], IDENTICAL_PARTITIONS, lo=0.0, hi=100.0
        )
        frame["ari"] = _require_float_series(frame["ari"], IDENTICAL_PARTITIONS, lo=1.0, hi=1.0)

        if not frame["partition_signature"].str.fullmatch(r"[0-9a-f]{64}").all():
            raise ArtifactSchemaError(IDENTICAL_PARTITIONS, "partition_signature deve ser um SHA-256 válido")
        pairs = tuple(zip(frame["config_a"], frame["config_b"], strict=True))
        if pairs != EXPECTED_IDENTICAL_PARTITION_PAIRS:
            raise ArtifactSchemaError(IDENTICAL_PARTITIONS, "Pares de partições idênticas inesperados")

        flagged = concordance.loc[concordance["identical_partition"]]
        flagged_pairs = tuple(zip(flagged["config_a"], flagged["config_b"], strict=True))
        if flagged_pairs != pairs:
            raise ArtifactIntegrityError(
                IDENTICAL_PARTITIONS, "Pares idênticos divergem de partition_concordance.csv"
            )
        return frame

    def _load_supplementary_csv(
        self,
        artifact: str,
        checksum: str,
        unavailable: dict[str, str],
    ) -> pd.DataFrame | None:
        try:
            frame = self._csv(artifact, checksum, _SUPPLEMENTARY_COLUMNS[artifact])
        except ArtifactMissingError as exc:
            unavailable[artifact] = str(exc)
            return None

        if artifact in (BGE_KMEANS_METRICS, TFIDF_K_SENSITIVITY):
            frame["k"] = _require_int_series(frame["k"], artifact)
            if tuple(frame["k"]) != EXPECTED_K_SWEEP_VALUES:
                raise ArtifactSchemaError(artifact, "Varredura de k deve cobrir k=2..15 em ordem")
            frame["silhouette"] = _require_float_series(frame["silhouette"], artifact, lo=-1.0, hi=1.0)
            frame["inertia"] = _require_float_series(frame["inertia"], artifact, lo=0.0, strict_lo=True)
            frame["min_cluster_size"] = _require_int_series(frame["min_cluster_size"], artifact)
            frame["max_cluster_size"] = _require_int_series(frame["max_cluster_size"], artifact)
            if not ((frame["min_cluster_size"] >= 1) & (frame["min_cluster_size"] <= frame["max_cluster_size"])).all():
                raise ArtifactSchemaError(artifact, "Tamanhos de cluster inválidos na varredura de k")
            if artifact == BGE_KMEANS_METRICS:
                frame["davies_bouldin"] = _require_float_series(
                    frame["davies_bouldin"], artifact, lo=0.0, strict_lo=True
                )
                frame["calinski_harabasz"] = _require_float_series(
                    frame["calinski_harabasz"], artifact, lo=0.0, strict_lo=True
                )
            else:
                frame["largest_cluster_pct"] = _require_float_series(
                    frame["largest_cluster_pct"], artifact, lo=0.0, hi=100.0, strict_lo=True
                )

        elif artifact in (BGE_KMEANS_STABILITY, TFIDF_STABILITY):
            frame["k"] = _require_int_series(frame["k"], artifact)
            expected_k = (5, 7, 8, 9) if artifact == BGE_KMEANS_STABILITY else (5, 8, 13)
            if tuple(frame["k"]) != expected_k:
                raise ArtifactSchemaError(artifact, f"Valores de k inesperados em {artifact}")
            for col in ("ari_mean", "ari_min", "ari_max"):
                frame[col] = _require_float_series(frame[col], artifact, lo=-1.0, hi=1.0)
            frame["ari_std"] = _require_float_series(frame["ari_std"], artifact, lo=0.0, hi=1.0)

        elif artifact == BGE_AGGLOMERATIVE_METRICS:
            _require_text(frame["linkage"], artifact)
            _require_text(frame["metric"], artifact)
            if tuple(frame["linkage"]) != ("average", "complete", "ward"):
                raise ArtifactSchemaError(artifact, "Linkages inesperados em agglomerative_metrics.csv")
            frame["silhouette"] = _require_float_series(frame["silhouette"], artifact, lo=-1.0, hi=1.0)
            frame["davies_bouldin"] = _require_float_series(
                frame["davies_bouldin"], artifact, lo=0.0, strict_lo=True
            )
            frame["calinski_harabasz"] = _require_float_series(
                frame["calinski_harabasz"], artifact, lo=0.0, strict_lo=True
            )
            frame["ari_vs_kmeans"] = _require_float_series(frame["ari_vs_kmeans"], artifact, lo=-1.0, hi=1.0)
            frame["min_cluster_size"] = _require_int_series(frame["min_cluster_size"], artifact)
            frame["max_cluster_size"] = _require_int_series(frame["max_cluster_size"], artifact)
            frame["largest_cluster_pct"] = _require_float_series(
                frame["largest_cluster_pct"], artifact, lo=0.0, hi=100.0, strict_lo=True
            )

        elif artifact == BGE_HDBSCAN_EOM_METRICS:
            if len(frame) != 9:
                raise ArtifactSchemaError(artifact, "Esperadas 9 configurações em hdbscan_eom_metrics.csv")
            for col in (
                "min_cluster_size", "min_samples", "n_clusters",
                "grouped_articles", "noise_articles",
                "min_cluster_size_found", "max_cluster_size_found",
            ):
                frame[col] = _require_int_series(frame[col], artifact)
            frame["noise_pct"] = _require_float_series(frame["noise_pct"], artifact, lo=0.0, hi=100.0)
            frame["mean_membership_probability"] = _require_float_series(
                frame["mean_membership_probability"], artifact, lo=0.0, hi=1.0
            )
            if not (frame["grouped_articles"] + frame["noise_articles"] == CORPUS_SIZE).all():
                raise ArtifactSchemaError(artifact, "grouped_articles + noise_articles diverge de 5000")

        elif artifact == BGE_HDBSCAN_LEAF_METRICS:
            if len(frame) != 2:
                raise ArtifactSchemaError(artifact, "Esperadas 2 configurações em hdbscan_leaf_metrics.csv")
            for col in ("min_cluster_size", "min_samples", "n_clusters", "grouped_articles", "min_size", "max_size"):
                frame[col] = _require_int_series(frame[col], artifact)
            frame["coverage_pct"] = _require_float_series(frame["coverage_pct"], artifact, lo=0.0, hi=100.0)
            frame["largest_cluster_pct_total"] = _require_float_series(
                frame["largest_cluster_pct_total"], artifact, lo=0.0, hi=100.0, strict_lo=True
            )
            frame["silhouette_grouped_only"] = _require_float_series(
                frame["silhouette_grouped_only"], artifact, lo=-1.0, hi=1.0
            )

        elif artifact == TFIDF_PARAMETER_SENSITIVITY:
            if len(frame) != 4:
                raise ArtifactSchemaError(artifact, "Esperadas 4 configurações em tfidf_parameter_sensitivity.csv")
            _require_text(frame["config"], artifact)
            _require_text(frame["ngram_range"], artifact)
            if not frame["config"].is_unique:
                raise ArtifactSchemaError(artifact, "config duplicado em tfidf_parameter_sensitivity.csv")
            for col in ("max_features", "min_df", "actual_features", "min_cluster_size", "max_cluster_size"):
                frame[col] = _require_int_series(frame[col], artifact)
            frame["silhouette"] = _require_float_series(frame["silhouette"], artifact, lo=-1.0, hi=1.0)
            frame["inertia"] = _require_float_series(frame["inertia"], artifact, lo=0.0, strict_lo=True)
            frame["largest_cluster_pct"] = _require_float_series(
                frame["largest_cluster_pct"], artifact, lo=0.0, hi=100.0, strict_lo=True
            )

        elif artifact == TFIDF_FINAL_CANDIDATES:
            frame["k"] = _require_int_series(frame["k"], artifact)
            if tuple(frame["k"]) != (5, 8, 13):
                raise ArtifactSchemaError(artifact, "Candidatos TF-IDF devem corresponder a k=(5, 8, 13)")
            frame["silhouette"] = _require_float_series(frame["silhouette"], artifact, lo=-1.0, hi=1.0)
            frame["ari_mean"] = _require_float_series(frame["ari_mean"], artifact, lo=-1.0, hi=1.0)
            frame["ari_min"] = _require_float_series(frame["ari_min"], artifact, lo=-1.0, hi=1.0)
            frame["min_cluster_size"] = _require_int_series(frame["min_cluster_size"], artifact)
            frame["max_cluster_size"] = _require_int_series(frame["max_cluster_size"], artifact)
            frame["largest_cluster_pct"] = _require_float_series(
                frame["largest_cluster_pct"], artifact, lo=0.0, hi=100.0, strict_lo=True
            )

        return frame

    def _load_supplementary(
        self,
        eval_manifest: dict,
        tfidf_manifest: dict | None,
    ) -> SupplementaryExperiments:
        inputs = eval_manifest["inputs_sha256"]
        unavailable: dict[str, str] = {}

        loaded: dict[str, pd.DataFrame | None] = {}
        for artifact in (
            BGE_KMEANS_METRICS,
            BGE_KMEANS_STABILITY,
            BGE_AGGLOMERATIVE_METRICS,
            BGE_HDBSCAN_EOM_METRICS,
            BGE_HDBSCAN_LEAF_METRICS,
            TFIDF_K_SENSITIVITY,
            TFIDF_FINAL_CANDIDATES,
            TFIDF_STABILITY,
        ):
            checksum = self._checksum(inputs, artifact, EVALUATION_MANIFEST)
            loaded[artifact] = self._load_supplementary_csv(artifact, checksum, unavailable)

        if tfidf_manifest is None:
            unavailable[TFIDF_PARAMETER_SENSITIVITY] = (
                f"{TFIDF_MANIFEST}: Manifesto ausente para validar {TFIDF_PARAMETER_SENSITIVITY}"
            )
            loaded[TFIDF_PARAMETER_SENSITIVITY] = None
        else:
            param_checksum = self._checksum(
                tfidf_manifest["files_sha256"],
                Path(TFIDF_PARAMETER_SENSITIVITY).name,
                TFIDF_MANIFEST,
            )
            loaded[TFIDF_PARAMETER_SENSITIVITY] = self._load_supplementary_csv(
                TFIDF_PARAMETER_SENSITIVITY, param_checksum, unavailable
            )

        return SupplementaryExperiments(
            bge_kmeans_metrics=loaded[BGE_KMEANS_METRICS],
            bge_kmeans_stability=loaded[BGE_KMEANS_STABILITY],
            bge_agglomerative_metrics=loaded[BGE_AGGLOMERATIVE_METRICS],
            bge_hdbscan_eom_metrics=loaded[BGE_HDBSCAN_EOM_METRICS],
            bge_hdbscan_leaf_metrics=loaded[BGE_HDBSCAN_LEAF_METRICS],
            tfidf_k_sensitivity=loaded[TFIDF_K_SENSITIVITY],
            tfidf_parameter_sensitivity=loaded[TFIDF_PARAMETER_SENSITIVITY],
            tfidf_final_candidates=loaded[TFIDF_FINAL_CANDIDATES],
            tfidf_stability=loaded[TFIDF_STABILITY],
            unavailable=MappingProxyType(unavailable),
        )

    def load_experiments_bundle(self) -> ExperimentsBundle:
        """Lê e valida os artefatos consolidados e complementares de ML Experiments."""
        eval_manifest, _, tfidf_manifest = self._load_verified_manifests()
        provenance = self._build_provenance(eval_manifest)
        files_sha256 = eval_manifest["files_sha256"]

        evaluation_metrics = self._load_evaluation_metrics(
            self._checksum(files_sha256, Path(EVALUATION_METRICS).name, EVALUATION_MANIFEST)
        )
        seed_stability = self._load_seed_stability(
            self._checksum(files_sha256, Path(SEED_STABILITY).name, EVALUATION_MANIFEST)
        )
        partition_concordance = self._load_partition_concordance(
            self._checksum(files_sha256, Path(PARTITION_CONCORDANCE).name, EVALUATION_MANIFEST)
        )
        full_ari_matrix = self._load_full_ari_matrix(
            self._checksum(files_sha256, Path(FULL_ARI_MATRIX).name, EVALUATION_MANIFEST),
            partition_concordance,
        )
        identical_partitions = self._load_identical_partitions(
            self._checksum(files_sha256, Path(IDENTICAL_PARTITIONS).name, EVALUATION_MANIFEST),
            partition_concordance,
        )
        supplementary = self._load_supplementary(eval_manifest, tfidf_manifest)

        return ExperimentsBundle(
            evaluation_metrics=evaluation_metrics,
            seed_stability=seed_stability,
            partition_concordance=partition_concordance,
            full_ari_matrix=full_ari_matrix,
            identical_partitions=identical_partitions,
            provenance=provenance,
            supplementary=supplementary,
        )
