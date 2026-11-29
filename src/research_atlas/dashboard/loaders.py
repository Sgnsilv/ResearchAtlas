"""Leitura local dos artefatos versionados usados na visão geral."""

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pandas.api.types import is_integer_dtype, is_string_dtype

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ID = "openalex_id"
AREA = "sampling_area"
YEAR = "publication_year"
REFERENCE_PARTITION = "kmeans_k8"

DATASET = "dataset_selected.parquet"
ASSIGNMENTS = "clustering/v1/cluster_assignments.parquet"
DATASET_MANIFEST = "embeddings/bge-small-en-v1.5-v1/manifest.json"
CLUSTER_MANIFEST = "clustering/v1/manifest.json"
EVALUATION_MANIFEST = "evaluation/v1/manifest.json"
INTERPRETATION_MANIFEST = "interpretation/v1/manifest.json"

DATASET_REPORT = "dataset_report.json"
EVALUATION_METRICS = "evaluation/v1/evaluation_metrics.csv"
BRIDGE_SUMMARY = "interpretation/v1/bridge_summary.json"
VALIDATION_SUMMARY = "interpretation/v1/validation_summary.json"

_CSV_COLUMNS = {
    EVALUATION_METRICS: (
        "config_id", "scope", "coverage_pct", "silhouette", "silhouette_metric",
        "silhouette_sample_size",
    ),
    "interpretation/v1/cluster_composition.csv": (
        "cluster", "dimension", "size", "dominant_category", "purity",
        "entropy_norm", "mixture_signal",
    ),
    "interpretation/v1/characteristic_terms.csv": ("cluster", "rank", "term", "z_score"),
    "interpretation/v1/representative_articles.csv": (
        "cluster", ID, "title", YEAR, AREA, "criteria", "centroid_similarity",
    ),
    "interpretation/v1/openalex_topics.csv": (
        "cluster", "role", "level", "rank", "name", "n_articles",
        "share_of_cluster", "cluster_size",
    ),
}
_JSON_KEYS = {
    DATASET_REPORT: ("selected_total", "selected_per_area", "strata"),
    BRIDGE_SUMMARY: (
        "corpus_size", "candidates", "strong", "weak", "by_cluster_group",
        "signal_counts", "area_pairs", "s3_strong_by_cutoff",
    ),
    VALIDATION_SUMMARY: ("blocks", "method", "reviewers"),
}
_PUBLIC_AGGREGATES = frozenset(_CSV_COLUMNS.keys() | _JSON_KEYS.keys())
_ALLOWED = _PUBLIC_AGGREGATES | {
    DATASET, ASSIGNMENTS, DATASET_MANIFEST, CLUSTER_MANIFEST,
    EVALUATION_MANIFEST, INTERPRETATION_MANIFEST,
}


class DashboardDataError(Exception):
    """Falha de leitura com o caminho relativo do artefato afetado."""

    def __init__(self, artifact: str, detail: str):
        self.artifact = artifact
        super().__init__(f"{artifact}: {detail}")


class ArtifactMissingError(DashboardDataError):
    """Artefato ou manifesto obrigatório ausente."""


class ArtifactIntegrityError(DashboardDataError):
    """Falha de leitura, checksum ou consistência entre artefatos."""


class ArtifactSchemaError(DashboardDataError):
    """Estrutura, versão ou valores incompatíveis com o contrato."""


class UnauthorizedArtifactError(DashboardDataError):
    """Caminho fora da lista de leitura pública."""


def _require_keys(names: Iterable[str], required: tuple[str, ...], artifact: str) -> None:
    missing = set(required).difference(names)
    if missing:
        fields = ", ".join(sorted(missing))
        raise ArtifactSchemaError(artifact, f"Campos obrigatórios ausentes: {fields}")


def _require_text(series: pd.Series, artifact: str) -> None:
    if (
        not is_string_dtype(series)
        or series.isna().any()
        or series.str.strip().eq("").any()
    ):
        raise ArtifactSchemaError(artifact, f"{series.name} deve conter texto não vazio")


def _align_by_id(
    dataset: pd.DataFrame, rows: pd.DataFrame, artifact: str
) -> pd.DataFrame:
    """Alinha linhas com IDs já validados pelo leitor de Parquet."""
    indexed = rows.set_index(ID)
    if set(dataset[ID]) != set(indexed.index):
        raise ArtifactIntegrityError(artifact, "Conjunto de openalex_id divergente do dataset")

    aligned = indexed.loc[dataset[ID]].reset_index(drop=True)
    if AREA in aligned and not aligned[AREA].eq(dataset[AREA]).all():
        raise ArtifactIntegrityError(artifact, "sampling_area divergente do dataset")
    return aligned


class DashboardLoader:
    """Carrega dados abaixo de `data/processed` na raiz indicada."""

    _allowed_artifacts = frozenset(_ALLOWED)

    def __init__(self, project_root: Path = PROJECT_ROOT):
        self._processed = Path(project_root).resolve() / "data" / "processed"

    @contextmanager
    def _open(self, artifact: str, checksum: str | None = None) -> Iterator[BinaryIO]:
        if artifact not in self._allowed_artifacts:
            raise UnauthorizedArtifactError(artifact, "Artefato fora da lista permitida")

        path = self._processed / artifact
        try:
            if path.resolve() != path:
                raise UnauthorizedArtifactError(artifact, "Caminho redirecionado por link simbólico")
            with path.open("rb") as source:
                if checksum is not None:
                    if hashlib.file_digest(source, "sha256").hexdigest() != checksum:
                        raise ArtifactIntegrityError(artifact, "Checksum SHA-256 divergente")
                    source.seek(0)
                yield source
        except FileNotFoundError as exc:
            raise ArtifactMissingError(artifact, "Arquivo ausente") from exc
        except (OSError, RuntimeError) as exc:
            raise ArtifactIntegrityError(artifact, "Falha ao ler o arquivo") from exc

    def _json(
        self, artifact: str, required: tuple[str, ...], checksum: str | None = None
    ) -> dict:
        try:
            with self._open(artifact, checksum) as source:
                payload = json.load(source)
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise ArtifactIntegrityError(artifact, "JSON ilegível") from exc

        if not isinstance(payload, dict):
            raise ArtifactSchemaError(artifact, "Esperado um objeto JSON")
        _require_keys(payload, required, artifact)
        return payload

    def _manifest(
        self, artifact: str, required: tuple[str, ...], version_key: str = "version"
    ) -> dict:
        manifest = self._json(artifact, (*required, version_key))
        expected_version = 1 if version_key == "schema_version" else "1"
        version = manifest[version_key]
        if type(version) is not type(expected_version) or version != expected_version:
            raise ArtifactSchemaError(artifact, "Esperada a versão 1 do manifesto")
        return manifest

    @staticmethod
    def _checksum(checksums: object, key: str, manifest: str) -> str:
        digest = checksums.get(key) if isinstance(checksums, dict) else None
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ArtifactSchemaError(manifest, f"SHA-256 ausente ou inválido para {key}")
        return digest

    def _parquet(
        self,
        artifact: str,
        checksum: str,
        columns: tuple[str, ...],
        optional: tuple[str, ...] = (),
    ) -> pd.DataFrame:
        try:
            with self._open(artifact, checksum) as source:
                parquet = pq.ParquetFile(source)
                names = parquet.schema_arrow.names
                if len(names) != len(set(names)):
                    raise ArtifactSchemaError(artifact, "Parquet contém nomes de colunas duplicados")
                _require_keys(names, columns, artifact)
                selected = [*columns, *(name for name in optional if name in names)]
                frame = parquet.read(columns=selected).to_pandas(ignore_metadata=True)
        except pa.ArrowException as exc:
            raise ArtifactIntegrityError(artifact, "Parquet ilegível") from exc

        _require_text(frame[ID], artifact)
        if not frame[ID].is_unique:
            raise ArtifactSchemaError(artifact, f"{ID} duplicado")
        if AREA in frame:
            _require_text(frame[AREA], artifact)
        return frame

    def _read_dataset(self, checksum: str, extra_columns: tuple[str, ...] = ()) -> pd.DataFrame:
        frame = self._parquet(DATASET, checksum, (ID, YEAR, AREA, *extra_columns))
        if not is_integer_dtype(frame[YEAR]) or frame[YEAR].isna().any():
            raise ArtifactSchemaError(DATASET, f"{YEAR} deve conter anos inteiros")
        return frame

    def load_dataset(self) -> pd.DataFrame:
        """Retorna um artigo por ID com ano de publicação e área de amostragem."""
        manifest = self._json(DATASET_MANIFEST, ("dataset_sha256",))
        checksum = self._checksum(manifest, "dataset_sha256", DATASET_MANIFEST)
        return self._read_dataset(checksum)

    def load_assignments(self) -> pd.DataFrame:
        """Retorna ID, rótulo kmeans_k8 e a área de amostragem, se disponível."""
        manifest = self._manifest(CLUSTER_MANIFEST, ("files_sha256",))
        checksum = self._checksum(manifest["files_sha256"], Path(ASSIGNMENTS).name, CLUSTER_MANIFEST)
        frame = self._parquet(ASSIGNMENTS, checksum, (ID, REFERENCE_PARTITION), (AREA,))
        labels = frame[REFERENCE_PARTITION]
        if not is_integer_dtype(labels) or not labels.isin(range(8)).all():
            raise ArtifactSchemaError(ASSIGNMENTS, "kmeans_k8 deve conter rótulos inteiros de 0 a 7")
        return frame

    def load_clustered_corpus(self) -> pd.DataFrame:
        """Retorna os artigos na ordem do dataset com a partição ligada por ID."""
        dataset = self.load_dataset()
        aligned = _align_by_id(dataset, self.load_assignments(), ASSIGNMENTS)
        return dataset.assign(**{REFERENCE_PARTITION: aligned[REFERENCE_PARTITION]})

    def load_public_aggregate(self, artifact: str) -> pd.DataFrame | dict:
        """Lê um agregado pelo caminho público exato relativo a `data/processed`."""
        if artifact not in _PUBLIC_AGGREGATES:
            raise UnauthorizedArtifactError(artifact, "Agregado fora da lista permitida")
        if artifact == DATASET_REPORT:
            return self._json(artifact, _JSON_KEYS[artifact])

        if artifact == EVALUATION_METRICS:
            manifest_path = EVALUATION_MANIFEST
            manifest = self._manifest(manifest_path, ("files_sha256",))
            checksums = manifest["files_sha256"]
        else:
            manifest_path = INTERPRETATION_MANIFEST
            manifest = self._manifest(manifest_path, ("partition", "output_sha256"), "schema_version")
            if manifest["partition"] != REFERENCE_PARTITION:
                raise ArtifactSchemaError(manifest_path, "Partição incompatível com a visão geral")
            checksums = manifest["output_sha256"]
        checksum = self._checksum(checksums, Path(artifact).name, manifest_path)

        if artifact in _JSON_KEYS:
            return self._json(artifact, _JSON_KEYS[artifact], checksum)

        try:
            with self._open(artifact, checksum) as source:
                frame = pd.read_csv(source)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as exc:
            raise ArtifactIntegrityError(artifact, "CSV ilegível") from exc
        _require_keys(frame.columns, _CSV_COLUMNS[artifact], artifact)
        if artifact == EVALUATION_METRICS:
            frame = frame.loc[frame["config_id"].eq(REFERENCE_PARTITION)].reset_index(drop=True)
            if len(frame) != 1 or frame.at[0, "scope"] != "full":
                raise ArtifactSchemaError(artifact, "Esperada uma avaliação completa de kmeans_k8")
        return frame
