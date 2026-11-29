"""Contratos de leitura do Cluster Explorer para os artefatos públicos v1."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype, is_string_dtype

from research_atlas.dashboard.loaders import (
    AREA,
    ASSIGNMENTS,
    CLUSTER_MANIFEST,
    DATASET,
    DATASET_MANIFEST,
    ID,
    ArtifactIntegrityError,
    ArtifactSchemaError,
    DashboardLoader,
    _align_by_id,
    _require_text,
)

CORPUS_SIZE = 5000
NOISE_LABEL = -1
BGE_EMBEDDINGS = "embeddings/bge-small-en-v1.5-v1/embeddings.npy"
BGE_METADATA = "embeddings/bge-small-en-v1.5-v1/metadata.parquet"
PROJECTION = "projections/bge-umap-v1/coordinates.parquet"
PROJECTION_MANIFEST = "projections/bge-umap-v1/manifest.json"
PROJECTION_INPUTS = (DATASET, DATASET_MANIFEST, BGE_EMBEDDINGS, BGE_METADATA)

_DETAIL_COLUMNS = ("title", "doi", "primary_topic_name", "abstract")
_HDBSCAN_PARAMETERS = {
    "eom": (
        (20, 5), (20, 10), (30, 5), (30, 10), (50, 5),
        (50, 10), (50, 20), (100, 5), (100, 10),
    ),
    "leaf": ((20, 5), (50, 5)),
}


@dataclass(frozen=True)
class ClusterConfiguration:
    algorithm: str
    k: int | None = None
    linkage: str | None = None
    selection_method: str | None = None
    min_cluster_size: int | None = None
    min_samples: int | None = None


CLUSTER_CONFIGURATIONS = MappingProxyType({
    **{f"kmeans_k{k}": ClusterConfiguration("kmeans", k=k) for k in (5, 7, 8, 9)},
    **{
        f"agglomerative_{linkage}_k8": ClusterConfiguration("agglomerative", k=8, linkage=linkage)
        for linkage in ("average", "complete", "ward")
    },
    **{
        f"hdbscan_{method}_mcs{size}_ms{samples}": ClusterConfiguration(
            "hdbscan", selection_method=method, min_cluster_size=size, min_samples=samples,
        )
        for method, pairs in _HDBSCAN_PARAMETERS.items()
        for size, samples in pairs
    },
})


def _require_corpus_size(count: object, artifact: str) -> None:
    if type(count) is not int or count != CORPUS_SIZE:
        raise ArtifactIntegrityError(artifact, f"Esperados {CORPUS_SIZE} artigos no corpus v1")


def _validate_labels(labels: pd.Series, config: ClusterConfiguration) -> None:
    if not is_integer_dtype(labels) or labels.isna().any():
        raise ArtifactSchemaError(ASSIGNMENTS, f"{labels.name} deve conter rótulos inteiros")

    groups = set(labels.unique())
    if config.algorithm == "hdbscan":
        groups.discard(NOISE_LABEL)
    expected_groups = config.k if config.k is not None else len(groups)
    if groups != set(range(expected_groups)):
        raise ArtifactSchemaError(ASSIGNMENTS, f"Rótulos incompatíveis com {labels.name}")


class ExplorerLoader(DashboardLoader):
    """Reusa a leitura verificada da Home com uma lista própria de artefatos."""

    _allowed_artifacts = frozenset({
        DATASET, DATASET_MANIFEST, ASSIGNMENTS, CLUSTER_MANIFEST,
        PROJECTION, PROJECTION_MANIFEST, BGE_METADATA,
    })

    def _embedding_manifest(self, checksum: str | None = None) -> dict:
        manifest = self._json(
            DATASET_MANIFEST, ("article_count", "dataset_sha256", "embedding_file_sha256"), checksum,
        )
        _require_corpus_size(manifest["article_count"], DATASET_MANIFEST)
        return manifest

    def load_dataset(self) -> pd.DataFrame:
        """Retorna metadados públicos e article_url, com DOI ou o link OpenAlex."""
        manifest = self._embedding_manifest()
        checksum = self._checksum(manifest, "dataset_sha256", DATASET_MANIFEST)
        articles = self._read_dataset(checksum, _DETAIL_COLUMNS)
        _require_corpus_size(len(articles), DATASET)
        _require_text(articles["title"], DATASET)
        if not articles[ID].str.fullmatch(r"https://openalex\.org/W[0-9]+").all():
            raise ArtifactSchemaError(DATASET, "openalex_id deve ser um URL canônico OpenAlex")

        doi = articles["doi"].dropna()
        if not doi.empty and (
            not is_string_dtype(doi) or not doi.str.fullmatch(r"https://doi\.org/\S+").all()
        ):
            raise ArtifactSchemaError(DATASET, "DOI deve ser um URL doi.org ou estar ausente")
        return articles.assign(article_url=articles["doi"].fillna(articles[ID]))

    def load_assignments(self) -> pd.DataFrame:
        """Lê e valida as 18 configurações publicadas e o estrato de cada ID."""
        bge = self._embedding_manifest()
        manifest = self._manifest(
            CLUSTER_MANIFEST, ("dataset_articles", "embedding_sha256", "files_sha256"),
        )
        _require_corpus_size(manifest["dataset_articles"], CLUSTER_MANIFEST)
        bge_hash = self._checksum(bge, "embedding_file_sha256", DATASET_MANIFEST)
        if self._checksum(manifest, "embedding_sha256", CLUSTER_MANIFEST) != bge_hash:
            raise ArtifactIntegrityError(CLUSTER_MANIFEST, "Embedding divergente entre manifestos")

        checksum = self._checksum(manifest["files_sha256"], Path(ASSIGNMENTS).name, CLUSTER_MANIFEST)
        assignments = self._parquet(ASSIGNMENTS, checksum, (ID, AREA, *CLUSTER_CONFIGURATIONS))
        _require_corpus_size(len(assignments), ASSIGNMENTS)
        for name, configuration in CLUSTER_CONFIGURATIONS.items():
            _validate_labels(assignments[name], configuration)
        return assignments

    def load_clustered_corpus(self) -> pd.DataFrame:
        """Retorna uma linha por artigo com metadados e as partições alinhadas por ID."""
        articles = self.load_dataset()
        partitions = _align_by_id(articles, self.load_assignments(), ASSIGNMENTS)
        return articles.join(partitions.drop(columns=AREA))

    def load_projection(self) -> pd.DataFrame:
        """Valida o pacote 2D e retorna openalex_id, x e y em ordem do corpus.

        A proveniência da matriz é conferida pelo hash no manifesto BGE.
        O leitor interativo não precisa abrir a matriz de embeddings.
        """
        manifest = self._manifest(
            PROJECTION_MANIFEST,
            ("article_count", "parameters", "input_sha256", "output_sha256"),
            "schema_version",
        )
        _require_corpus_size(manifest["article_count"], PROJECTION_MANIFEST)
        parameters = manifest["parameters"]
        dimensions = parameters.get("n_components") if isinstance(parameters, dict) else None
        if type(dimensions) is not int or dimensions != 2:
            raise ArtifactSchemaError(PROJECTION_MANIFEST, "Esperada projeção com duas dimensões")

        inputs = {
            name: self._checksum(manifest["input_sha256"], name, PROJECTION_MANIFEST)
            for name in PROJECTION_INPUTS
        }
        checksum = self._checksum(
            manifest["output_sha256"], Path(PROJECTION).name, PROJECTION_MANIFEST,
        )
        coordinates = self._parquet(PROJECTION, checksum, (ID, "x", "y"))
        for column in ("x", "y"):
            values = coordinates[column]
            if not (is_float_dtype(values) or is_integer_dtype(values)) or not np.isfinite(
                values.to_numpy(dtype="float64", na_value=np.nan)
            ).all():
                raise ArtifactSchemaError(PROJECTION, f"{column} deve conter coordenadas finitas")

        bge = self._embedding_manifest(inputs[DATASET_MANIFEST])
        references = {
            DATASET: self._checksum(bge, "dataset_sha256", DATASET_MANIFEST),
            BGE_EMBEDDINGS: self._checksum(bge, "embedding_file_sha256", DATASET_MANIFEST),
        }
        if any(inputs[name] != digest for name, digest in references.items()):
            raise ArtifactIntegrityError(PROJECTION_MANIFEST, "Entradas divergentes do manifesto BGE")
        with self._open(BGE_METADATA, inputs[BGE_METADATA]):
            pass  # O hash vincula a projeção aos metadados sem decodificar o Parquet.

        articles = self._read_dataset(inputs[DATASET])
        _require_corpus_size(len(articles), DATASET)
        return articles[[ID]].join(_align_by_id(articles, coordinates, PROJECTION))
