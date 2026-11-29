"""Gera uma projeção UMAP 2D versionada, a partir dos embeddings BGE v1."""

import argparse
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype

from research_atlas.dashboard.explorer_loaders import (
    BGE_EMBEDDINGS,
    BGE_METADATA,
    CORPUS_SIZE,
    PROJECTION,
    PROJECTION_INPUTS,
    PROJECTION_MANIFEST,
)
from research_atlas.dashboard.loaders import (
    DATASET,
    DATASET_MANIFEST,
    ID,
    INTERPRETATION_MANIFEST,
    PROJECT_ROOT,
    ArtifactIntegrityError,
    ArtifactSchemaError,
    DashboardLoader,
    _align_by_id,
)
from research_atlas.evaluation.pipeline import sha256_file, validate_order

UMAP_PARAMETERS = {
    "n_components": 2,
    "metric": "cosine",
    "output_metric": "euclidean",
    "n_neighbors": 30,
    "min_dist": 0.15,
    "spread": 1.0,
    "init": "spectral",
    "n_epochs": 500,
    "random_state": 42,
    "n_jobs": 1,
    "compatibility_layout": True,
    "nearest_neighbor_backend": "pynndescent",
}
REPRODUCIBILITY_ATOL = 1e-6
REPRODUCIBILITY_RTOL = 0.0
_EXPECTED_SHAPE = (CORPUS_SIZE, 384)
_LIBRARIES = (
    "umap-learn", "numpy", "scipy", "numba", "llvmlite", "pynndescent",
    "scikit-learn", "pandas", "pyarrow", "threadpoolctl",
)


@dataclass(frozen=True)
class ProjectionInputs:
    embeddings: np.ndarray
    ids: pd.Series
    checksums: dict[str, str]


class _ProjectionSource(DashboardLoader):
    _allowed_artifacts = frozenset((*PROJECTION_INPUTS, INTERPRETATION_MANIFEST))

    def load(self, expected_shape: tuple[int, int]) -> ProjectionInputs:
        reference = self._manifest(
            INTERPRETATION_MANIFEST, ("input_sha256",), "schema_version",
        )
        checksums = {
            name: self._checksum(reference["input_sha256"], name, INTERPRETATION_MANIFEST)
            for name in PROJECTION_INPUTS
        }
        bge = self._json(
            DATASET_MANIFEST,
            ("article_count", "embedding_dimension", "embedding_dtype",
             "embedding_file_sha256", "dataset_sha256"),
            checksums[DATASET_MANIFEST],
        )
        count, dimensions = expected_shape
        if (bge["article_count"], bge["embedding_dimension"], bge["embedding_dtype"]) != (
            count, dimensions, "float32",
        ):
            raise ArtifactSchemaError(DATASET_MANIFEST, "Dimensões ou dtype BGE incompatíveis")
        if (
            bge["embedding_file_sha256"] != checksums[BGE_EMBEDDINGS]
            or bge["dataset_sha256"] != checksums[DATASET]
        ):
            raise ArtifactIntegrityError(DATASET_MANIFEST, "Hashes divergentes do manifesto público")

        metadata = self._parquet(BGE_METADATA, checksums[BGE_METADATA], (ID, "embedding_index"))
        if not is_integer_dtype(metadata["embedding_index"]):
            raise ArtifactSchemaError(BGE_METADATA, "embedding_index deve conter inteiros")
        try:
            validate_order(metadata, count)
        except ValueError as error:
            raise ArtifactIntegrityError(BGE_METADATA, str(error)) from error
        articles = self._parquet(DATASET, checksums[DATASET], (ID,))
        _align_by_id(articles, metadata, BGE_METADATA)

        try:
            with self._open(BGE_EMBEDDINGS, checksums[BGE_EMBEDDINGS]) as source:
                embeddings = np.load(source, allow_pickle=False)
        except (ValueError, EOFError) as error:
            raise ArtifactIntegrityError(BGE_EMBEDDINGS, "Matriz NPY ilegível") from error
        if (
            not isinstance(embeddings, np.ndarray)
            or embeddings.shape != expected_shape
            or embeddings.dtype != np.dtype("float32")
        ):
            raise ArtifactSchemaError(BGE_EMBEDDINGS, "Esperada matriz float32 com o formato do manifesto")
        if not np.isfinite(embeddings).all() or not np.any(embeddings, axis=1).all():
            raise ArtifactSchemaError(BGE_EMBEDDINGS, "Matriz contém vetores não finitos ou nulos")

        return ProjectionInputs(embeddings, metadata[ID], checksums)


def _fit_umap(
    embeddings: np.ndarray, parameters: dict
) -> tuple[np.ndarray, dict]:
    try:
        from umap import UMAP
    except ModuleNotFoundError as error:
        if error.name != "umap":
            raise
        raise RuntimeError("Instale o grupo projection com uv sync --locked --group projection") from error
    from threadpoolctl import threadpool_limits

    reducer = UMAP(**parameters)
    with threadpool_limits(limits=1):
        points = reducer.fit_transform(embeddings)
    effective = reducer.get_params(deep=False)
    if any(effective[key] != value for key, value in parameters.items()):
        raise RuntimeError("O UMAP alterou os parâmetros solicitados")
    return points, effective


def _coordinates(ids: pd.Series, points: np.ndarray) -> pd.DataFrame:
    if (
        points.shape != (len(ids), 2)
        or not np.issubdtype(points.dtype, np.floating)
        or not np.isfinite(points).all()
    ):
        raise ArtifactSchemaError(PROJECTION, "Esperadas duas coordenadas finitas por artigo")
    return pd.DataFrame({ID: ids, "x": points[:, 0], "y": points[:, 1]})


def _publish_package(
    output_dir: Path, coordinates: pd.DataFrame, manifest: dict
) -> None:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".bge-umap-") as temporary:
        staging = Path(temporary) / "package"
        staging.mkdir()
        path = staging / Path(PROJECTION).name
        coordinates.to_parquet(path, index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(path), coordinates)

        payload = {**manifest, "output_sha256": {path.name: sha256_file(path)}}
        (staging / Path(PROJECTION_MANIFEST).name).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
        staging.rename(output_dir)


def export_projection(project_root: Path, output_dir: Path) -> float:
    """Publica um diretório novo após validar os insumos e retorna o tempo do UMAP."""
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Use um diretório de saída novo: {output_dir}")

    inputs = _ProjectionSource(project_root).load(_EXPECTED_SHAPE)
    started = perf_counter()
    points, effective = _fit_umap(inputs.embeddings, UMAP_PARAMETERS)
    elapsed = perf_counter() - started
    coordinates = _coordinates(inputs.ids, points)
    manifest = {
        "schema_version": 1,
        "article_count": len(coordinates),
        "input_sha256": inputs.checksums,
        "parameters": effective,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{name: version(name) for name in _LIBRARIES},
        },
        "reproducibility": {"atol": REPRODUCIBILITY_ATOL, "rtol": REPRODUCIBILITY_RTOL},
    }
    _publish_package(output_dir, coordinates, manifest)
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.project_root / "data" / "processed" / Path(PROJECTION).parent
    elapsed = export_projection(args.project_root, output_dir)
    print(f"Projeção publicada em {output_dir} (execução UMAP: {elapsed:.2f} s)")


if __name__ == "__main__":
    main()
