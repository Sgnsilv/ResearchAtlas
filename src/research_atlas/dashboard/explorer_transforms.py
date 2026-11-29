"""Seleção de partições e recortes sobre as coordenadas UMAP publicadas."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import pandas as pd

from research_atlas.dashboard.explorer_loaders import CLUSTER_CONFIGURATIONS, NOISE_LABEL
from research_atlas.dashboard.loaders import AREA, ID, YEAR, _align_by_id
from research_atlas.dashboard.transforms import CorpusFilters, filter_corpus
from research_atlas.evaluation.metrics import MAX_CLUSTER_SHARE

LABEL = "cluster"


class ConfigurationUnavailableError(ValueError):
    """A configuração não está disponível no conjunto de atribuições carregado."""


@dataclass(frozen=True)
class ExplorerSlice:
    articles: pd.DataFrame
    visible: pd.DataFrame
    article_count: int
    grouped_count: int
    noise_count: int
    sampling_count: int

    @property
    def coverage(self) -> float | None:
        """Fração agrupada no recorte completo, antes de ocultar ruído."""
        return self.grouped_count / self.article_count if self.article_count else None


def align_projection(corpus: pd.DataFrame, projection: pd.DataFrame) -> pd.DataFrame:
    """Junta as coordenadas ao corpus validado por ID, mantendo sua ordem."""
    coordinates = _align_by_id(corpus, projection[[ID, "x", "y"]], "Projeção UMAP")
    return corpus.join(coordinates)


def observed_labels(corpus: pd.DataFrame, configuration: str) -> tuple[int, ...]:
    if configuration not in CLUSTER_CONFIGURATIONS or configuration not in corpus:
        raise ConfigurationUnavailableError(configuration)
    return tuple(sorted(corpus[configuration].dropna().unique().tolist()))


def dominant_cluster(corpus: pd.DataFrame, configuration: str) -> tuple[int, int, int] | None:
    """Sinaliza concentração no corpus integral usando o limiar publicado."""
    if configuration != "agglomerative_average_k8":
        return None
    counts = corpus[configuration].value_counts()
    if not counts.empty and counts.iloc[0] / len(corpus) > MAX_CLUSTER_SHARE:
        return int(counts.index[0]), int(counts.iloc[0]), len(corpus)
    return None


def slice_projection(
    corpus: pd.DataFrame,
    configuration: str,
    *,
    filters: CorpusFilters = CorpusFilters(),
    labels: Sequence[int] | None = None,
    hide_noise: bool = False,
) -> ExplorerSlice:
    """Aplica ano, estrato e rótulos da configuração sobre os mesmos artigos."""
    allowed = observed_labels(corpus, configuration)
    if filters.clusters is not None:
        raise ValueError("Use labels para filtrar a partição selecionada no Explorer")
    if labels is not None and any(
        isinstance(label, bool) or not isinstance(label, Integral) or label not in allowed
        for label in labels
    ):
        raise ValueError(f"Rótulo fora da configuração {configuration}")

    sampled = filter_corpus(corpus[[ID, YEAR, AREA, "title", "x", "y", configuration]], filters)
    labeled = sampled.rename(columns={configuration: LABEL}).dropna(subset=LABEL)
    if labels is not None:
        labeled = labeled.loc[labeled[LABEL].isin(labels)]

    noise = labeled[LABEL].eq(NOISE_LABEL)
    noise_count = int(noise.sum())
    return ExplorerSlice(
        articles=labeled,
        visible=labeled.loc[~noise] if hide_noise else labeled,
        article_count=len(labeled),
        grouped_count=len(labeled) - noise_count,
        noise_count=noise_count,
        sampling_count=len(sampled),
    )
