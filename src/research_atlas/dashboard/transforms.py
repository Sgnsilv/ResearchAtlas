"""Filtros e agregações descritivas para o corpus do dashboard."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import pandas as pd

from research_atlas.dashboard.loaders import AREA, REFERENCE_PARTITION, YEAR
from research_atlas.data.dataset import AREAS, YEARS


def _selection(values: Sequence | None, name: str) -> tuple | None:
    if values is None:
        return None
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} deve ser uma sequência ou None")
    return tuple(values)


def _require_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} deve conter apenas inteiros")


@dataclass(frozen=True)
class CorpusFilters:
    """Seleções do corpus v1, normalizadas para tuplas.

    None libera a dimensão. Uma sequência vazia produz um recorte vazio.
    O intervalo de anos inclui os dois limites.
    """

    year_range: Sequence[int] | None = None
    sampling_areas: Sequence[str] | None = None
    clusters: Sequence[int] | None = None

    def __post_init__(self) -> None:
        years = _selection(self.year_range, "year_range")
        areas = _selection(self.sampling_areas, "sampling_areas")
        clusters = _selection(self.clusters, "clusters")

        if years:
            if len(years) != 2:
                raise ValueError("year_range deve conter o ano inicial e o final")
            start, end = years
            _require_integer(start, "year_range")
            _require_integer(end, "year_range")
            if start not in YEARS or end not in YEARS or start > end:
                raise ValueError(f"year_range deve ser crescente e estar entre {YEARS[0]} e {YEARS[-1]}")

        for area in areas or ():
            if not isinstance(area, str):
                raise TypeError("sampling_areas deve conter apenas textos")
            if area not in AREAS:
                raise ValueError(f"Área de amostragem inválida: {area!r}")

        for cluster in clusters or ():
            _require_integer(cluster, "clusters")
            if cluster not in range(8):
                raise ValueError(f"Rótulo de {REFERENCE_PARTITION} inválido: {cluster}")

        object.__setattr__(self, "year_range", years)
        object.__setattr__(self, "sampling_areas", areas)
        object.__setattr__(self, "clusters", clusters)


@dataclass(frozen=True)
class CorpusSummary:
    """Indicadores e tabelas produzidos a partir de um único recorte.

    Cada linha tem a contagem, seu denominador e o percentual (0 a 100).
    O denominador é o total do recorte nas distribuições e a quantidade
    de artigos no respectivo cluster na tabela de composição.
    """

    article_count: int
    year_count: int
    sampling_area_count: int
    cluster_count: int | None
    by_year: pd.DataFrame
    by_sampling_area: pd.DataFrame
    by_cluster: pd.DataFrame
    cluster_composition: pd.DataFrame


def filter_corpus(corpus: pd.DataFrame, filters: CorpusFilters = CorpusFilters()) -> pd.DataFrame:
    """Retorna uma cópia das linhas selecionadas na ordem do corpus validado.

    Recebe a saída de load_clustered_corpus ou load_dataset. Um filtro
    não vazio por cluster requer a coluna kmeans_k8.
    """
    if () in (filters.year_range, filters.sampling_areas, filters.clusters):
        return corpus.iloc[:0].copy()
    if filters.clusters and REFERENCE_PARTITION not in corpus:
        raise ValueError(f"O filtro por cluster requer a coluna {REFERENCE_PARTITION}")

    selected = pd.Series(True, index=corpus.index)
    if filters.year_range is not None:
        start, end = filters.year_range
        selected &= corpus[YEAR].between(start, end, inclusive="both")
    if filters.sampling_areas is not None:
        selected &= corpus[AREA].isin(filters.sampling_areas)
    if filters.clusters is not None:
        selected &= corpus[REFERENCE_PARTITION].isin(filters.clusters)
    return corpus.loc[selected].copy()


def _counts(corpus: pd.DataFrame, *dimensions: str) -> pd.DataFrame:
    return (
        corpus.groupby(list(dimensions), observed=True, sort=True)
        .size()
        .reset_index(name="article_count")
    )


def _with_percentages(table: pd.DataFrame, denominator: int | pd.Series) -> pd.DataFrame:
    return table.assign(
        denominator=denominator,
        percentage=table["article_count"].div(denominator).mul(100.0),
    )


def summarize_corpus(
    corpus: pd.DataFrame, filters: CorpusFilters = CorpusFilters()
) -> CorpusSummary:
    """Filtra uma vez e devolve as distribuições de categorias observadas.

    Quando o corpus não tem a partição, cluster_count é None e as tabelas
    por cluster ficam vazias. Com a partição e um recorte vazio, a contagem
    é zero. Todas as tabelas preservam suas colunas.
    """
    filtered = filter_corpus(corpus, filters)
    total = len(filtered)
    by_year = _with_percentages(_counts(filtered, YEAR), total)
    by_sampling_area = _with_percentages(_counts(filtered, AREA), total)

    has_partition = REFERENCE_PARTITION in filtered
    clustered = filtered
    if not has_partition:
        clustered = filtered.iloc[:0].assign(**{REFERENCE_PARTITION: pd.Series(dtype="int64")})

    by_cluster = _with_percentages(_counts(clustered, REFERENCE_PARTITION), total)
    composition = _counts(clustered, REFERENCE_PARTITION, AREA)
    cluster_totals = composition.groupby(REFERENCE_PARTITION, observed=True)["article_count"]
    composition = _with_percentages(composition, cluster_totals.transform("sum"))

    return CorpusSummary(
        article_count=total,
        year_count=len(by_year),
        sampling_area_count=len(by_sampling_area),
        cluster_count=len(by_cluster) if has_partition else None,
        by_year=by_year,
        by_sampling_area=by_sampling_area,
        by_cluster=by_cluster,
        cluster_composition=composition,
    )
