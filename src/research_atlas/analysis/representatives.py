"""Temas e artigos representativos dos clusters (Issue #09, Etapa 2).

Caracteriza os clusters de uma configuração (por padrão ``kmeans_k8``) com
quatro blocos de evidência, todos calculados sobre artefatos existentes e sem
nenhuma nova clusterização:

1. **Artigos representativos**: 5 mais próximos do centróide (cosseno), 3
   sorteados com semente fixa e até 2 de áreas minoritárias mais próximos do
   centróide.
2. **Termos característicos**: log-odds com prior informativo de Dirichlet
   (Monroe et al., 2008) sobre unigramas e bigramas de título e resumo.
3. **Tópicos OpenAlex**: campos, subcampos e tópicos mais frequentes,
   separando o tópico primário (``topics[0]``) dos secundários.
4. **Contrastes entre pares de clusters**: termos que distinguem um cluster
   de outro (ex.: dois clusters dominados pela mesma área).

Nenhum nome de cluster é atribuído automaticamente: os rankings são insumos
para inspeção humana e não constituem interpretação científica. Todas as
operações são lineares no número de artigos (nenhuma matriz de distâncias
``n x n``) e determinísticas. O módulo não escreve em ``data/processed/``.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

from research_atlas.analysis.composition import (
    NOISE_LABEL,
    PRIMARY_CONFIG,
    build_cluster_composition,
    load_composition_inputs,
)
from research_atlas.evaluation.pipeline import (
    PROCESSED_DIR,
    validate_ids,
    verify_sha256,
)
from research_atlas.features.tfidf import build_article_texts

SEED = 42

N_NEAREST = 5
N_RANDOM = 3
N_MINORITY = 2

NGRAM_RANGE = (1, 2)
MIN_DF = 5
MIN_CLUSTER_DOCS = 3
PRIOR_STRENGTH = 500.0
TOP_TERMS = 10
TERM_POOL = 50
TOKEN_PATTERN = r"(?u)\b[^\W\d_]{2,}\b"

TOP_TOPICS = 5

DEFAULT_PAIRS = ((0, 3), (1, 4), (7, 6))

CRITERION_NEAREST = "nearest_centroid"
CRITERION_MINORITY = "minority_area_nearest"
CRITERION_RANDOM = "random"
CRITERIA_ORDER = (CRITERION_NEAREST, CRITERION_MINORITY, CRITERION_RANDOM)

REPRESENTATIVE_COLUMNS = [
    "cluster",
    "openalex_id",
    "embedding_index",
    "title",
    "publication_year",
    "sampling_area",
    "openalex_field",
    "criteria",
    "centroid_similarity",
    "nearest_rank",
    "minority_rank",
    "is_random",
    "is_minority_area",
]

TERM_COLUMNS = [
    "cluster",
    "rank",
    "raw_rank",
    "term",
    "z_score",
    "log_odds",
    "cluster_docs",
    "cluster_doc_share",
    "rest_doc_share",
]

TOPIC_COLUMNS = [
    "cluster",
    "role",
    "level",
    "rank",
    "name",
    "n_articles",
    "share_of_cluster",
    "cluster_size",
]

TOPIC_LEVELS = ("topic", "subfield", "field")
TOPIC_ROLES = ("primary", "secondary")

LIMITATIONS = (
    "Termos: log-odds sobre presença binária por documento (não contagem de "
    "tokens), o que aproxima, mas não reproduz exatamente, o modelo "
    "multinomial de Monroe et al.; prior_strength e min_cluster_docs são "
    "heurísticas exploratórias.",
    "Termos: sem lematização (o vocabulário trata variantes como termos "
    "distintos); tokens apenas alfabéticos com 2 ou mais letras; stop words "
    "em inglês, e bigramas formados após a remoção das stop words.",
    "Termos: a poda de sobreposição remove termos cujas palavras (ignorando "
    "plural em 's') estão contidas em um termo mais bem ranqueado, mantendo "
    "derivações (ex.: 'structure' e 'structural') e bigramas que contêm um "
    "unigrama já listado; o ranking bruto fica em raw_rank.",
    "Termos: rankings por z-score indicam sobrerrepresentação relativa, não "
    "o assunto central nem a qualidade científica do cluster.",
    "Representantes: proximidade ao centróide mede tipicidade no espaço BGE, "
    "não relevância científica; os 3 artigos aleatórios são uma amostra "
    "mínima e não permitem estimar proporções.",
    "Representantes: 'área minoritária' significa qualquer sampling_area "
    "diferente da dominante do cluster, sem limiar de tamanho; um artigo "
    "isolado de outra área pode refletir apenas o estrato de coleta.",
    "OpenAlex: campos, subcampos e tópicos são classificações automáticas "
    "de metadados, não validação humana nem evidência de interdisciplinaridade; "
    "as participações de tópicos secundários não somam 100% (cada artigo "
    "tem até 2 tópicos secundários).",
    "Nenhum nome científico é atribuído automaticamente; nomes provisórios "
    "dependem de inspeção humana dos artigos.",
)


# --- carregamento -------------------------------------------------------------


def load_representative_inputs(
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Carrega artigos alinhados e embeddings, verificando integridade.

    Reutiliza o carregamento validado de ``composition.py`` (hashes, ordem,
    IDs e ``sampling_area``) e acrescenta título, resumo, ano, tópicos e
    embeddings (checksum SHA-256 do manifesto, formato e norma unitária).
    """
    processed_dir = Path(processed_dir)
    frame = load_composition_inputs(processed_dir)

    embedding_dir = processed_dir / "embeddings/bge-small-en-v1.5-v1"
    manifest = json.loads(
        (embedding_dir / "manifest.json").read_text(encoding="utf-8")
    )
    embedding_path = embedding_dir / "embeddings.npy"
    verify_sha256(embedding_path, manifest["embedding_file_sha256"])

    embeddings = np.load(embedding_path, allow_pickle=False)
    n_articles = len(frame)

    if embeddings.ndim != 2 or embeddings.shape[0] != n_articles:
        raise ValueError("Embeddings incompatíveis com o número de artigos")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings com valores não finitos")

    norms = np.linalg.norm(embeddings.astype(np.float64), axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Embeddings não normalizados em L2")

    dataset = pd.read_parquet(
        processed_dir / "dataset_selected.parquet",
        columns=["openalex_id", "title", "abstract", "publication_year", "topics"],
    )
    validate_ids(dataset["openalex_id"], n_articles, frame["openalex_id"])

    articles = frame.copy()

    for column in ("title", "abstract", "publication_year", "topics"):
        articles[column] = dataset[column].to_numpy()

    return articles, embeddings


# --- centróides e representantes ---------------------------------------------


def _cluster_ids(labels: np.ndarray, noise_label: int | None) -> np.ndarray:
    clusters = np.unique(labels)

    if noise_label is not None:
        clusters = clusters[clusters != noise_label]

    if (clusters < 0).any():
        raise ValueError("Rótulos negativos além do rótulo de ruído")

    return clusters


def compute_centroids(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    noise_label: int | None = NOISE_LABEL,
) -> tuple[np.ndarray, np.ndarray]:
    """Centróides normalizados (L2) por cluster, em tempo linear.

    Retorna ``(clusters, centroids)``; a linha ``i`` de ``centroids`` é o
    centróide de ``clusters[i]``. Com embeddings de norma unitária, o produto
    interno com o centróide normalizado é a similaridade cosseno.
    """
    labels = np.asarray(labels)
    embeddings = np.asarray(embeddings, dtype=np.float64)

    if len(labels) != len(embeddings):
        raise ValueError("Rótulos e embeddings com tamanhos diferentes")

    clusters = _cluster_ids(labels, noise_label)

    if len(clusters) == 0:
        raise ValueError("Nenhum cluster para caracterizar")

    centroids = np.empty((len(clusters), embeddings.shape[1]))

    for position, cluster in enumerate(clusters):
        mean = embeddings[labels == cluster].mean(axis=0)
        norm = np.linalg.norm(mean)

        if norm == 0:
            raise ValueError(f"Centróide nulo no cluster {cluster}")

        centroids[position] = mean / norm

    return clusters, centroids


def centroid_similarity_matrix(
    clusters: np.ndarray,
    centroids: np.ndarray,
) -> pd.DataFrame:
    """Similaridade cosseno entre centróides (``k x k``, ``k`` pequeno)."""
    return pd.DataFrame(
        centroids @ centroids.T,
        index=pd.Index(clusters, name="cluster"),
        columns=pd.Index(clusters, name="cluster"),
    )


def dominant_areas(
    areas: pd.Series,
    labels: np.ndarray,
    clusters: np.ndarray,
) -> dict[int, str]:
    """Área de amostragem dominante por cluster (empate: ordem alfabética)."""
    result = {}
    areas = pd.Series(areas).reset_index(drop=True)

    for cluster in clusters:
        counts = areas[labels == cluster].value_counts()
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        result[int(cluster)] = ordered[0][0]

    return result


def _sorted_by_similarity(indices: np.ndarray, sims: np.ndarray) -> np.ndarray:
    """Ordena por similaridade decrescente; empate pelo menor índice."""
    return np.lexsort((indices, -sims))


def select_representatives(
    articles: pd.DataFrame,
    embeddings: np.ndarray,
    config_id: str = PRIMARY_CONFIG,
    *,
    n_nearest: int = N_NEAREST,
    n_random: int = N_RANDOM,
    n_minority: int = N_MINORITY,
    seed: int = SEED,
    noise_label: int | None = NOISE_LABEL,
    dominant: dict[int, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Seleciona artigos representativos de cada cluster.

    Critérios (todos preservados quando um artigo satisfaz mais de um):

    - ``nearest_centroid``: os ``n_nearest`` de maior similaridade cosseno
      ao centróide.
    - ``minority_area_nearest``: até ``n_minority`` artigos cuja
      ``sampling_area`` difere da dominante do cluster, mais próximos do
      centróide. Ausente se o cluster tem uma única área.
    - ``random``: ``n_random`` artigos sorteados sem reposição entre todos os
      membros, com ``default_rng([seed, cluster])``. O sorteio depende só do
      cluster e da semente, e não da seleção por similaridade.

    Retorna ``(representatives, selection_summary, clusters, centroids)``.
    """
    if config_id not in articles.columns:
        raise ValueError(f"Configuração inexistente: {config_id}")

    embeddings = np.asarray(embeddings, dtype=np.float64)

    if len(embeddings) != len(articles):
        raise ValueError("Embeddings e artigos com tamanhos diferentes")

    labels = articles[config_id].to_numpy()
    clusters, centroids = compute_centroids(
        embeddings, labels, noise_label=noise_label
    )

    areas = articles["sampling_area"].reset_index(drop=True)
    dominant = dominant or dominant_areas(areas, labels, clusters)

    rows = []
    summary = []

    for position, cluster in enumerate(clusters):
        members = np.flatnonzero(labels == cluster)
        sims = embeddings[members] @ centroids[position]
        similarity = dict(zip(members.tolist(), sims.tolist()))

        order = _sorted_by_similarity(members, sims)
        ranked = members[order]

        selection: dict[int, dict] = {}

        def register(index: int, criterion: str, rank: int | None = None):
            entry = selection.setdefault(
                index,
                {"criteria": set(), "nearest_rank": None, "minority_rank": None},
            )
            entry["criteria"].add(criterion)

            if criterion == CRITERION_NEAREST:
                entry["nearest_rank"] = rank
            elif criterion == CRITERION_MINORITY:
                entry["minority_rank"] = rank

        for rank, index in enumerate(ranked[:n_nearest].tolist(), start=1):
            register(index, CRITERION_NEAREST, rank)

        minority_mask = (
            areas.iloc[ranked].to_numpy() != dominant[int(cluster)]
        )
        minority_ranked = ranked[minority_mask]

        for rank, index in enumerate(minority_ranked[:n_minority].tolist(), 1):
            register(index, CRITERION_MINORITY, rank)

        n_drawn = min(n_random, len(members))
        rng = np.random.default_rng([seed, int(cluster)])
        drawn = rng.choice(members, size=n_drawn, replace=False)

        for index in sorted(drawn.tolist()):
            register(index, CRITERION_RANDOM)

        def sort_key(item):
            index, entry = item
            return (
                entry["nearest_rank"] is None,
                entry["nearest_rank"] or 0,
                entry["minority_rank"] is None,
                entry["minority_rank"] or 0,
                -similarity[index],
                index,
            )

        for index, entry in sorted(selection.items(), key=sort_key):
            article = articles.iloc[index]
            rows.append(
                {
                    "cluster": int(cluster),
                    "openalex_id": article["openalex_id"],
                    "embedding_index": int(article["embedding_index"]),
                    "title": article["title"],
                    "publication_year": int(article["publication_year"]),
                    "sampling_area": article["sampling_area"],
                    "openalex_field": article["openalex_field"],
                    "criteria": ";".join(
                        c for c in CRITERIA_ORDER if c in entry["criteria"]
                    ),
                    "centroid_similarity": similarity[index],
                    "nearest_rank": entry["nearest_rank"],
                    "minority_rank": entry["minority_rank"],
                    "is_random": CRITERION_RANDOM in entry["criteria"],
                    "is_minority_area": bool(
                        article["sampling_area"] != dominant[int(cluster)]
                    ),
                }
            )

        summary.append(
            {
                "cluster": int(cluster),
                "size": len(members),
                "dominant_area": dominant[int(cluster)],
                "n_selected": len(selection),
                "n_nearest": min(n_nearest, len(members)),
                "n_minority_available": int(minority_mask.sum()),
                "n_minority_selected": min(n_minority, int(minority_mask.sum())),
                "n_random": n_drawn,
            }
        )

    representatives = pd.DataFrame(rows, columns=REPRESENTATIVE_COLUMNS)
    representatives["nearest_rank"] = representatives["nearest_rank"].astype(
        "Int64"
    )
    representatives["minority_rank"] = representatives["minority_rank"].astype(
        "Int64"
    )

    return representatives, pd.DataFrame(summary), clusters, centroids


# --- termos característicos ---------------------------------------------------


def build_term_matrix(
    texts: list[str],
    *,
    ngram_range: tuple[int, int] = NGRAM_RANGE,
    min_df: int = MIN_DF,
    token_pattern: str = TOKEN_PATTERN,
) -> tuple[csr_matrix, np.ndarray]:
    """Matriz binária documento-termo (presença) e vocabulário ordenado."""
    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=ngram_range,
        min_df=min_df,
        binary=True,
        token_pattern=token_pattern,
        dtype=np.int32,
    )
    matrix = vectorizer.fit_transform(texts).tocsr()

    return matrix, vectorizer.get_feature_names_out()


def log_odds_z(
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Log-odds com prior informativo de Dirichlet (Monroe et al., 2008).

    ``counts_a`` e ``counts_b`` são as contagens de cada termo nos dois
    grupos e ``alpha`` o prior por termo (soma ``alpha_0``). Retorna
    ``(z_score, log_odds)``; valores positivos indicam sobrerrepresentação
    no grupo A. O prior encolhe as razões de termos raros em direção à
    frequência do corpus.
    """
    counts_a = np.asarray(counts_a, dtype=np.float64)
    counts_b = np.asarray(counts_b, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)

    if (alpha <= 0).any():
        raise ValueError("O prior deve ser positivo para todos os termos")

    alpha_total = alpha.sum()
    total_a = counts_a.sum()
    total_b = counts_b.sum()

    smoothed_a = counts_a + alpha
    smoothed_b = counts_b + alpha

    rest_a = total_a + alpha_total - smoothed_a
    rest_b = total_b + alpha_total - smoothed_b

    if (rest_a <= 0).any() or (rest_b <= 0).any():
        raise ValueError("Vocabulário degenerado para o cálculo de log-odds")

    delta = np.log(smoothed_a / rest_a) - np.log(smoothed_b / rest_b)
    variance = 1.0 / smoothed_a + 1.0 / smoothed_b

    return delta / np.sqrt(variance), delta


def _plural_key(word: str) -> str:
    """Chave de comparação que ignora apenas o plural em ``s``.

    Usada só na poda de redundância (``faults`` ~ ``fault``); não altera os
    termos exibidos. Palavras curtas e terminadas em ``ss`` não são tocadas.
    """
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]

    return word


def prune_overlapping_terms(terms: list[str], top_n: int) -> list[int]:
    """Posições dos ``top_n`` primeiros termos sem sobreposição de palavras.

    Descarta um termo cujo conjunto de palavras (ignorando plural em ``s``)
    esteja contido em um termo **mais bem ranqueado** já selecionado (ex.:
    ``faults`` após ``fault``; ``cryo`` após ``cryo em``). Um bigrama que
    contém um unigrama já selecionado é mantido, pois acrescenta informação.
    """
    selected_words: list[set] = []
    kept: list[int] = []

    for position, term in enumerate(terms):
        words = {_plural_key(word) for word in term.split()}

        if any(words <= other for other in selected_words):
            continue

        kept.append(position)
        selected_words.append(words)

        if len(kept) == top_n:
            break

    return kept


def _rank_terms(
    cluster: int,
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    size_a: int,
    size_b: int,
    alpha: np.ndarray,
    vocabulary: np.ndarray,
    *,
    top_n: int,
    pool: int,
    min_cluster_docs: int,
    dedupe: bool,
) -> pd.DataFrame:
    z_score, delta = log_odds_z(counts_a, counts_b, alpha)
    eligible = np.flatnonzero(counts_a >= min_cluster_docs)

    table = pd.DataFrame(
        {
            "term": vocabulary[eligible],
            "z_score": z_score[eligible],
            "log_odds": delta[eligible],
            "cluster_docs": counts_a[eligible].astype(int),
            "cluster_doc_share": counts_a[eligible] / size_a,
            "rest_doc_share": counts_b[eligible] / size_b,
        }
    )
    table = table.sort_values(
        ["z_score", "term"], ascending=[False, True]
    ).reset_index(drop=True)
    table = table.head(pool)
    table["raw_rank"] = np.arange(1, len(table) + 1)

    if dedupe:
        kept = prune_overlapping_terms(table["term"].tolist(), top_n)
        table = table.iloc[kept]
    else:
        table = table.head(top_n)

    table = table.reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)
    table["cluster"] = int(cluster)

    return table[TERM_COLUMNS]


def extract_cluster_terms(
    matrix: csr_matrix,
    vocabulary: np.ndarray,
    labels: np.ndarray,
    *,
    top_n: int = TOP_TERMS,
    pool: int = TERM_POOL,
    prior_strength: float = PRIOR_STRENGTH,
    min_cluster_docs: int = MIN_CLUSTER_DOCS,
    dedupe: bool = True,
    noise_label: int | None = NOISE_LABEL,
) -> pd.DataFrame:
    """Termos mais característicos de cada cluster frente ao restante.

    O restante é o corpus inteiro menos o cluster (inclui ruído, quando
    houver). O prior é proporcional à frequência de documentos do corpus,
    com força total ``prior_strength``.
    """
    labels = np.asarray(labels)

    if matrix.shape[0] != len(labels):
        raise ValueError("Matriz e rótulos com tamanhos diferentes")

    if prior_strength <= 0:
        raise ValueError("prior_strength deve ser positivo")

    clusters = _cluster_ids(labels, noise_label)
    corpus_counts = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64)
    alpha = prior_strength * corpus_counts / corpus_counts.sum()
    n_articles = len(labels)

    tables = []

    for cluster in clusters:
        mask = labels == cluster
        counts_a = np.asarray(matrix[mask].sum(axis=0)).ravel()
        counts_b = corpus_counts - counts_a
        size = int(mask.sum())

        tables.append(
            _rank_terms(
                cluster,
                counts_a.astype(np.float64),
                counts_b,
                size,
                n_articles - size,
                alpha,
                vocabulary,
                top_n=top_n,
                pool=pool,
                min_cluster_docs=min_cluster_docs,
                dedupe=dedupe,
            )
        )

    return pd.concat(tables, ignore_index=True)


def pairwise_terms(
    matrix: csr_matrix,
    vocabulary: np.ndarray,
    labels: np.ndarray,
    cluster_a: int,
    cluster_b: int,
    *,
    top_n: int = TOP_TERMS,
    pool: int = TERM_POOL,
    prior_strength: float = PRIOR_STRENGTH,
    min_cluster_docs: int = MIN_CLUSTER_DOCS,
    dedupe: bool = True,
) -> dict[int, pd.DataFrame]:
    """Termos que distinguem ``cluster_a`` de ``cluster_b`` e vice-versa.

    Compara apenas os dois clusters entre si (não contra o corpus). O prior
    continua sendo o do corpus inteiro. Retorna ``{cluster: tabela}`` em que
    cada tabela traz os termos sobrerrepresentados naquele cluster.
    """
    labels = np.asarray(labels)

    if cluster_a == cluster_b:
        raise ValueError("Os clusters comparados devem ser distintos")

    masks = {c: labels == c for c in (cluster_a, cluster_b)}

    for cluster, mask in masks.items():
        if not mask.any():
            raise ValueError(f"Cluster inexistente: {cluster}")

    corpus_counts = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64)
    alpha = prior_strength * corpus_counts / corpus_counts.sum()
    counts = {
        c: np.asarray(matrix[m].sum(axis=0)).ravel().astype(np.float64)
        for c, m in masks.items()
    }
    sizes = {c: int(m.sum()) for c, m in masks.items()}

    result = {}

    for own, other in ((cluster_a, cluster_b), (cluster_b, cluster_a)):
        result[own] = _rank_terms(
            own,
            counts[own],
            counts[other],
            sizes[own],
            sizes[other],
            alpha,
            vocabulary,
            top_n=top_n,
            pool=pool,
            min_cluster_docs=min_cluster_docs,
            dedupe=dedupe,
        )

    return result


# --- tópicos OpenAlex ---------------------------------------------------------


def parse_article_topics(topics_json: str) -> dict:
    """Separa tópico primário (``topics[0]``) e secundários do artigo.

    Retorna ``{"primary": {...}, "secondary": [{...}, ...]}`` em que cada
    item tem ``topic``, ``subfield`` e ``field``.
    """
    topics = json.loads(topics_json)

    if not topics:
        raise ValueError("Artigo sem tópicos OpenAlex")

    parsed = []

    for item in topics:
        subfield = item.get("subfield") or {}
        field = item.get("field") or {}
        entry = {
            "topic": item.get("display_name"),
            "subfield": subfield.get("display_name"),
            "field": field.get("display_name"),
        }

        if not all(entry.values()):
            raise ValueError("Tópico OpenAlex sem nome, subcampo ou campo")

        parsed.append(entry)

    return {"primary": parsed[0], "secondary": parsed[1:]}


def topic_distribution(
    topics: pd.Series,
    labels: np.ndarray,
    *,
    top_n: int = TOP_TOPICS,
    noise_label: int | None = NOISE_LABEL,
) -> pd.DataFrame:
    """Tópicos, subcampos e campos OpenAlex mais frequentes por cluster.

    ``role='primary'`` usa ``topics[0]``; ``role='secondary'`` usa os demais
    tópicos. Em ambos, ``n_articles`` conta artigos distintos (um artigo é
    contado uma vez por nome). Nos secundários as participações podem somar
    mais de 100% porque cada artigo tem mais de um tópico secundário.
    """
    labels = np.asarray(labels)
    topics = pd.Series(topics).reset_index(drop=True)

    if len(topics) != len(labels):
        raise ValueError("Tópicos e rótulos com tamanhos diferentes")

    parsed = [parse_article_topics(value) for value in topics]
    clusters = _cluster_ids(labels, noise_label)
    sizes = {int(c): int((labels == c).sum()) for c in clusters}

    counters: dict[tuple, dict[str, int]] = {}

    for article, label in zip(parsed, labels):
        if label not in sizes:
            continue

        for role in TOPIC_ROLES:
            entries = (
                [article["primary"]]
                if role == "primary"
                else article["secondary"]
            )

            for level in TOPIC_LEVELS:
                names = {entry[level] for entry in entries}
                bucket = counters.setdefault((int(label), role, level), {})

                for name in names:
                    bucket[name] = bucket.get(name, 0) + 1

    rows = []

    for cluster in sizes:
        for role in TOPIC_ROLES:
            for level in TOPIC_LEVELS:
                bucket = counters.get((cluster, role, level), {})
                ranked = sorted(bucket.items(), key=lambda i: (-i[1], i[0]))

                for rank, (name, count) in enumerate(ranked[:top_n], 1):
                    rows.append(
                        {
                            "cluster": cluster,
                            "role": role,
                            "level": level,
                            "rank": rank,
                            "name": name,
                            "n_articles": count,
                            "share_of_cluster": count / sizes[cluster],
                            "cluster_size": sizes[cluster],
                        }
                    )

    return pd.DataFrame(rows, columns=TOPIC_COLUMNS)


# --- orquestração --------------------------------------------------------------


def build_representative_analysis(
    articles: pd.DataFrame,
    embeddings: np.ndarray,
    config_id: str = PRIMARY_CONFIG,
    *,
    pairs: tuple[tuple[int, int], ...] = DEFAULT_PAIRS,
    seed: int = SEED,
    noise_label: int | None = NOISE_LABEL,
) -> dict:
    """Executa os quatro blocos de evidência para uma configuração."""
    composition = build_cluster_composition(
        articles, config_id, noise_label=noise_label
    )
    dominant = {
        int(row["cluster"]): row["dominant_category"]
        for _, row in composition["summary_area"].iterrows()
    }

    representatives, selection_summary, clusters, centroids = (
        select_representatives(
            articles,
            embeddings,
            config_id,
            seed=seed,
            noise_label=noise_label,
            dominant=dominant,
        )
    )

    labels = articles[config_id].to_numpy()
    matrix, vocabulary = build_term_matrix(build_article_texts(articles))
    terms = extract_cluster_terms(
        matrix, vocabulary, labels, noise_label=noise_label
    )
    topics = topic_distribution(
        articles["topics"], labels, noise_label=noise_label
    )

    available = set(clusters.tolist())
    pairwise = {
        (a, b): pairwise_terms(matrix, vocabulary, labels, a, b)
        for a, b in pairs
        if a in available and b in available
    }

    return {
        "config_id": config_id,
        "composition": composition,
        "representatives": representatives,
        "selection_summary": selection_summary,
        "terms": terms,
        "topics": topics,
        "pairwise": pairwise,
        "centroid_similarity": centroid_similarity_matrix(clusters, centroids),
        "parameters": {
            "seed": seed,
            "n_nearest": N_NEAREST,
            "n_random": N_RANDOM,
            "n_minority": N_MINORITY,
            "ngram_range": list(NGRAM_RANGE),
            "min_df": MIN_DF,
            "min_cluster_docs": MIN_CLUSTER_DOCS,
            "prior_strength": PRIOR_STRENGTH,
            "stop_words": "english",
            "token_pattern": TOKEN_PATTERN,
            "binary_presence": True,
            "top_terms": TOP_TERMS,
            "term_pool": TERM_POOL,
            "vocabulary_size": int(len(vocabulary)),
            "text": "título + '. ' + resumo (build_article_texts)",
        },
        "limitations": list(LIMITATIONS),
    }


# --- apresentação ---------------------------------------------------------------


def _truncate(text: str, width: int) -> str:
    text = " ".join(str(text).split())

    return text if len(text) <= width else text[: width - 1] + "…"


def format_terms_table(terms: pd.DataFrame) -> str:
    """Uma linha por cluster com os termos em ordem de rank."""
    lines = []

    for cluster, group in terms.groupby("cluster"):
        ordered = group.sort_values("rank")
        lines.append(f"cluster {cluster}: " + "; ".join(ordered["term"]))

    return "\n".join(lines)


def format_report(results: dict, *, title_width: int = 110) -> str:
    """Relatório textual (stdout) das evidências da Etapa 2."""
    params = results["parameters"]
    lines = [
        f"=== Temas e representantes: {results['config_id']} ===",
        (
            f"Termos: unigramas+bigramas, min_df={params['min_df']}, "
            f"prior={params['prior_strength']:g}, "
            f"min_cluster_docs={params['min_cluster_docs']}, "
            f"vocabulário={params['vocabulary_size']}"
        ),
        "",
        "-- Termos característicos (log-odds com prior de Dirichlet)",
        format_terms_table(results["terms"]),
        "",
        "-- Artigos representativos",
    ]

    for cluster, group in results["representatives"].groupby("cluster"):
        lines.append(f"cluster {cluster}:")

        for _, row in group.iterrows():
            lines.append(
                f"  [{row['criteria']}] sim={row['centroid_similarity']:.3f} "
                f"{row['sampling_area']}/{row['openalex_field']} "
                f"({row['publication_year']}) "
                f"{_truncate(row['title'], title_width)}"
            )

    lines += ["", "-- Tópicos OpenAlex mais frequentes (primário vs secundário)"]
    topics = results["topics"]

    for cluster in sorted(topics["cluster"].unique()):
        for role in TOPIC_ROLES:
            for level in TOPIC_LEVELS:
                subset = topics[
                    (topics["cluster"] == cluster)
                    & (topics["role"] == role)
                    & (topics["level"] == level)
                ].sort_values("rank")
                items = "; ".join(
                    f"{r['name']} ({r['share_of_cluster']:.0%})"
                    for _, r in subset.iterrows()
                )
                lines.append(f"cluster {cluster} [{role}/{level}]: {items}")

    lines += ["", "-- Contrastes entre clusters"]

    for (a, b), tables in results["pairwise"].items():
        lines.append(f"cluster {a} vs cluster {b}:")

        for cluster in (a, b):
            ordered = tables[cluster].sort_values("rank")
            lines.append(
                f"  mais característicos em {cluster}: "
                + "; ".join(ordered["term"])
            )

    lines += [
        "",
        "-- Similaridade cosseno entre centróides",
        results["centroid_similarity"].round(3).to_string(),
        "",
        "-- Limitações",
    ]
    lines += [f"  - {text}" for text in results["limitations"]]

    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Termos e artigos representativos dos clusters."
    )
    parser.add_argument("--config", default=PRIMARY_CONFIG)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--seed", type=int, default=SEED)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    started = time.perf_counter()

    articles, embeddings = load_representative_inputs(args.processed_dir)
    results = build_representative_analysis(
        articles, embeddings, args.config, seed=args.seed
    )

    print(format_report(results))
    print(f"\nTempo de execução: {time.perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
