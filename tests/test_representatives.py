"""Testes unitários de temas e artigos representativos (dados sintéticos)."""

import json

import numpy as np
import pandas as pd
import pytest

from research_atlas.analysis import representatives as rep
from research_atlas.evaluation.pipeline import sha256_file

# --- auxiliares sintéticos ----------------------------------------------------


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _synthetic(n_a: int = 8, n_b: int = 4, n_c: int = 2):
    """Três clusters em 3D: A (eixo x), B (eixo y) e C (eixo z, minúsculo)."""
    rows = []
    vectors = []

    for i in range(n_a):
        # Desvio crescente em y: o artigo 0 é o mais próximo do eixo x.
        vectors.append([1.0, 0.05 * i, 0.0])
        area = "Alfa" if i not in (3, 5) else "Beta"
        rows.append((0, area))

    for i in range(n_b):
        vectors.append([0.0, 1.0, 0.03 * i])
        rows.append((1, "Beta"))

    for i in range(n_c):
        vectors.append([0.0, 0.1 * i, 1.0])
        rows.append((2, "Gama"))

    articles = pd.DataFrame(rows, columns=["cfg", "sampling_area"])
    n = len(articles)
    articles["embedding_index"] = np.arange(n)
    articles["openalex_id"] = [f"W{i}" for i in range(n)]
    articles["title"] = [f"Título {i}" for i in range(n)]
    articles["publication_year"] = 2020 + np.arange(n) % 6
    articles["openalex_field"] = "Campo"

    return articles.rename(columns={"cfg": "cfg"}), _unit(np.array(vectors))


# --- centróides ----------------------------------------------------------------


def test_compute_centroids_normalized_and_excludes_noise():
    embeddings = _unit(np.array([[1, 0], [1, 1], [0, 1], [0, 1], [-1, -1]], float))
    labels = np.array([0, 0, 1, 1, -1])

    clusters, centroids = rep.compute_centroids(embeddings, labels)

    assert clusters.tolist() == [0, 1]
    assert np.linalg.norm(centroids, axis=1) == pytest.approx([1.0, 1.0])
    assert centroids[1] == pytest.approx([0.0, 1.0])
    assert centroids[0] == pytest.approx(_unit(np.array([[1.0 + 0.7071, 0.7071]]))[0], abs=1e-3)


def test_compute_centroids_validation():
    with pytest.raises(ValueError, match="tamanhos"):
        rep.compute_centroids(np.ones((3, 2)), np.array([0, 1]))

    with pytest.raises(ValueError, match="nulo"):
        rep.compute_centroids(
            np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([0, 0])
        )

    with pytest.raises(ValueError, match="Nenhum cluster"):
        rep.compute_centroids(np.ones((2, 2)), np.array([-1, -1]))

    with pytest.raises(ValueError, match="negativos"):
        rep.compute_centroids(
            np.ones((2, 2)), np.array([0, -2]), noise_label=-1
        )


def test_centroid_similarity_matrix_is_symmetric_with_unit_diagonal():
    articles, embeddings = _synthetic()
    clusters, centroids = rep.compute_centroids(embeddings, articles["cfg"].to_numpy())

    matrix = rep.centroid_similarity_matrix(clusters, centroids)

    assert matrix.shape == (3, 3)
    assert np.diag(matrix.to_numpy()) == pytest.approx(1.0)
    assert np.allclose(matrix.to_numpy(), matrix.to_numpy().T)
    assert matrix.loc[0, 1] < 0.2


def test_dominant_areas_with_alphabetical_tiebreak():
    areas = pd.Series(["b", "a", "a", "b", "c"])
    labels = np.array([0, 0, 0, 1, 1])

    result = rep.dominant_areas(areas, labels, np.array([0, 1]))

    assert result == {0: "a", 1: "b"}


# --- seleção de representantes ---------------------------------------------------


def test_nearest_centroid_matches_manual_cosine():
    articles, embeddings = _synthetic()
    representatives, _, clusters, centroids = rep.select_representatives(
        articles, embeddings, "cfg"
    )

    members = np.flatnonzero(articles["cfg"].to_numpy() == 0)
    centroid = embeddings[members].mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    expected = members[np.argsort(-(embeddings[members] @ centroid), kind="stable")]

    nearest = (
        representatives[representatives["nearest_rank"].notna()]
        .query("cluster == 0")
        .sort_values("nearest_rank")
    )

    assert nearest["embedding_index"].tolist() == expected[:5].tolist()
    assert nearest["nearest_rank"].tolist() == [1, 2, 3, 4, 5]
    sims = nearest["centroid_similarity"].to_numpy()
    assert (np.diff(sims) <= 1e-12).all()
    assert sims[0] == pytest.approx(float(embeddings[expected[0]] @ centroid))


def test_minority_area_nearest_excludes_dominant_area():
    articles, embeddings = _synthetic()
    representatives, summary, _, _ = rep.select_representatives(
        articles, embeddings, "cfg"
    )

    cluster_0 = representatives[representatives["cluster"] == 0]
    minority = cluster_0[cluster_0["minority_rank"].notna()].sort_values(
        "minority_rank"
    )

    # Dominante do cluster 0 é "Alfa"; artigos 3 e 5 são "Beta".
    assert minority["sampling_area"].eq("Beta").all()
    assert minority["embedding_index"].tolist() == [3, 5]
    assert minority["is_minority_area"].all()
    assert summary.set_index("cluster").loc[0, "n_minority_available"] == 2
    assert summary.set_index("cluster").loc[0, "n_minority_selected"] == 2


def test_no_minority_when_cluster_has_single_area():
    articles, embeddings = _synthetic()
    representatives, summary, _, _ = rep.select_representatives(
        articles, embeddings, "cfg"
    )

    cluster_1 = representatives[representatives["cluster"] == 1]

    assert cluster_1["minority_rank"].isna().all()
    assert not cluster_1["is_minority_area"].any()
    assert not cluster_1["criteria"].str.contains("minority").any()

    row = summary.set_index("cluster").loc[1]
    assert row["n_minority_available"] == 0
    assert row["n_minority_selected"] == 0


def test_small_cluster_and_merged_criteria_without_duplicates():
    articles, embeddings = _synthetic()
    representatives, summary, _, _ = rep.select_representatives(
        articles, embeddings, "cfg"
    )

    cluster_2 = representatives[representatives["cluster"] == 2]

    # Cluster com 2 artigos: ambos são "nearest" e ambos entram no sorteio.
    assert len(cluster_2) == 2
    assert cluster_2["is_random"].all()
    assert (cluster_2["criteria"] == "nearest_centroid;random").all()
    assert summary.set_index("cluster").loc[2, "n_random"] == 2

    # Cluster 1 (4 artigos): todos nearest; 3 sorteados.
    cluster_1 = representatives[representatives["cluster"] == 1]
    assert len(cluster_1) == 4
    assert cluster_1["nearest_rank"].tolist() == [1, 2, 3, 4]
    assert cluster_1["is_random"].sum() == 3

    assert not representatives.duplicated(["cluster", "openalex_id"]).any()


def test_criteria_preserved_when_article_meets_several():
    articles, embeddings = _synthetic()
    # Força o artigo 3 (minoritário) a coincidir com a direção do centróide.
    embeddings = embeddings.copy()
    members = np.flatnonzero(articles["cfg"].to_numpy() == 0)
    centroid = embeddings[members].mean(axis=0)
    embeddings[3] = centroid / np.linalg.norm(centroid)

    representatives, _, _, _ = rep.select_representatives(
        articles, embeddings, "cfg", n_random=8
    )
    row = representatives[
        (representatives["cluster"] == 0) & (representatives["embedding_index"] == 3)
    ].iloc[0]

    assert row["criteria"] == "nearest_centroid;minority_area_nearest;random"
    assert row["nearest_rank"] == 1
    assert row["minority_rank"] == 1
    assert bool(row["is_random"]) is True


def test_random_selection_is_deterministic_and_seed_dependent():
    articles, embeddings = _synthetic(n_a=60)

    first, _, _, _ = rep.select_representatives(articles, embeddings, "cfg", seed=7)
    second, _, _, _ = rep.select_representatives(articles, embeddings, "cfg", seed=7)
    other, _, _, _ = rep.select_representatives(articles, embeddings, "cfg", seed=8)

    pd.testing.assert_frame_equal(first, second)

    def drawn(frame):
        return frame[frame["is_random"] & (frame["cluster"] == 0)][
            "embedding_index"
        ].tolist()

    assert len(drawn(first)) == 3
    assert drawn(first) != drawn(other)


def test_random_draw_is_independent_of_other_criteria():
    articles, embeddings = _synthetic(n_a=60)

    base, _, _, _ = rep.select_representatives(articles, embeddings, "cfg")
    fewer, _, _, _ = rep.select_representatives(
        articles, embeddings, "cfg", n_nearest=1, n_minority=0
    )

    def drawn(frame):
        return sorted(
            frame[frame["is_random"] & (frame["cluster"] == 0)]["embedding_index"]
        )

    assert drawn(base) == drawn(fewer)


def test_ties_are_broken_by_lowest_index():
    embeddings = _unit(np.array([[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 2))
    articles = pd.DataFrame(
        {
            "embedding_index": np.arange(6),
            "openalex_id": [f"W{i}" for i in range(6)],
            "title": "t",
            "publication_year": 2020,
            "sampling_area": "A",
            "openalex_field": "F",
            "cfg": [0, 0, 0, 0, 1, 1],
        }
    )

    representatives, _, _, _ = rep.select_representatives(
        articles, embeddings, "cfg", n_nearest=2, n_random=0
    )
    nearest = representatives[
        (representatives["cluster"] == 0) & representatives["nearest_rank"].notna()
    ].sort_values("nearest_rank")

    assert nearest["embedding_index"].tolist() == [0, 1]


def test_select_representatives_validation():
    articles, embeddings = _synthetic()

    with pytest.raises(ValueError, match="inexistente"):
        rep.select_representatives(articles, embeddings, "nao_existe")

    with pytest.raises(ValueError, match="tamanhos"):
        rep.select_representatives(articles, embeddings[:-1], "cfg")


def test_noise_label_is_not_a_cluster():
    articles, embeddings = _synthetic()
    articles.loc[[0, 1], "cfg"] = -1

    representatives, summary, clusters, _ = rep.select_representatives(
        articles, embeddings, "cfg"
    )

    assert -1 not in clusters.tolist()
    assert -1 not in representatives["cluster"].tolist()
    assert set(representatives["embedding_index"]).isdisjoint({0, 1})
    assert summary.set_index("cluster").loc[0, "size"] == 6


# --- termos ----------------------------------------------------------------------


def test_build_term_matrix_binary_and_min_df():
    texts = ["alpha beta"] * 5 + ["gamma delta"] * 4 + ["rare words only"]

    matrix, vocabulary = rep.build_term_matrix(texts, ngram_range=(1, 2), min_df=5)

    assert set(vocabulary) == {"alpha", "beta", "alpha beta"}
    assert matrix.shape == (10, 3)
    assert "gamma" not in vocabulary

    # Presença binária: repetir a palavra no mesmo documento não altera a contagem.
    repeated, _ = rep.build_term_matrix(
        ["alpha alpha alpha"] * 6, ngram_range=(1, 1), min_df=5
    )
    assert repeated.max() == 1
    assert repeated.sum() == 6


def test_log_odds_z_properties():
    alpha = np.array([1.0, 1.0, 1.0, 1.0])
    a = np.array([40, 10, 5, 0])
    b = np.array([10, 10, 5, 30])

    z, delta = rep.log_odds_z(a, b, alpha)
    z_swapped, delta_swapped = rep.log_odds_z(b, a, alpha)

    assert z == pytest.approx(-z_swapped)
    assert delta == pytest.approx(-delta_swapped)
    assert z[0] > 0 > z[3]
    assert abs(z[1]) < abs(z[0])


def test_log_odds_prior_shrinks_rare_terms():
    # Termo 0: raro (3 vs 0); termo 1: frequente com razão moderada (120 vs 40).
    a = np.array([3.0, 120.0, 60.0, 17.0])
    b = np.array([0.0, 40.0, 60.0, 100.0])
    shares = (a + b) / (a + b).sum()

    z_weak, delta_weak = rep.log_odds_z(a, b, 1e-3 * shares)
    z_strong, delta_strong = rep.log_odds_z(a, b, 20.0 * shares)

    # O prior encolhe a razão do termo raro e o faz perder para o frequente.
    assert delta_strong[0] < delta_weak[0]
    assert z_strong[1] > z_strong[0]


def test_log_odds_validation():
    with pytest.raises(ValueError, match="prior"):
        rep.log_odds_z(np.array([1.0]), np.array([1.0]), np.array([0.0]))


def _term_corpus():
    texts = []
    labels = []

    for i in range(30):
        texts.append("ai learning plasma galaxy telescope data")
        labels.append(0)

    for i in range(30):
        texts.append("ai learning protein genome sequencing data")
        labels.append(1)

    for i in range(10):
        texts.append("ai learning data rarely mentioned zeta")
        labels.append(-1)

    return texts, np.array(labels)


def test_extract_cluster_terms_prefers_distinctive_over_common():
    texts, labels = _term_corpus()
    matrix, vocabulary = rep.build_term_matrix(texts, ngram_range=(1, 1), min_df=5)

    terms = rep.extract_cluster_terms(matrix, vocabulary, labels, top_n=3, pool=10)

    top0 = terms[terms["cluster"] == 0].sort_values("rank")["term"].tolist()
    top1 = terms[terms["cluster"] == 1].sort_values("rank")["term"].tolist()

    assert set(top0) == {"plasma", "galaxy", "telescope"}
    assert set(top1) == {"protein", "genome", "sequencing"}
    # Termos comuns (ai, learning, data) não aparecem apesar de frequentes.
    assert not {"ai", "learning", "data"} & set(top0 + top1)
    assert set(terms["cluster"]) == {0, 1}

    first = terms[terms["cluster"] == 0].sort_values("rank")
    assert first["rank"].tolist() == [1, 2, 3]
    assert first["cluster_docs"].eq(30).all()
    assert first["cluster_doc_share"].eq(1.0).all()
    assert first["rest_doc_share"].eq(0.0).all()
    assert (first["z_score"].diff().dropna() <= 1e-12).all()
    # Deterministic: executar de novo produz o mesmo resultado.
    again = rep.extract_cluster_terms(matrix, vocabulary, labels, top_n=3, pool=10)
    pd.testing.assert_frame_equal(terms, again)


def test_extract_cluster_terms_min_cluster_docs_filter():
    texts = ["common word"] * 20 + ["common word onlyhere"] * 2
    labels = np.array([0] * 20 + [1] * 2)
    # 'onlyhere' tem df=2 no corpus; com min_df=2 entra no vocabulário.
    matrix, vocabulary = rep.build_term_matrix(texts, ngram_range=(1, 1), min_df=2)

    strict = rep.extract_cluster_terms(
        matrix, vocabulary, labels, min_cluster_docs=3, top_n=5
    )
    loose = rep.extract_cluster_terms(
        matrix, vocabulary, labels, min_cluster_docs=1, top_n=5
    )

    assert "onlyhere" not in strict["term"].tolist()
    assert "onlyhere" in loose[loose["cluster"] == 1]["term"].tolist()


def test_extract_cluster_terms_validation():
    texts, labels = _term_corpus()
    matrix, vocabulary = rep.build_term_matrix(texts, ngram_range=(1, 1), min_df=5)

    with pytest.raises(ValueError, match="tamanhos"):
        rep.extract_cluster_terms(matrix, vocabulary, labels[:-1])

    with pytest.raises(ValueError, match="prior_strength"):
        rep.extract_cluster_terms(matrix, vocabulary, labels, prior_strength=0)


def test_prune_overlapping_terms():
    terms = ["fault", "faults", "cryo em", "cryo", "structure", "structural"]

    kept = rep.prune_overlapping_terms(terms, top_n=10)

    # 'faults' repete 'fault' (plural); 'cryo' está contido em 'cryo em'.
    assert [terms[i] for i in kept] == ["fault", "cryo em", "structure", "structural"]

    # Bigrama que contém unigrama já selecionado é mantido.
    kept = rep.prune_overlapping_terms(["maintenance", "predictive maintenance"], 10)
    assert kept == [0, 1]

    assert rep.prune_overlapping_terms(["a1", "b1", "c1"], top_n=2) == [0, 1]
    assert rep.prune_overlapping_terms([], top_n=3) == []


def test_plural_key_is_conservative():
    assert rep._plural_key("images") == "image"
    assert rep._plural_key("class") == "class"
    assert rep._plural_key("ai") == "ai"
    assert rep._plural_key("mass") == "mass"
    assert rep._plural_key("gas") == "gas"


def test_raw_rank_preserves_original_position_after_pruning():
    texts = (
        ["fault faults detection"] * 20
        + ["gearbox vibration"] * 20
        + ["other topic words"] * 20
    )
    labels = np.array([0] * 20 + [1] * 20 + [2] * 20)
    matrix, vocabulary = rep.build_term_matrix(texts, ngram_range=(1, 1), min_df=5)

    pruned = rep.extract_cluster_terms(matrix, vocabulary, labels, top_n=5)
    raw = rep.extract_cluster_terms(matrix, vocabulary, labels, top_n=5, dedupe=False)

    cluster_0 = pruned[pruned["cluster"] == 0]
    raw_0 = raw[raw["cluster"] == 0]

    assert "fault" in cluster_0["term"].tolist()
    assert "faults" not in cluster_0["term"].tolist()
    assert "faults" in raw_0["term"].tolist()
    assert cluster_0["raw_rank"].is_monotonic_increasing
    assert cluster_0["rank"].tolist() == list(range(1, len(cluster_0) + 1))


def test_pairwise_terms_both_sides_and_validation():
    texts, labels = _term_corpus()
    matrix, vocabulary = rep.build_term_matrix(texts, ngram_range=(1, 1), min_df=5)

    result = rep.pairwise_terms(matrix, vocabulary, labels, 0, 1, top_n=3, pool=10)

    assert set(result) == {0, 1}
    assert set(result[0]["term"]) == {"plasma", "galaxy", "telescope"}
    assert set(result[1]["term"]) == {"protein", "genome", "sequencing"}
    assert set(result[0]["term"]).isdisjoint(result[1]["term"])

    with pytest.raises(ValueError, match="distintos"):
        rep.pairwise_terms(matrix, vocabulary, labels, 0, 0)

    with pytest.raises(ValueError, match="inexistente"):
        rep.pairwise_terms(matrix, vocabulary, labels, 0, 9)


# --- tópicos OpenAlex -----------------------------------------------------------


def _topics(*items):
    return json.dumps(
        [
            {
                "id": f"T{i}",
                "display_name": name,
                "score": 0.9 - 0.1 * i,
                "subfield": {"display_name": sub},
                "field": {"display_name": field},
            }
            for i, (name, sub, field) in enumerate(items)
        ]
    )


def test_parse_article_topics_separates_primary_and_secondary():
    value = _topics(("T-a", "S-a", "F-a"), ("T-b", "S-b", "F-b"), ("T-c", "S-c", "F-b"))

    parsed = rep.parse_article_topics(value)

    assert parsed["primary"] == {"topic": "T-a", "subfield": "S-a", "field": "F-a"}
    assert [t["topic"] for t in parsed["secondary"]] == ["T-b", "T-c"]

    with pytest.raises(ValueError, match="sem tópicos"):
        rep.parse_article_topics("[]")

    with pytest.raises(ValueError, match="sem nome"):
        rep.parse_article_topics(
            json.dumps([{"display_name": "x", "subfield": None, "field": None}])
        )


def test_topic_distribution_counts_distinct_articles_per_role():
    topics = pd.Series(
        [
            _topics(("T1", "S1", "F1"), ("T2", "S2", "F2"), ("T3", "S2", "F2")),
            _topics(("T1", "S1", "F1"), ("T2", "S2", "F2"), ("T3", "S3", "F3")),
            _topics(("T4", "S4", "F4"), ("T1", "S1", "F1"), ("T2", "S2", "F2")),
            _topics(("T9", "S9", "F9"), ("T9", "S9", "F9"), ("T9", "S9", "F9")),
        ]
    )
    labels = np.array([0, 0, 0, -1])

    table = rep.topic_distribution(topics, labels, top_n=5)

    assert set(table["cluster"]) == {0}
    assert (table["cluster_size"] == 3).all()

    def get(role, level):
        subset = table[(table["role"] == role) & (table["level"] == level)]
        return dict(zip(subset["name"], subset["n_articles"]))

    assert get("primary", "field") == {"F1": 2, "F4": 1}
    # Artigo 0 tem F2 duas vezes entre os secundários, mas conta uma só vez.
    assert get("secondary", "field")["F2"] == 3
    assert get("secondary", "subfield")["S2"] == 3
    assert get("secondary", "topic")["T2"] == 3
    assert "F9" not in set(table["name"])

    shares = table[table["role"] == "primary"].query("level == 'field'")
    assert shares["share_of_cluster"].sum() == pytest.approx(1.0)

    # Participações secundárias podem exceder 100% no total.
    secondary = table[(table["role"] == "secondary") & (table["level"] == "field")]
    assert secondary["share_of_cluster"].sum() > 1.0


def test_topic_distribution_top_n_and_ordering():
    topics = pd.Series(
        [_topics(("T1", "S1", f"F{i % 4}"), ("T2", "S2", "F0"), ("T3", "S3", "F0")) for i in range(8)]
    )
    labels = np.zeros(8, dtype=int)

    table = rep.topic_distribution(topics, labels, top_n=2)
    primary = table[(table["role"] == "primary") & (table["level"] == "field")]

    assert len(primary) == 2
    assert primary["rank"].tolist() == [1, 2]
    assert primary["n_articles"].tolist() == [2, 2]
    # Empate resolvido por ordem alfabética.
    assert primary["name"].tolist() == ["F0", "F1"]

    with pytest.raises(ValueError, match="tamanhos"):
        rep.topic_distribution(topics, labels[:-1])


# --- apresentação ------------------------------------------------------------------


def test_format_helpers():
    terms = pd.DataFrame(
        {
            "cluster": [0, 0, 1],
            "rank": [2, 1, 1],
            "term": ["b", "a", "c"],
        }
    )

    assert rep.format_terms_table(terms) == "cluster 0: a; b\ncluster 1: c"
    assert rep._truncate("a  b\nc", 10) == "a b c"
    assert rep._truncate("x" * 20, 10).endswith("…")
    assert len(rep._truncate("x" * 20, 10)) == 10


# --- carregamento e alinhamento ---------------------------------------------------


def _write_artifacts(root, *, n=6, mutate=None):
    ids = [f"W{i}" for i in range(n)]
    areas = ["A", "A", "A", "B", "B", "B"][:n]
    topics = [
        _topics((f"Tópico {i}", "Sub", "Física"), ("T2", "S2", "Química"), ("T3", "S3", "Física"))
        for i in range(n)
    ]
    dataset = pd.DataFrame(
        {
            "openalex_id": ids,
            "sampling_area": areas,
            "primary_topic_id": [json.loads(t)[0]["id"] for t in topics],
            "topics": topics,
            "title": [f"Título {i}" for i in range(n)],
            "abstract": [f"Resumo do artigo {i}" for i in range(n)],
            "publication_year": [2020 + i for i in range(n)],
        }
    )
    metadata = pd.DataFrame(
        {"embedding_index": np.arange(n), "openalex_id": ids, "sampling_area": areas}
    )
    assignments = pd.DataFrame(
        {
            "embedding_index": np.arange(n),
            "openalex_id": ids,
            "sampling_area": areas,
            "kmeans_k8": np.array([0, 0, 1, 1, 2, 2][:n], dtype="int32"),
        }
    )
    embeddings = _unit(np.random.default_rng(0).normal(size=(n, 4))).astype(np.float32)

    if mutate:
        dataset, embeddings = mutate(dataset, embeddings)

    (root / "embeddings/bge-small-en-v1.5-v1").mkdir(parents=True)
    (root / "clustering/v1").mkdir(parents=True)

    dataset.to_parquet(root / "dataset_selected.parquet")
    metadata.to_parquet(root / "embeddings/bge-small-en-v1.5-v1/metadata.parquet")
    assignments.to_parquet(root / "clustering/v1/cluster_assignments.parquet")
    np.save(root / "embeddings/bge-small-en-v1.5-v1/embeddings.npy", embeddings)

    embedding_hash = sha256_file(root / "embeddings/bge-small-en-v1.5-v1/embeddings.npy")

    (root / "embeddings/bge-small-en-v1.5-v1/manifest.json").write_text(
        json.dumps(
            {
                "dataset_sha256": sha256_file(root / "dataset_selected.parquet"),
                "embedding_file_sha256": embedding_hash,
                "article_count": n,
            }
        )
    )
    (root / "clustering/v1/manifest.json").write_text(
        json.dumps(
            {
                "dataset_articles": n,
                "embedding_sha256": embedding_hash,
                "files_sha256": {
                    "cluster_assignments.parquet": sha256_file(
                        root / "clustering/v1/cluster_assignments.parquet"
                    )
                },
            }
        )
    )


def test_load_representative_inputs_synthetic_ok(tmp_path):
    _write_artifacts(tmp_path)

    articles, embeddings = rep.load_representative_inputs(tmp_path)

    assert embeddings.shape == (6, 4)
    assert articles["openalex_id"].tolist() == [f"W{i}" for i in range(6)]
    assert {"title", "abstract", "publication_year", "topics"} <= set(articles.columns)
    assert articles["title"].iloc[2] == "Título 2"
    assert articles["openalex_field"].eq("Física").all()


def test_load_representative_inputs_detects_embedding_hash_mismatch(tmp_path):
    _write_artifacts(tmp_path)
    path = tmp_path / "embeddings/bge-small-en-v1.5-v1/embeddings.npy"
    embeddings = np.load(path)
    embeddings[0, 0] += 0.01
    np.save(path, embeddings)

    with pytest.raises(ValueError, match="Checksum divergente"):
        rep.load_representative_inputs(tmp_path)


def test_load_representative_inputs_rejects_unnormalized_embeddings(tmp_path):
    def scale(dataset, embeddings):
        return dataset, embeddings * 2

    _write_artifacts(tmp_path, mutate=scale)

    with pytest.raises(ValueError, match="normalizados"):
        rep.load_representative_inputs(tmp_path)


def test_load_representative_inputs_rejects_wrong_shape(tmp_path):
    def truncate(dataset, embeddings):
        return dataset, embeddings[:-1]

    _write_artifacts(tmp_path, mutate=truncate)

    with pytest.raises(ValueError, match="incompatíveis"):
        rep.load_representative_inputs(tmp_path)


def test_load_representative_inputs_rejects_non_finite(tmp_path):
    def poison(dataset, embeddings):
        embeddings = embeddings.copy()
        embeddings[0, 0] = np.nan

        return dataset, embeddings

    _write_artifacts(tmp_path, mutate=poison)

    with pytest.raises(ValueError, match="não finitos"):
        rep.load_representative_inputs(tmp_path)
