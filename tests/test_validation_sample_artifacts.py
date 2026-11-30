"""Integração da amostragem e exportação cega com um corpus sintético."""

import codecs
import json

import numpy as np
import pandas as pd
import pytest

from research_atlas.analysis import validation_sample as validation
from research_atlas.evaluation.pipeline import sha256_file

REVIEW_COLUMNS = [
    "review_id",
    "block",
    "title",
    "abstract",
    "tema_proposto",
    "instrucoes",
    "avaliacao",
    "campos_identificados",
    "justificativa",
]


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    directory = tmp_path_factory.mktemp("validation")
    processed = directory / "processed"
    for name in validation.INPUT_FILES:
        file = processed / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(name.encode())
    rows = []
    for cluster in range(8):
        for member in range(24):
            index = len(rows)
            minority = member >= 20
            area = ("A", "B")[(cluster + minority) % 2]
            topics = [{"field": {"id": "F1"}, "score": 0.8}]
            if minority:
                topics.append({"field": {"id": "F2"}, "score": 0.15})
            rows.append({
                "embedding_index": index,
                "openalex_id": f"fixture-{index:03d}",
                "kmeans_k8": cluster,
                "agglomerative_ward_k8": cluster,
                "kmeans_k5": cluster % 2,
                "sampling_area": area,
                "openalex_field": "Fixture",
                "publication_year": 2023,
                "title": f"Título sintético {index}",
                "abstract": f"Resumo sintético {index}",
                "topics": json.dumps(topics),
            })
    articles = pd.DataFrame(rows)
    embeddings = np.repeat(np.eye(8), 24, axis=0)
    secret = bytes(range(32))
    before = {name: sha256_file(processed / name) for name in validation.INPUT_FILES}
    first, second, other = (directory / name for name in ("first", "second", "other"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(validation, "load_representative_inputs", lambda _: (articles, embeddings))
        validation.export_validation_sample(processed, first, secret=secret)
        validation.export_validation_sample(processed, second, secret=secret)
        validation.export_validation_sample(processed, other, secret=secret[::-1])
        with pytest.raises(FileExistsError):
            validation.export_validation_sample(processed, first, secret=secret)
    after = {name: sha256_file(processed / name) for name in validation.INPUT_FILES}
    return first, second, other, before, after, articles


def read_csv(directory, name):
    return pd.read_csv(directory / f"{name}.csv", keep_default_na=False)


def test_sample_counts_and_ids(package):
    directory, *_, articles = package
    key = read_csv(directory, "validation_key")
    assert len(key) == 56
    assert key["review_id"].is_unique
    assert key["openalex_id"].is_unique
    assert key.groupby(["block", "group"]).size().to_dict() == {
        ("A", "central"): 16, ("A", "random"): 16, ("B", "candidate"): 12, ("B", "control"): 12,
    }
    coherence = key[key["block"] == "A"]
    assert coherence.groupby(["kmeans_k8", "group"]).size().to_dict() == {
        (cluster, group): 2 for cluster in range(8) for group in ("central", "random")
    }
    dataset = articles.iloc[key["embedding_index"]]
    for column in ("openalex_id", "sampling_area", "publication_year"):
        assert dataset[column].tolist() == key[column].tolist()

    review = read_csv(directory, "reviewer_1").set_index("review_id").loc[key["review_id"]]
    for column in ("title", "abstract"):
        assert review[column].tolist() == dataset[column].map(validation._spreadsheet_text).tolist()


def test_reviewers_are_blind_and_receive_the_same_items_in_different_orders(package):
    directory, *_ = package
    review_1, review_2 = (read_csv(directory, f"reviewer_{i}") for i in (1, 2))
    key = read_csv(directory, "validation_key")
    assert review_1.columns.tolist() == review_2.columns.tolist() == REVIEW_COLUMNS
    assert review_1["review_id"].tolist() != review_2["review_id"].tolist()
    assert set(review_1["review_id"]) == set(key["review_id"])
    pd.testing.assert_frame_equal(
        review_1.set_index("review_id").sort_index(), review_2.set_index("review_id").sort_index()
    )
    assert review_1[["avaliacao", "campos_identificados", "justificativa"]].eq("").all().all()
    assert review_1.loc[review_1["block"] == "B", "tema_proposto"].eq("").all()
    assert review_1.groupby("block")["instrucoes"].nunique().eq(1).all()


def test_controls_match_area_and_year_and_have_no_signals(package):
    directory, *_ = package
    key = read_csv(directory, "validation_key")
    bridges = key[key["block"] == "B"]
    controls = bridges[bridges["group"] == "control"]
    candidates = bridges[bridges["group"] == "candidate"]
    assert not controls[["s1", "s2", "s3"]].any().any()
    assert candidates["candidate_class"].eq("forte").all()
    assert candidates["kmeans_k8"].ne(7).all()
    assert bridges["match_status"].eq("area_e_ano").all()
    for _, group in bridges.groupby("pair_id"):
        assert set(group["group"]) == {"candidate", "control"}
        assert len(group) == 2
        assert group["sampling_area"].nunique() == group["publication_year"].nunique() == 1


def test_exports_are_reproducible_and_preserve_original_artifacts(package):
    first, second, _, before, after, _ = package
    assert before == after
    manifest_text = (first / "validation_manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    assert "seed" not in manifest
    assert "secret" not in manifest
    assert bytes(range(32)).hex() not in manifest_text
    assert manifest["sampling_protocol"] == "hmac-sha256-v2"
    assert manifest["input_sha256"] == before
    assert manifest["s3_cutoff"]["strong_counts"] == {"0.10": 32, "0.20": 0, "0.50": 0}
    assert {path.name for path in first.iterdir()} == {
        "reviewer_1.csv", "reviewer_2.csv", "validation_key.csv", "validation_manifest.json",
    }
    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()
        if path.suffix == ".csv":
            assert path.read_bytes().startswith(codecs.BOM_UTF8)
            assert sha256_file(path) == manifest["output_sha256"][path.name]


def test_each_secret_changes_the_ids_and_random_draws(package):
    first, _, other, *_ = package
    first_key, other_key = (read_csv(folder, "validation_key") for folder in (first, other))
    assert first_key["review_id"].str.fullmatch(r"RA2-[a-f0-9]{32}").all()
    assert set(first_key["review_id"]).isdisjoint(other_key["review_id"])
    assert set(first_key["openalex_id"]) != set(other_key["openalex_id"])
    def central(key):
        return set(key.loc[key["group"] == "central", "openalex_id"])

    assert central(first_key) == central(other_key)
