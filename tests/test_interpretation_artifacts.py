"""Integridade e reprodutibilidade da consolidação, com avaliações fictícias."""

import json
import shutil

import pandas as pd
import pytest

from research_atlas.analysis import interpretation, validation_agreement
from research_atlas.analysis.representatives import load_representative_inputs, select_representatives
from research_atlas.evaluation.pipeline import PROCESSED_DIR, sha256_file

PRIVATE_NOTE = "JUSTIFICATIVA FICTÍCIA RESTRITA"


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    root = tmp_path_factory.mktemp("interpretation")
    processed = root / "processed"
    for name in interpretation.INPUT_FILES:
        path = processed / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(PROCESSED_DIR / name)

    articles, embeddings = load_representative_inputs(processed)
    representatives, *_ = select_representatives(articles, embeddings)
    first = int(representatives.iloc[0]["embedding_index"])
    indices = [first, *[i for i in range(56) if i != first]][:56]
    relevant = articles.iloc[indices].reset_index(drop=True)
    review_ids = [f"RA-TEST-{i:03}" for i in range(56)]
    blocks = ["A"] * 32 + ["B"] * 24
    validation_dir = processed / "interpretation/validation/v1"
    validation_dir.mkdir(parents=True)

    sample = relevant[["title", "abstract"]].assign(
        review_id=review_ids, block=blocks, tema_proposto="", instrucoes=""
    )
    key = relevant[["openalex_id"]].assign(
        review_id=review_ids, block=blocks, group=["random"] * 32 + ["candidate"] * 12 + ["control"] * 12
    )
    key.to_csv(validation_dir / "validation_key.csv", index=False)
    for number in (1, 2):
        sample.to_csv(validation_dir / f"reviewer_{number}.csv", index=False)
        filled = sample.assign(
            avaliacao=["sim"] * 32 + ["1"] * 24, campos_identificados="", justificativa=PRIVATE_NOTE
        )
        if number == 2:
            filled.loc[0, "avaliacao"] = "parcial"
            filled.loc[32, "avaliacao"] = "2"
        filled.to_csv(validation_dir / f"reviewer_{number}_preenchido.csv", index=False)
    validation_agreement.export_agreement(
        validation_dir, validation_dir / "agreement/v1", consensuses={review_ids[0]: "sim"}
    )

    article = articles.iloc[first]
    pd.DataFrame([{
        "embedding_index": first,
        "openalex_id": article["openalex_id"],
        "sampling_area": article["sampling_area"],
        "cluster": article["kmeans_k8"],
        "in_cluster_7": article["kmeans_k8"] == 7,
        "s1": True, "s2": False, "s3": True, "candidate_class": "forte",
        "sampling_areas": json.dumps([article["sampling_area"]]),
        "topic_evidence": json.dumps([{"field_id": "F1", "score": 0.8}, {"field_id": "F2", "score": 0.15}]),
    }]).to_csv(processed / "interpretation/bridge_candidates.csv", index=False)
    (validation_dir / "validation_manifest.json").write_text(
        json.dumps({"s3_cutoff": {"strong_counts": {"0.10": 1, "0.20": 0, "0.50": 0}}}),
        encoding="utf-8",
    )

    sources = [p for p in processed.rglob("*") if p.is_file()]
    before = {p: sha256_file(p) for p in sources}
    one, two = root / "one", root / "two"
    interpretation.export_interpretation(processed, one)
    interpretation.export_interpretation(processed, two)
    return one, two, before, set(relevant["openalex_id"])


def test_consolidation_is_reproducible_and_preserves_sources(package):
    one, two, before, _ = package
    assert before == {p: sha256_file(p) for p in before}
    assert {p.name for p in one.iterdir()} == {*interpretation.ARTIFACT_FILES, "manifest.json"}
    interpretation.verify_package(one)
    for path in one.iterdir():
        assert path.read_bytes() == (two / path.name).read_bytes()


def test_consolidation_exports_only_aggregate_validation_and_external_examples(package):
    one, _, _, restricted = package
    representatives = pd.read_csv(one / "representative_articles.csv")
    assert set(representatives["openalex_id"]).isdisjoint(restricted)
    assert not representatives.empty
    for path in one.iterdir():
        contents = path.read_text(encoding="utf-8")
        assert "RA-TEST-" not in contents
        assert PRIVATE_NOTE not in contents
        assert "validation_key.csv" not in contents
        assert "preenchido" not in contents
    blocks = json.loads((one / "validation_summary.json").read_text())["blocks"]
    assert blocks["A"]["exact_matches"] == 31
    assert blocks["A"]["resolved"] == 1
    assert blocks["B"]["exact_matches"] == 23
    assert blocks["B"]["pending"] == 1
    assert "ordinal_excluded_ids" not in blocks["A"]


def test_verification_detects_tampering_and_unexpected_files(package, tmp_path):
    first, *_ = package
    copy = tmp_path / "copy"
    shutil.copytree(first, copy)
    extra = copy / "validation_key.csv"
    extra.touch()
    with pytest.raises(ValueError, match="fora do pacote"):
        interpretation.verify_package(copy)
    extra.unlink()
    (copy / "bridge_summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum divergente"):
        interpretation.verify_package(copy)
