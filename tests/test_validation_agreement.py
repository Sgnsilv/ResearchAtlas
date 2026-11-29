"""Testes das métricas e da publicação da concordância humano–IA."""

import json

import pandas as pd
import pytest

from research_atlas.analysis import validation_agreement as agreement

TEST_DECISIONS = {"RA-009": "parcial", "RA-010": "2", "RA-014": "2"}


def test_metrics_keep_indeterminate_nominal_and_exclude_it_from_linear_kappa():
    responses = pd.DataFrame(
        {
            "block": ["A"] * 4 + ["B"],
            "avaliacao_humana": ["não", "parcial", "sim", "sim", "indeterminado"],
            "avaliacao_ia": ["não", "sim", "sim", "indeterminado", "indeterminado"],
        },
        index=["RA-001", "RA-002", "RA-003", "RA-004", "RA-005"],
    )
    result = agreement.agreement_by_block(responses)
    a, b = result["A"], result["B"]
    assert a["agreement_percent"] == 50
    assert a["cohen_kappa"] == pytest.approx(3 / 11)
    assert a["linear_weighted_kappa"] == pytest.approx(2 / 3)
    assert a["ordinal_items"] == 3
    assert a["ordinal_excluded_ids"] == ["RA-004"]
    assert a["counts_human_by_ai"]["sim"]["indeterminado"] == 1
    assert b["agreement_percent"] == 100
    assert b["cohen_kappa"] is None
    assert b["linear_weighted_kappa"] is None


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    ids = [f"RA-{index:03}" for index in range(1, 57)]
    blocks = ["A" if i <= 33 and i not in {10, 14} or i == 34 else "B"
              for i in range(1, 57)]
    base = pd.DataFrame(
        {
            "review_id": ids,
            "block": blocks,
            "title": ["Title"] * 56,
            "abstract": ["Abstract"] * 56,
            "tema_proposto": [""] * 56,
            "instrucoes": [""] * 56,
        }
    )
    key = base[["review_id", "block"]].assign(group="sample", openalex_id=ids)
    key.to_csv(source / "validation_key.csv", index=False)
    for reviewer in (1, 2):
        template = base.assign(avaliacao="", campos_identificados="", justificativa="")
        template.to_csv(source / f"reviewer_{reviewer}.csv", index=False, encoding="utf-8-sig")
        filled = template.set_index("review_id").copy()
        filled["avaliacao"] = filled["block"].map({"A": "sim", "B": "1"})
        filled["campos_identificados"] = "NA"
        filled["justificativa"] = f'  Justificativa {reviewer}, com "aspas".\nSegunda linha.  '
        if reviewer == 2:
            filled.loc["RA-009", "avaliacao"] = "parcial"
            filled.loc[["RA-010", "RA-014", "RA-056"], "avaliacao"] = "2"
            filled = filled.iloc[::-1]
        filled.to_csv(source / f"reviewer_{reviewer}_preenchido.csv", encoding="utf-8-sig")
    return source


def test_exports_are_reproducible_and_consensus_preserves_originals(inputs, tmp_path):
    before = {p.name: p.read_bytes() for p in inputs.iterdir()}
    first, second = tmp_path / "first", tmp_path / "second"
    agreement.export_agreement(inputs, first, consensuses=TEST_DECISIONS)
    agreement.export_agreement(inputs, second, consensuses={})
    repeated = tmp_path / "repeated"
    agreement.export_agreement(inputs, repeated, consensuses=TEST_DECISIONS)

    assert before == {p.name: p.read_bytes() for p in inputs.iterdir()}
    assert {p.name for p in first.iterdir()} == {
        "aligned_reviews.csv", "divergences.csv", "divergences.md", "agreement_metrics.json",
    }
    for file in first.iterdir():
        assert file.read_bytes() == (repeated / file.name).read_bytes()
    for name in ("agreement_metrics.json", "aligned_reviews.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()

    divergences = pd.read_csv(first / "divergences.csv", dtype=str, keep_default_na=False)
    divergences = divergences.set_index("review_id")
    assert divergences.index.tolist() == ["RA-009", "RA-010", "RA-014", "RA-056"]
    assert divergences["consenso"].to_dict() == {**TEST_DECISIONS, "RA-056": ""}
    assert divergences["status"].to_dict() == {
        "RA-009": "resolvido", "RA-010": "resolvido", "RA-014": "resolvido", "RA-056": "pendente",
    }
    assert divergences.at["RA-010", "avaliacao_ia"] == "2"
    assert divergences.at["RA-009", "campos_identificados_humana"] == "NA"
    assert divergences.at["RA-009", "justificativa_humana"] == (
        '  Justificativa 1, com "aspas".\nSegunda linha.  '
    )
    report = (first / "divergences.md").read_text()
    assert all(f"### {review_id}" in report for review_id in divergences.index)
    assert "Avaliadora humana" in report
    assert "Avaliação por IA" in report
    metrics = json.loads((first / "agreement_metrics.json").read_text())
    assert metrics["blocks"]["A"]["exact_matches"] == 31
    assert metrics["blocks"]["B"]["exact_matches"] == 21


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("review_id", "RA-002", "vazio ou duplicado"),
        ("review_id", "RA-099", "divergentes da chave"),
        ("abstract", "edited", "conteúdo alterado em abstract"),
        ("block", "B", "conteúdo alterado em block"),
        ("avaliacao", "inválido", "avaliação ia inválida"),
    ],
)
def test_rejects_invalid_input_without_publishing(inputs, tmp_path, column, value, message):
    path = inputs / "reviewer_2_preenchido.csv"
    filled = pd.read_csv(path, dtype=str, keep_default_na=False)
    filled.loc[filled["review_id"] == "RA-001", column] = value
    filled.to_csv(path, index=False, encoding="utf-8-sig")
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match=message):
        agreement.export_agreement(inputs, output)
    assert not output.exists()


def test_rejects_consensus_for_an_item_without_disagreement(inputs):
    aligned = agreement.load_aligned_reviews(inputs)
    with pytest.raises(ValueError, match="consenso sem divergência original"):
        agreement.build_divergences(aligned, {"RA-001": "sim"})
