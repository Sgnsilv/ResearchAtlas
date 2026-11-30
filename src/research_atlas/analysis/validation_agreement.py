"""Analisa a concordância original entre a avaliadora humana e a avaliação por IA."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from research_atlas.evaluation.pipeline import PROCESSED_DIR, sha256_file

VALIDATION_DIR = PROCESSED_DIR / "interpretation/validation/v1"
RESPONSES = ("avaliacao", "campos_identificados", "justificativa")
ITEM_COLUMNS = ("block", "title", "abstract", "tema_proposto", "instrucoes")
ORDINAL = {"A": ("não", "parcial", "sim"), "B": ("0", "1", "2")}
EXPECTED_SIZES = {"A": 32, "B": 24}

METHOD = (
    "A concordância exata e o κ nominal incluem indeterminado como categoria observada.",
    "O κ ponderado usa pesos lineares. Pares com indeterminado de qualquer lado "
    "ficam fora do cálculo ordinal.",
    "As métricas usam as respostas originais da avaliadora humana e da IA.",
    "A concordância descreve esta amostra. A classe forte é uma hipótese de triagem.",
)


def _read_by_id(path, required):
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: colunas ausentes {sorted(missing)}")
    if frame["review_id"].eq("").any() or not frame["review_id"].is_unique:
        raise ValueError(f"{path.name}: review_id vazio ou duplicado")
    return frame.set_index("review_id").sort_index()


def load_aligned_reviews(input_dir):
    """Alinha por ID e verifica blocos e conteúdo dos itens contra as planilhas cegas."""
    key = _read_by_id(
        input_dir / "validation_key.csv", ("review_id", "block", "openalex_id", "group")
    )
    if key["block"].value_counts().to_dict() != EXPECTED_SIZES:
        raise ValueError("A chave deve conter 32 itens no bloco A e 24 no B")

    aligned = key[["block", "openalex_id", "group"]].copy()
    first_template = None
    for number, origin in ((1, "humana"), (2, "ia")):
        name = f"reviewer_{number}"
        required = ("review_id", *ITEM_COLUMNS)
        template = _read_by_id(input_dir / f"{name}.csv", required)
        filled = _read_by_id(input_dir / f"{name}_preenchido.csv", (*required, *RESPONSES))
        if not template.index.equals(key.index) or not filled.index.equals(key.index):
            raise ValueError(f"{name}: review_id divergentes da chave")
        if not template["block"].equals(key["block"]):
            raise ValueError(f"{name}: blocos divergentes da chave")
        for column in ITEM_COLUMNS:
            if not filled[column].equals(template[column]):
                raise ValueError(f"{name}: conteúdo alterado em {column}")
        if first_template is None:
            aligned["title"] = template["title"]
            aligned["tema_proposto"] = template["tema_proposto"]
            first_template = template[list(ITEM_COLUMNS)]
        elif not template[list(ITEM_COLUMNS)].equals(first_template):
            raise ValueError("As planilhas cegas apresentam conteúdo diferente")
        for column in RESPONSES:
            aligned[f"{column}_{origin}"] = filled[column]
    return aligned


def _kappa(human, ai, labels, weights=None):
    if len(set(human) | set(ai)) < 2:
        return None
    return float(cohen_kappa_score(human, ai, labels=labels, weights=weights))


def agreement_by_block(aligned):
    """Calcula concordância bruta, κ nominal e κ linear por bloco."""
    results = {}
    for block, ordered in ORDINAL.items():
        categories = [*ordered, "indeterminado"]
        items = aligned.loc[aligned["block"].eq(block)]
        human, ai = items["avaliacao_humana"], items["avaliacao_ia"]
        for origin, responses in (("humana", human), ("ia", ai)):
            invalid = responses[~responses.isin(categories)]
            if not invalid.empty:
                raise ValueError(f"Bloco {block}: avaliação {origin} inválida em {', '.join(invalid.index)}")
        ordinal = human.isin(ordered) & ai.isin(ordered)
        matches = int(human.eq(ai).sum())
        table = pd.crosstab(human, ai).reindex(index=categories, columns=categories, fill_value=0)
        results[block] = {
            "items": len(items),
            "exact_matches": matches,
            "agreement_percent": 100 * matches / len(items) if len(items) else None,
            "cohen_kappa": _kappa(human, ai, categories),
            "ordinal_items": int(ordinal.sum()),
            "ordinal_excluded_ids": items.index[~ordinal].tolist(),
            "linear_weighted_kappa": _kappa(human[ordinal], ai[ordinal], list(ordered), "linear"),
            "counts_human_by_ai": {
                response: {other: int(table.at[response, other]) for other in categories}
                for response in categories
            },
        }
    return results


def build_divergences(aligned, consensuses):
    """Acrescenta decisões explícitas somente à tabela de divergências."""
    divergences = aligned.loc[aligned["avaliacao_humana"].ne(aligned["avaliacao_ia"])].copy()
    divergences["status"] = "pendente"
    divergences["consenso"] = ""
    for review_id, response in consensuses.items():
        if review_id not in divergences.index:
            raise ValueError(f"{review_id}: consenso sem divergência original")
        block = divergences.at[review_id, "block"]
        if response not in (*ORDINAL[block], "indeterminado"):
            raise ValueError(f"{review_id}: consenso inválido para o bloco {block}")
        divergences.loc[review_id, ["status", "consenso"]] = ["resolvido", response]
    return divergences


def load_resolution_log(path):
    """Lê decisões já registradas em um CSV local de divergências."""
    log = _read_by_id(path, ("review_id", "status", "consenso"))
    resolved = log["status"].eq("resolvido")
    if not log["status"].isin(("pendente", "resolvido")).all():
        raise ValueError("Status de resolução inválido")
    if not resolved.equals(log["consenso"].ne("")):
        raise ValueError("Status de resolução incompatível com o consenso registrado")
    return log[["status", "consenso"]]


def _quote(text):
    return "\n".join(f"> {line}" for line in text.split("\n"))


def _format_metric(value):
    return "indefinido" if value is None else f"{value:.3f}".replace(".", ",")


def format_report(metrics, divergences):
    resolved = int(divergences["status"].eq("resolvido").sum())
    lines = [
        "# Concordância entre a avaliadora humana e a avaliação por IA",
        "",
        "| Bloco | Iguais / total | Concordância (%) | κ de Cohen | κ linear | Pares ordinais |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for block, result in metrics.items():
        lines.append(
            f"| {block} | {result['exact_matches']} / {result['items']} | "
            f"{_format_metric(result['agreement_percent'])} | {_format_metric(result['cohen_kappa'])} | "
            f"{_format_metric(result['linear_weighted_kappa'])} | {result['ordinal_items']} |"
        )
    lines.extend(["", *[f"- {note}" for note in METHOD], ""])
    for block, result in metrics.items():
        if result["ordinal_excluded_ids"]:
            excluded = ", ".join(result["ordinal_excluded_ids"])
            lines.append(f"- Itens excluídos do cálculo ordinal no bloco {block} — {excluded}.")
    lines.extend([
        "", "## Divergências", "",
        f"{len(divergences)} divergências originais, com {resolved} consensos registrados "
        f"e {len(divergences) - resolved} pendências.", "",
    ])
    for review_id, row in divergences.iterrows():
        decision = f"resolvido com consenso `{row.consenso}`" if row.consenso else "pendente"
        lines.extend([
            f"### {review_id} · Bloco {row.block}", "",
            f"{row.title}", "",
            f"**Resolução** — {decision}.", "",
            f"**Avaliadora humana** — `{row.avaliacao_humana}`", "",
            _quote(row.justificativa_humana), "",
            f"**Avaliação por IA** — `{row.avaliacao_ia}`", "",
            _quote(row.justificativa_ia), "",
        ])
    return "\n".join(lines)


def export_agreement(input_dir, output_dir, *, consensuses=None):
    """Grava os derivados em um diretório novo e registra os hashes das fontes."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"O diretório de saída já existe: {output_dir}")

    names = ("validation_key.csv", "reviewer_1.csv", "reviewer_2.csv",
             "reviewer_1_preenchido.csv", "reviewer_2_preenchido.csv")
    hashes = {name: sha256_file(input_dir / name) for name in names}
    aligned = load_aligned_reviews(input_dir)
    metrics = agreement_by_block(aligned)
    divergences = build_divergences(aligned, consensuses or {})
    if hashes != {name: sha256_file(input_dir / name) for name in names}:
        raise ValueError("Os arquivos de entrada mudaram durante a análise")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "agreement"
        staging.mkdir()
        aligned.to_csv(staging / "aligned_reviews.csv", encoding="utf-8-sig")
        divergences.to_csv(staging / "divergences.csv", encoding="utf-8-sig")
        (staging / "divergences.md").write_text(format_report(metrics, divergences), encoding="utf-8")
        payload = {
            "sources": {"humana": names[-2], "ia": names[-1]},
            "input_sha256": hashes,
            "method": METHOD,
            "ordinal_categories": ORDINAL,
            "blocks": metrics,
        }
        (staging / "agreement_metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staging.rename(output_dir)
    return metrics, divergences


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--consensus-csv", type=Path, help="Registro local com decisões já revisadas")
    args = parser.parse_args(argv)
    output = args.output_dir or args.validation_dir / "agreement/v1"
    decisions = {}
    if args.consensus_csv:
        log = load_resolution_log(args.consensus_csv)
        decisions = log.loc[log["status"].eq("resolvido"), "consenso"].to_dict()
    metrics, divergences = export_agreement(args.validation_dir, output, consensuses=decisions)
    for block, result in metrics.items():
        print(f"Bloco {block}: {result['exact_matches']}/{result['items']} respostas iguais")
    print(f"{len(divergences)} divergências registradas em {output}")


if __name__ == "__main__":
    main()
