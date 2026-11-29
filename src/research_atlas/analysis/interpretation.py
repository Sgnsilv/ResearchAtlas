"""Consolida a interpretação da Issue #09 em um pacote público reproduzível."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from research_atlas.analysis import validation_agreement as agreement
from research_atlas.analysis.bridges import MIN_OTHER_AREA_SHARE, MIN_TOPIC_SCORE, N_NEIGHBORS
from research_atlas.analysis.composition import PRIMARY_CONFIG
from research_atlas.analysis.representatives import (
    build_representative_analysis,
    load_representative_inputs,
)
from research_atlas.analysis.validation_sample import INPUT_FILES
from research_atlas.evaluation.pipeline import PROCESSED_DIR, sha256_file, verify_sha256

SCHEMA_VERSION = 1
ARTIFACT_FILES = (
    "cluster_composition.csv",
    "characteristic_terms.csv",
    "representative_articles.csv",
    "openalex_topics.csv",
    "thematic_contrasts.csv",
    "bridge_summary.json",
    "validation_summary.json",
)
VALIDATION_INPUTS = (
    "validation_key.csv", "reviewer_1.csv", "reviewer_2.csv",
    "reviewer_1_preenchido.csv", "reviewer_2_preenchido.csv",
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_validation(validation_dir: Path) -> tuple[dict, set[str]]:
    """Confere as avaliações e decisões locais e retorna apenas agregados publicáveis."""
    agreement_dir = validation_dir / "agreement/v1"
    original = _read_json(agreement_dir / "agreement_metrics.json")
    for name in VALIDATION_INPUTS:
        verify_sha256(validation_dir / name, original["input_sha256"][name])
    aligned = agreement.load_aligned_reviews(validation_dir)
    metrics = agreement.agreement_by_block(aligned)
    if metrics != original["blocks"]:
        raise ValueError("As métricas não correspondem às avaliações originais")

    log = agreement.load_resolution_log(agreement_dir / "divergences.csv")
    decisions = log.loc[log["status"].eq("resolvido"), "consenso"].to_dict()
    divergences = agreement.build_divergences(aligned, decisions)
    if not divergences[["status", "consenso"]].equals(log):
        raise ValueError("O registro de resolução não cobre as divergências originais")

    blocks = {}
    for block, values in metrics.items():
        block_divergences = divergences.loc[divergences["block"].eq(block)]
        statuses = block_divergences["status"].value_counts()
        blocks[block] = {
            key: values[key]
            for key in (
                "items", "exact_matches", "agreement_percent", "cohen_kappa",
                "ordinal_items", "linear_weighted_kappa", "counts_human_by_ai",
            )
        }
        blocks[block]["ordinal_exclusions"] = len(values["ordinal_excluded_ids"])
        blocks[block]["divergences"] = len(block_divergences)
        blocks[block]["resolved"] = int(statuses.get("resolvido", 0))
        blocks[block]["pending"] = int(statuses.get("pendente", 0))
        blocks[block]["sample_groups"] = aligned.loc[aligned["block"].eq(block), "group"].value_counts().to_dict()
    summary = {
        "reviewers": ["uma avaliadora humana", "uma avaliação por IA"],
        "method": agreement.METHOD,
        "blocks": blocks,
    }
    return summary, set(aligned["openalex_id"])


def summarize_bridges(candidates: pd.DataFrame, articles: pd.DataFrame) -> dict:
    """Resume a tabela da Etapa 3 sem divulgar linhas individuais."""
    index = candidates["embedding_index"]
    if not index.is_unique or not index.between(0, len(articles) - 1).all():
        raise ValueError("Índices inválidos na tabela de candidatos")
    source = articles.iloc[index]
    for column, reference in (("openalex_id", "openalex_id"),
                              ("sampling_area", "sampling_area"), ("cluster", PRIMARY_CONFIG)):
        if candidates[column].tolist() != source[reference].tolist():
            raise ValueError(f"Candidatos desalinhados em {column}")
    for signal in ("s1", "s2", "s3", "in_cluster_7"):
        if not pd.api.types.is_bool_dtype(candidates[signal]) or candidates[signal].isna().any():
            raise ValueError(f"Sinal inválido: {signal}")
    eligible = candidates["s1"] | candidates["s2"]
    strong = candidates["s3"]
    if (not eligible.all() or
        not candidates["candidate_class"].eq(strong.map({True: "forte", False: "fraca"})).all() or
        not candidates["in_cluster_7"].eq(candidates["cluster"].eq(7)).all()):
        raise ValueError("Classes ou sinais incompatíveis na tabela de candidatos")

    pairs = Counter()
    sensitivity = Counter()
    for row in candidates.itertuples(index=False):
        for area in set(json.loads(row.sampling_areas)) - {row.sampling_area}:
            pairs[tuple(sorted((area, row.sampling_area)))] += 1
        topics = json.loads(row.topic_evidence)
        for cutoff in (MIN_TOPIC_SCORE, 0.20, 0.50):
            fields = {
                topic["field_id"] for topic in topics
                if topic["field_id"] and topic["score"] is not None and topic["score"] >= cutoff
            }
            if cutoff == MIN_TOPIC_SCORE and (len(fields) >= 2) != row.s3:
                raise ValueError("S3 incompatível com os scores dos tópicos")
            sensitivity[f"{cutoff:.2f}"] += len(fields) >= 2

    groups = {}
    for label, mask in (("cluster_7", candidates["in_cluster_7"]),
                        ("fora_cluster_7", ~candidates["in_cluster_7"])):
        groups[label] = {"candidates": int(mask.sum()), "strong": int((mask & strong).sum()),
                         "weak": int((mask & ~strong).sum())}
    return {
        "corpus_size": len(articles),
        "candidates": len(candidates),
        "strong": int(strong.sum()),
        "weak": int((~strong).sum()),
        "by_cluster_group": groups,
        "signal_counts": {signal: int(candidates[signal].sum()) for signal in ("s1", "s2", "s3")},
        "all_three_signals": int(candidates[["s1", "s2", "s3"]].all(axis=1).sum()),
        "area_pairs": [{"areas": list(pair), "articles": count} for pair, count in sorted(pairs.items())],
        "parameters": {"neighbor_k": N_NEIGHBORS, "min_other_area_share": MIN_OTHER_AREA_SHARE,
                       "min_topic_score": MIN_TOPIC_SCORE},
        "s3_strong_by_cutoff": dict(sensitivity),
        "s3_decision": "Corte reduzido de 0,50 para 0,10 após a primeira análise exploratória.",
    }


def build_tables(results: dict, validation_ids: set[str]) -> dict[str, pd.DataFrame]:
    composition = results["composition"]
    contrasts = [
        frame.assign(cluster=cluster, compared_to=b if cluster == a else a)
        for (a, b), by_cluster in results["pairwise"].items()
        for cluster, frame in by_cluster.items()
    ]
    representatives = results["representatives"]
    public = representatives.loc[~representatives["openalex_id"].isin(validation_ids)]
    return {
        "cluster_composition.csv": pd.concat([
            composition[f"summary_{dimension}"].assign(dimension=dimension)
            for dimension in ("area", "field")
        ], ignore_index=True),
        "characteristic_terms.csv": results["terms"],
        "representative_articles.csv": public,
        "openalex_topics.csv": results["topics"],
        "thematic_contrasts.csv": pd.concat(contrasts, ignore_index=True),
    }


def verify_package(directory: Path) -> None:
    manifest = _read_json(directory / "manifest.json")
    expected = set(ARTIFACT_FILES)
    if (
        manifest["schema_version"] != SCHEMA_VERSION
        or manifest["partition"] != PRIMARY_CONFIG
        or set(manifest["output_sha256"]) != expected
        or set(manifest["input_sha256"]) != set(INPUT_FILES)
    ):
        raise ValueError("Manifesto de interpretação incompatível")
    if {item.name for item in directory.iterdir()} != expected | {"manifest.json"}:
        raise ValueError("O diretório contém arquivos fora do pacote de interpretação")
    for name, digest in manifest["output_sha256"].items():
        verify_sha256(directory / name, digest)


def export_interpretation(processed_dir: Path, output_dir: Path) -> None:
    """Publica os derivados a partir de rótulos, rankings e avaliações existentes."""
    if output_dir.exists():
        raise FileExistsError(f"O diretório de saída já existe: {output_dir}")

    source = processed_dir / "interpretation"
    articles, embeddings = load_representative_inputs(processed_dir)
    interpretations = build_representative_analysis(articles, embeddings)
    validation, restricted_ids = summarize_validation(source / "validation/v1")
    candidates = pd.read_csv(source / "bridge_candidates.csv", encoding="utf-8-sig")
    bridges = summarize_bridges(candidates, articles)
    sample_manifest = _read_json(source / "validation/v1/validation_manifest.json")
    if bridges["s3_strong_by_cutoff"] != sample_manifest["s3_cutoff"]["strong_counts"]:
        raise ValueError("Sensibilidade de S3 divergente do manifesto da amostra")
    tables = build_tables(interpretations, restricted_ids)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "partition": PRIMARY_CONFIG,
        "input_sha256": {name: sha256_file(processed_dir / name) for name in INPUT_FILES},
        "representative_parameters": interpretations["parameters"],
        "validation_disclosure": "Somente agregados. Insumos individuais sob guarda local.",
        "representative_disclosure": "Artigos da amostra de validação omitidos da tabela pública.",
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "interpretation"
        staging.mkdir()
        for name, table in tables.items():
            table.to_csv(staging / name, index=False, lineterminator="\n")
        payloads = {"bridge_summary.json": bridges, "validation_summary.json": validation}
        for name, payload in payloads.items():
            (staging / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
        manifest["output_sha256"] = {name: sha256_file(staging / name) for name in ARTIFACT_FILES}
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        verify_package(staging)
        staging.rename(output_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify", action="store_true", help="Confere o manifesto de um pacote existente")
    args = parser.parse_args(argv)
    output = args.output_dir or args.processed_dir / "interpretation/v1"
    if args.verify:
        verify_package(output)
        for name, digest in _read_json(output / "manifest.json")["input_sha256"].items():
            verify_sha256(args.processed_dir / name, digest)
        print(f"Pacote verificado em {output}")
    else:
        export_interpretation(args.processed_dir, output)
        print(f"Pacote consolidado em {output}")


if __name__ == "__main__":
    main()
