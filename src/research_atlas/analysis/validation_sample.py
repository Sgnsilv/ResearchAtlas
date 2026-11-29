"""Prepara novas amostras cegas com um segredo externo à publicação."""

import argparse
import hmac
import json
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from research_atlas.analysis.bridges import (
    MIN_TOPIC_SCORE,
    build_bridge_analysis,
    openalex_topic_evidence,
)
from research_atlas.analysis.composition import PRIMARY_CONFIG
from research_atlas.analysis.representatives import load_representative_inputs, select_representatives
from research_atlas.evaluation.pipeline import PROCESSED_DIR, sha256_file

N_CANDIDATES = 12
SECRET_BYTES = 32
SAMPLING_PROTOCOL = "hmac-sha256-v2"
THEMES = {
    0: "Diagnóstico de falhas e manutenção preditiva industrial",
    1: "Estrutura molecular e microscopia eletrônica",
    2: "Observação e caracterização de objetos e fenômenos astronômicos",
    3: "Controle, robótica e sistemas autônomos",
    4: "Genética e genômica",
    5: "Previsão de clima e tempo e sensoriamento ambiental",
    6: "Diagnóstico clínico e análise computacional de imagens médicas",
    7: "Panoramas de IA em saúde, ética e educação",
}
QUESTIONS = {
    "A": ("O artigo corresponde ao tema proposto? Preencha avaliação com sim, parcial, "
          "não ou indeterminado. Justifique pelo problema, método ou objeto estudado."),
    "B": ("O artigo combina substantivamente conhecimentos ou métodos de campos distintos? "
          "Preencha avaliação com 0 (ausente), 1 (combinação parcial), 2 (integração "
          "substantiva) ou indeterminado. Em campos_identificados, indique os campos "
          "quando identificáveis. Justifique como eles se relacionam no estudo."),
}
INPUT_FILES = (
    "dataset_selected.parquet",
    "embeddings/bge-small-en-v1.5-v1/metadata.parquet",
    "embeddings/bge-small-en-v1.5-v1/embeddings.npy",
    "embeddings/bge-small-en-v1.5-v1/manifest.json",
    "clustering/v1/cluster_assignments.parquet",
    "clustering/v1/manifest.json",
)


def _validate_secret(secret: bytes) -> None:
    if not isinstance(secret, bytes) or len(secret) != SECRET_BYTES:
        raise ValueError(f"O segredo deve conter {SECRET_BYTES} bytes binários aleatórios")


def _derive(secret: bytes, domain: str, value: str = "") -> bytes:
    message = f"researchatlas/validation/v2/{domain}/{value}".encode("utf-8")
    return hmac.digest(secret, message, "sha256")


def _rng(secret: bytes, domain: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(_derive(secret, domain), "big"))


def select_coherence(articles, embeddings, rng):
    central, _, clusters, _ = select_representatives(
        articles, embeddings, n_nearest=2, n_random=0, n_minority=0
    )
    if set(clusters) != set(THEMES):
        raise ValueError("O Bloco A requer os oito clusters de kmeans_k8")

    rows = []
    for cluster in clusters:
        members = np.flatnonzero(articles[PRIMARY_CONFIG].to_numpy() == cluster)
        nearest = central.loc[central["cluster"] == cluster, "embedding_index"].to_numpy()
        remaining = np.setdiff1d(members, nearest)
        if len(remaining) < 2:
            raise ValueError(f"Cluster {cluster} sem quatro artigos distintos")
        rows.extend({"embedding_index": int(i), "group": "central"} for i in nearest)
        rows.extend(
            {"embedding_index": int(i), "group": "random"}
            for i in rng.choice(remaining, size=2, replace=False)
        )
    return rows


def select_bridge_candidates(candidates, excluded, rng, n=N_CANDIDATES):
    """Prioriza pares inéditos e itens de fora do cluster 7, com desempate aleatório."""
    strong = candidates[
        candidates["candidate_class"].eq("forte") & ~candidates["embedding_index"].isin(excluded)
    ]
    remaining = list(strong.iloc[rng.permutation(len(strong))].itertuples(index=False))
    if len(remaining) < n:
        raise ValueError("Candidatos fortes distintos insuficientes para o Bloco B")

    pairs = {
        row.embedding_index: {
            tuple(sorted((row.sampling_area, area)))
            for area in row.sampling_areas
            if area != row.sampling_area
        }
        for row in remaining
    }
    covered = set()
    area_counts = Counter()
    selected = []
    for _ in range(n):
        position = min(
            range(len(remaining)),
            key=lambda i: (
                -len(pairs[remaining[i].embedding_index] - covered),
                remaining[i].in_cluster_7,
                area_counts[remaining[i].sampling_area],
            ),
        )
        row = remaining.pop(position)
        covered.update(pairs[row.embedding_index])
        area_counts[row.sampling_area] += 1
        selected.append(row.embedding_index)
    return selected


def match_controls(candidates, controls, rng):
    """Reserva os pareamentos exatos antes de aceitar diferenças de ano.

    Os índices identificam linhas alinhadas do corpus. Controles de outra área
    preenchem vagas remanescentes como itens sem par.
    """
    available = list(controls.iloc[rng.permutation(len(controls))].index)
    if len(available) < len(candidates):
        raise ValueError("Controles distintos insuficientes para o Bloco B")

    control_info = {
        index: (row.sampling_area, int(row.publication_year))
        for index, row in controls.iterrows()
    }
    matched = {}
    for exact in (True, False):
        for index, candidate in candidates.iterrows():
            if index in matched:
                continue
            year = int(candidate.publication_year)
            same_area = [
                i for i in available
                if control_info[i][0] == candidate.sampling_area
                and (not exact or control_info[i][1] == year)
            ]
            if same_area:
                control = min(same_area, key=lambda i: abs(control_info[i][1] - year))
                available.remove(control)
                matched[index] = (control, control_info[control][1] - year)

    missing = len(candidates) - len(matched)
    return matched, available[:missing]


def _topic_fields(topics, minimum):
    return {t["field_id"] for t in topics if t["field_id"] and t["score"] is not None
            and t["score"] >= minimum}


def _select_bridges(articles, candidates, excluded, topic_fields, secret):
    selected = select_bridge_candidates(candidates, excluded, _rng(secret, "candidates"))
    controls = articles.loc[
        ~articles.index.isin(excluded | set(candidates["embedding_index"]))
        & ~topic_fields.map(lambda fields: len(fields) >= 2)
    ]
    matched, unpaired = match_controls(articles.loc[selected], controls, _rng(secret, "controls"))
    rows = []
    for position, index in enumerate(selected, start=1):
        pair = matched.get(index)
        info = {"pair_id": "", "match_status": "sem_par", "year_gap": None}
        if pair is not None:
            control, gap = pair
            info = {
                "pair_id": f"P{position:02d}",
                "match_status": "area_e_ano" if gap == 0 else "somente_area",
                "year_gap": gap,
            }
            rows.append({"embedding_index": control, "group": "control", **info})
        rows.append({"embedding_index": index, "group": "candidate", **info})

    rows.extend(
        {"embedding_index": i, "group": "control", "pair_id": "",
         "match_status": "sem_par", "year_gap": None}
        for i in unpaired
    )
    return rows


def _spreadsheet_text(value):
    # Neutraliza fórmulas ao abrir texto do corpus em editores de planilhas.
    if value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def build_validation_sample(articles, embeddings, *, secret: bytes):
    """Gera as planilhas e a chave de uma nova amostra a partir do segredo."""
    _validate_secret(secret)
    articles = articles.reset_index(drop=True)
    bridge_analysis = build_bridge_analysis(articles, embeddings)
    candidates = bridge_analysis["candidates"]
    topics = articles["topics"].map(lambda value: openalex_topic_evidence(value, MIN_TOPIC_SCORE))
    topic_fields = topics.map(lambda entries: _topic_fields(entries, MIN_TOPIC_SCORE))
    block_a = select_coherence(articles, embeddings, _rng(secret, "coherence"))
    excluded = {row["embedding_index"] for row in block_a}
    block_b = _select_bridges(articles, candidates, excluded, topic_fields, secret)
    sample = pd.DataFrame(
        [{"block": "A", **row} for row in block_a] + [{"block": "B", **row} for row in block_b]
    )

    details = articles.loc[
        sample["embedding_index"], ["title", "abstract", "openalex_id", "sampling_area",
                                   "publication_year", PRIMARY_CONFIG]
    ].reset_index(drop=True)
    review_ids = [
        "RA2-" + _derive(secret, "review-id", identifier)[:16].hex()
        for identifier in details["openalex_id"]
    ]
    sample.insert(0, "review_id", review_ids)
    reviewers = sample[["review_id", "block"]].copy()
    reviewers["title"] = details["title"].map(_spreadsheet_text)
    reviewers["abstract"] = details["abstract"].map(_spreadsheet_text)
    reviewers["tema_proposto"] = details[PRIMARY_CONFIG].map(THEMES).where(sample["block"].eq("A"), "")
    reviewers["instrucoes"] = sample["block"].map(QUESTIONS)
    reviewers[["avaliacao", "campos_identificados", "justificativa"]] = ""

    key = pd.concat([sample, details.drop(columns=["title", "abstract"])], axis=1)
    evidence = candidates.set_index("embedding_index").reindex(sample["embedding_index"])
    key["candidate_class"] = evidence["candidate_class"].fillna("").to_numpy()
    for signal in ("s1", "s2"):
        key[signal] = evidence[signal].eq(True).to_numpy()
    key["s3"] = topic_fields.iloc[sample["embedding_index"]].map(lambda fields: len(fields) >= 2).to_numpy()
    key["sampling_areas"] = [
        json.dumps(areas if isinstance(areas, list) else [area], ensure_ascii=False)
        for area, areas in zip(key["sampling_area"], evidence["sampling_areas"])
    ]
    key["year_gap"] = key["year_gap"].astype("Int64")
    frames = {
        f"reviewer_{number}.csv": reviewers.iloc[
            _rng(secret, f"reviewer-{number}").permutation(len(reviewers))
        ].reset_index(drop=True)
        for number in (1, 2)
    }
    frames["validation_key.csv"] = key.sort_values("review_id", ignore_index=True)
    screened_topics = topics.iloc[candidates["embedding_index"]]
    manifest = {
        "sampling_protocol": SAMPLING_PROTOCOL,
        "bge_partition": PRIMARY_CONFIG,
        "sample_sizes": {"A": len(block_a), "B": len(block_b)},
        "methods": {
            "A": "Dois centrais por cosseno ao centróide e dois sorteados entre os demais por cluster.",
            "B": "Candidatos fortes priorizados por cobertura de pares, seguidos pela preferência "
                 "por artigos fora do cluster 7 e pela diversidade da área de origem. "
                 "Controles com S1, S2 e S3 ausentes. O Bloco A fica excluído da seleção.",
            "matching": "Primeiro área e ano exatos. Em seguida, mesma área e ano disponível "
                        "mais próximo. Sem controle da mesma área, itens são mantidos sem par.",
        },
        "s3_cutoff": {
            "chosen": MIN_TOPIC_SCORE,
            "decision": "Ajustado de 0,50 para 0,10 após observar zero candidatos fortes com 0,50.",
            "scope": "Candidatos da Etapa 3 com S1 ou S2, antes da amostragem.",
            "strong_counts": {
                f"{cutoff:.2f}": sum(len(_topic_fields(entries, cutoff)) >= 2 for entries in screened_topics)
                for cutoff in (MIN_TOPIC_SCORE, 0.20, 0.50)
            },
        },
        "limitations": [
            "A classe forte é uma hipótese de triagem. A sensibilidade não foi definida antes dos resultados.",
            "No Bloco A o tema provisório é apresentado para comparar com o artigo.",
            "Pareamentos controlam apenas área de amostragem e ano, quando disponíveis.",
            "A seleção dirigida e o tamanho da amostra limitam a generalização.",
        ],
    }
    return frames, manifest


def export_validation_sample(processed_dir, output_dir, *, secret: bytes):
    """Publica o pacote completo em um diretório novo, preservando revisões existentes."""
    _validate_secret(secret)
    processed_dir, output_dir = Path(processed_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"O diretório de saída já existe: {output_dir}")

    inputs = {name: sha256_file(processed_dir / name) for name in INPUT_FILES}
    articles, embeddings = load_representative_inputs(processed_dir)
    frames, manifest = build_validation_sample(articles, embeddings, secret=secret)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "sample"
        staging.mkdir(mode=0o700)
        for name, frame in frames.items():
            frame.to_csv(staging / name, index=False, encoding="utf-8-sig")
        manifest["input_sha256"] = inputs
        manifest["output_sha256"] = {name: sha256_file(staging / name) for name in frames}
        (staging / "validation_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--secret-file", type=Path, required=True,
        help="Arquivo local com 32 bytes binários aleatórios",
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    try:
        secret = args.secret_file.read_bytes()
        _validate_secret(secret)
    except OSError:
        parser.error("Não foi possível ler o arquivo de segredo")
    except ValueError as error:
        parser.error(str(error))
    output = args.output_dir or args.processed_dir / "interpretation/validation/v2"
    export_validation_sample(args.processed_dir, output, secret=secret)
    print(f"Amostra de validação exportada em {output} ({time.perf_counter() - started:.2f}s)")


if __name__ == "__main__":
    main()
