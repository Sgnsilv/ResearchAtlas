"""Geração reproduzível das figuras do relatório científico do ResearchAtlas.

Todas as figuras são desenhadas exclusivamente a partir de artefatos já
versionados em ``data/processed``. Nenhum valor é digitado manualmente. O
manifesto gerado registra o SHA-256 de cada entrada usada, de modo que as
figuras podem ser verificadas contra os dados.

Uso:
    python -m research_atlas.reporting.figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from research_atlas.evaluation.pipeline import sha256_file  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"

DATASET = DATA / "dataset_selected.parquet"
ASSIGNMENTS = DATA / "clustering" / "v1" / "cluster_assignments.parquet"
KMEANS_SWEEP = DATA / "clustering" / "v1" / "kmeans_metrics.csv"
EVALUATION = DATA / "evaluation" / "v1" / "evaluation_metrics.csv"
SEED_STABILITY = DATA / "evaluation" / "v1" / "seed_stability.csv"
ARI_MATRIX = DATA / "evaluation" / "v1" / "full_ari_matrix.csv"
UMAP_COORDINATES = DATA / "projections" / "bge-umap-v1" / "coordinates.parquet"
COMPOSITION = DATA / "interpretation" / "v1" / "cluster_composition.csv"
VALIDATION = DATA / "interpretation" / "v1" / "validation_summary.json"

AREA_ORDER = ["Medicina", "Astronomia", "Biologia", "Clima", "Engenharia"]
AREA_COLORS = {
    "Medicina": "#D55E00",
    "Astronomia": "#0072B2",
    "Biologia": "#009E73",
    "Clima": "#CC79A7",
    "Engenharia": "#E69F00",
}
DEGENERATE_CONFIG = "agglomerative_average_k8"
PRIMARY_PARTITION = "kmeans_k8"
DPI = 200

INPUTS = [
    DATASET,
    ASSIGNMENTS,
    KMEANS_SWEEP,
    EVALUATION,
    SEED_STABILITY,
    ARI_MATRIX,
    UMAP_COORDINATES,
    COMPOSITION,
    VALIDATION,
]


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 100,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path


def area_year_counts() -> pd.DataFrame:
    dataset = pd.read_parquet(DATASET, columns=["sampling_area", "publication_year"])
    table = pd.crosstab(dataset["sampling_area"], dataset["publication_year"])
    return table.reindex(AREA_ORDER)


def cluster_area_counts(partition: str = PRIMARY_PARTITION) -> pd.DataFrame:
    assignments = pd.read_parquet(ASSIGNMENTS, columns=["sampling_area", partition])
    table = pd.crosstab(assignments[partition], assignments["sampling_area"])
    return table.reindex(columns=AREA_ORDER, fill_value=0)


def umap_with_labels(partition: str = PRIMARY_PARTITION) -> pd.DataFrame:
    coordinates = pd.read_parquet(UMAP_COORDINATES)
    assignments = pd.read_parquet(
        ASSIGNMENTS, columns=["openalex_id", "sampling_area", partition]
    )
    merged = coordinates.merge(assignments, on="openalex_id", how="inner", validate="1:1")

    if len(merged) != len(coordinates) or len(merged) != len(assignments):
        raise ValueError("IDs da projeção UMAP e das atribuições não coincidem")

    return merged


def fig_dataset_balance(output_dir: Path) -> Path:
    table = area_year_counts()
    # Escala fixa a partir de zero: evita exagerar diferenças de 1 artigo.
    vmax = int(np.ceil(table.to_numpy().max() / 50) * 50)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    image = ax.imshow(table.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=vmax)

    ax.set_xticks(range(table.shape[1]), labels=[str(c) for c in table.columns])
    ax.set_yticks(range(table.shape[0]), labels=list(table.index))
    ax.set_xlabel("Ano de publicação")
    ax.set_title("Artigos por área e ano (amostra balanceada, N = 5.000)")

    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = int(table.iat[i, j])
            color = "white" if value > vmax * 0.5 else "black"
            ax.text(j, i, value, ha="center", va="center", color=color, fontsize=8)

    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, label="Artigos")
    return _save(fig, output_dir / "fig01_balanceamento_area_ano.png")


def fig_umap(output_dir: Path) -> Path:
    data = umap_with_labels()
    clusters = sorted(data[PRIMARY_PARTITION].unique())
    cmap = plt.get_cmap("tab10")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)

    for area in AREA_ORDER:
        subset = data[data["sampling_area"] == area]
        axes[0].scatter(
            subset["x"], subset["y"], s=3, alpha=0.55, color=AREA_COLORS[area], label=area
        )

    for cluster in clusters:
        subset = data[data[PRIMARY_PARTITION] == cluster]
        axes[1].scatter(
            subset["x"], subset["y"], s=3, alpha=0.55, color=cmap(int(cluster) % 10),
            label=f"C{cluster}",
        )

    axes[0].set_title("Colorido pela área de coleta")
    axes[1].set_title("Colorido pelo cluster K-Means (k = 8)")

    for ax in axes:
        ax.set_xlabel("UMAP 1")
    axes[0].set_ylabel("UMAP 2")

    for ax, ncol in zip(axes, (1, 2)):
        legend = ax.legend(markerscale=4, frameon=False, fontsize=8, ncol=ncol, loc="best")
        for handle in legend.legend_handles:
            handle.set_alpha(1)

    fig.suptitle("Projeção UMAP dos embeddings BGE (uso apenas visual)", y=1.01)
    return _save(fig, output_dir / "fig02_projecao_umap.png")


def fig_kmeans_sweep(output_dir: Path) -> Path:
    sweep = pd.read_csv(KMEANS_SWEEP).sort_values("k")
    panels = [
        ("silhouette", "Silhouette (maior é melhor)"),
        ("davies_bouldin", "Davies-Bouldin (menor é melhor)"),
        ("calinski_harabasz", "Calinski-Harabasz (maior é melhor)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))

    for ax, (column, title) in zip(axes, panels):
        ax.plot(sweep["k"], sweep[column], marker="o", color="#0072B2", linewidth=1.5)
        ax.axvline(8, color="#D55E00", linestyle="--", linewidth=1, label="k = 8")
        ax.set_title(title)
        ax.set_xlabel("k")
        ax.set_xticks(sweep["k"])

    axes[0].legend(frameon=False)
    fig.suptitle("K-Means sobre embeddings BGE: métricas internas por k (N = 5.000)", y=1.04)
    fig.tight_layout()
    return _save(fig, output_dir / "fig03_kmeans_metricas_por_k.png")


def fig_seed_stability(output_dir: Path) -> Path:
    stability = pd.read_csv(SEED_STABILITY).reset_index(drop=True)
    labels = stability["config_id"].tolist()
    mean = stability["ari_mean"].to_numpy()
    lower = mean - stability["ari_min"].to_numpy()
    upper = stability["ari_max"].to_numpy() - mean
    colors = [
        "#0072B2" if representation.startswith("bge") else "#E69F00"
        for representation in stability["representation"]
    ]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    positions = np.arange(len(labels))
    ax.bar(positions, mean, color=colors, yerr=[lower, upper], capsize=3, ecolor="#333333")
    ax.set_xticks(positions, labels=labels, rotation=30, ha="right")
    ax.set_ylabel("ARI médio entre sementes")
    ax.set_ylim(0, 1.05)
    ax.set_title("Estabilidade entre inicializações do K-Means (barras: mínimo e máximo)")

    for position, value in zip(positions, mean):
        ax.text(position, 0.02, f"{value:.3f}", ha="center", va="bottom", color="white", fontsize=8)

    ax.legend(
        handles=[Patch(color="#0072B2", label="BGE"), Patch(color="#E69F00", label="TF-IDF")],
        frameon=False,
        loc="upper right",
    )
    return _save(fig, output_dir / "fig04_estabilidade_sementes.png")


def fig_ari_heatmap(output_dir: Path) -> Path:
    matrix = pd.read_csv(ARI_MATRIX).set_index("config_id")
    keep = [name for name in matrix.index if name != DEGENERATE_CONFIG]
    matrix = matrix.loc[keep, keep]

    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    image = ax.imshow(matrix.to_numpy(), cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(keep)), labels=keep, rotation=45, ha="right")
    ax.set_yticks(range(len(keep)), labels=keep)
    ax.set_title(f"Concordância entre partições (ARI); sem {DEGENERATE_CONFIG} (degenerada)")

    for i in range(len(keep)):
        for j in range(len(keep)):
            value = matrix.iat[i, j]
            ax.text(
                j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if value < 0.6 else "black",
            )

    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, label="ARI", fraction=0.046, pad=0.04)
    return _save(fig, output_dir / "fig05_matriz_ari.png")


def fig_cluster_composition(output_dir: Path) -> Path:
    counts = cluster_area_counts()
    shares = counts.div(counts.sum(axis=1), axis=0) * 100
    sizes = counts.sum(axis=1)
    labels = [f"C{cluster} (n = {int(sizes[cluster])})" for cluster in counts.index]

    fig, ax = plt.subplots(figsize=(8, 4.4))
    left = np.zeros(len(counts))

    for area in AREA_ORDER:
        values = shares[area].to_numpy()
        ax.barh(labels, values, left=left, color=AREA_COLORS[area], label=area)
        left += values

    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% dos artigos do cluster")
    ax.set_title("Composição por área de coleta nos clusters K-Means (k = 8)")
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    return _save(fig, output_dir / "fig06_composicao_clusters.png")


def fig_hdbscan_coverage(output_dir: Path) -> Path:
    table = pd.read_csv(EVALUATION)
    table = table[table["valid"].astype(bool) & table["silhouette"].notna()]
    hdbscan = table[table["algorithm"] == "hdbscan"]
    reference = table[table["config_id"] == PRIMARY_PARTITION]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    for method, color, marker in (("eom", "#0072B2", "o"), ("leaf", "#D55E00", "s")):
        subset = hdbscan[hdbscan["selection_method"] == method]
        ax.scatter(
            subset["coverage_pct"], subset["silhouette"], s=45, color=color,
            marker=marker, label=f"HDBSCAN {method.upper()} (só agrupados)",
        )

    if not reference.empty:
        ax.scatter(
            reference["coverage_pct"], reference["silhouette"], s=80, color="#333333",
            marker="*", label="K-Means k = 8 (partição completa)",
        )

    ax.set_xlabel("Cobertura (% de artigos fora do ruído)")
    ax.set_ylabel("Silhouette")
    ax.set_title("Silhouette versus cobertura (escopos não comparáveis)")
    ax.set_xlim(0, 105)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, output_dir / "fig07_hdbscan_cobertura.png")


def fig_human_ai_agreement(output_dir: Path) -> Path:
    summary = json.loads(VALIDATION.read_text(encoding="utf-8"))
    blocks = summary["blocks"]
    names = list(blocks)
    labels = [f"Bloco {name}\n(n = {blocks[name]['items']})" for name in names]
    agreement = [blocks[name]["agreement_percent"] for name in names]
    kappa = [blocks[name]["cohen_kappa"] for name in names]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    axes[0].bar(labels, agreement, color="#0072B2")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Concordância exata (%)")
    axes[0].set_title("Concordância exata")

    axes[1].bar(labels, kappa, color="#009E73")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("κ de Cohen")
    axes[1].set_title("κ de Cohen")

    for ax, values, fmt in ((axes[0], agreement, "{:.1f}%"), (axes[1], kappa, "{:.3f}")):
        for position, value in enumerate(values):
            ax.text(position, value, fmt.format(value), ha="center", va="bottom", fontsize=9)

    fig.suptitle("Validação: avaliadora humana versus avaliação por IA", y=1.02)
    fig.tight_layout()
    return _save(fig, output_dir / "fig08_concordancia_humano_ia.png")


FIGURES = [
    (fig_dataset_balance, [DATASET], "Contagem de artigos por área e ano."),
    (fig_umap, [UMAP_COORDINATES, ASSIGNMENTS], "Projeção UMAP por área e por cluster."),
    (fig_kmeans_sweep, [KMEANS_SWEEP], "Métricas internas do K-Means para k de 2 a 15."),
    (fig_seed_stability, [SEED_STABILITY], "ARI médio entre sementes do K-Means."),
    (fig_ari_heatmap, [ARI_MATRIX], "Matriz de ARI entre partições."),
    (fig_cluster_composition, [ASSIGNMENTS], "Composição por área dos clusters K-Means k = 8."),
    (fig_hdbscan_coverage, [EVALUATION], "Cobertura versus Silhouette no HDBSCAN."),
    (fig_human_ai_agreement, [VALIDATION], "Concordância entre avaliação humana e IA."),
]


def _relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def generate_all(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict:
    """Gera todas as figuras e o manifesto de verificação."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _style()

    figures = []

    for function, sources, description in FIGURES:
        path = function(output_dir)
        figures.append(
            {
                "file": path.name,
                "description": description,
                "sources": [_relative(source) for source in sources],
            }
        )

    manifest = {
        "matplotlib": matplotlib.__version__,
        "inputs": {_relative(path): sha256_file(path) for path in INPUTS},
        "figures": figures,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    result = generate_all()
    print(f"{len(result['figures'])} figuras geradas em {DEFAULT_OUTPUT_DIR}")
