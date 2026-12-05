"""Génère la figure 3.1 du rapport : probabilités prédites et seuils par descripteur pour le linalol.

Lit le fichier `test_predictions.pt` produit par `src/cross_val.py` avec `experiment=benchmark_pom`
(protocole Han et al. 2026 sur Uni-Mol v1), extrait les prédictions de l'ensemble (moyenne des 5 plis)
pour le linalol (ligne 118 de GS-LF, qui appartient au jeu de test) ainsi que les 138 seuils appris
hors pli (courbe précision-rappel), puis génère `documentation/rapport/Images/linalol_seuils.png`.

Usage :
    uv run src/scripts/plot_linalol_seuils.py <dossier_run_benchmark> [fichier_sortie]
Exemple :
    uv run src/scripts/plot_linalol_seuils.py outputs/2026-12-04/10-00-00
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
LINALOL_SOURCE_INDEX = 118  # ligne 118 de data/smiles_odor_dataset.csv : C=CC(C)(O)CCC=C(C)C


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage : uv run src/scripts/plot_linalol_seuils.py <dossier_run_benchmark> [fichier_sortie]")
        sys.exit(1)

    run_dir = Path(sys.argv[1])
    out_path = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else ROOT / "documentation/rapport/Images/linalol_seuils.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pred_path = run_dir / "test_predictions.pt"
    if not pred_path.is_file():
        raise FileNotFoundError(
            f"Fichier introuvable : {pred_path}\n"
            "Exécutez d'abord le protocole complet : uv run src/cross_val.py experiment=benchmark_pom"
        )

    payload = torch.load(pred_path, map_location="cpu", weights_only=False)
    test_probs: np.ndarray = payload["test_probs"].numpy()
    test_targets: np.ndarray = payload["test_targets"].numpy()
    test_source_indices: list[int] = [int(i) for i in payload["test_source_indices"]]
    thresholds: np.ndarray = payload["label_thresholds"].numpy()
    label_names: list[str] = list(payload.get("label_names", []))

    if not label_names:
        df = pd.read_csv(ROOT / "data/smiles_odor_dataset.csv", nrows=1)
        label_names = [c for c in df.columns if c not in ("nonStereoSMILES", "descriptors")]

    if LINALOL_SOURCE_INDEX not in test_source_indices:
        raise ValueError(
            f"Le linalol (source_index={LINALOL_SOURCE_INDEX}) est absent de test_source_indices."
        )

    row_idx = test_source_indices.index(LINALOL_SOURCE_INDEX)
    probs = test_probs[row_idx]
    targets = test_targets[row_idx].astype(bool)
    preds = probs >= thresholds

    # Tri par probabilité prédite décroissante pour une lecture immédiate
    order = np.argsort(-probs)
    probs_s = probs[order]
    thresh_s = thresholds[order]
    targets_s = targets[order]
    names_s = [label_names[i] for i in order]

    # Résumé console pour vérifier/mettre à jour les chiffres cités dans 3-proposition.tex
    tp = int((preds & targets).sum())
    fp = int((preds & ~targets).sum())
    fn = int((~preds & targets).sum())
    print(f"Linalol (source_index={LINALOL_SOURCE_INDEX}) : TP={tp}, FP={fp}, FN={fn}")
    print("\nDescripteurs réels du linalol :")
    for rank, (name, p, t, is_true) in enumerate(zip(names_s, probs_s, thresh_s, targets_s, strict=True)):
        if is_true:
            status = "PRÉDIT (TP)" if p >= t else "MANQUÉ (FN)"
            print(f"  rang {rank + 1:3d} | {name:<18s} | prob = {p:.3f} | seuil = {t:.3f} | {status}")

    print("\nFaux positifs (prédits mais absents de la vérité terrain) :")
    for rank, (name, p, t, is_true) in enumerate(zip(names_s, probs_s, thresh_s, targets_s, strict=True)):
        if (not is_true) and (p >= t):
            print(f"  rang {rank + 1:3d} | {name:<18s} | prob = {p:.3f} | seuil = {t:.3f}")

    # Tracé conforme à la charte de src/scripts/figures_rapport.py
    plt.rcParams.update(
        {"font.size": 8, "font.family": "serif", "savefig.dpi": 300, "savefig.bbox": "tight"}
    )

    x = np.arange(len(probs_s))
    colors = ["#d62728" if is_true else "#9e9e9e" for is_true in targets_s]

    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.bar(x, probs_s, width=0.85, color=colors, edgecolor="none", zorder=2)
    ax.hlines(thresh_s, x - 0.45, x + 0.45, colors="#111111", linewidth=1.1, zorder=3)
    ax.axhline(0.5, color="#555555", linestyle="--", linewidth=0.7, alpha=0.75, zorder=1)

    ax.set_xlim(-1, len(probs_s))
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Descripteurs de GS-LF (triés par probabilité prédite décroissante)")
    ax.set_ylabel("Probabilité prédite / seuil")
    ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Patch(facecolor="#d62728", label="Descripteur réel du linalol"),
        Patch(facecolor="#9e9e9e", label="Autre descripteur"),
        Line2D([0], [0], color="#111111", lw=1.2, label=r"Seuil par descripteur $\tau_j$"),
        Line2D([0], [0], color="#555555", lw=0.8, ls="--", label="Seuil fixe 0,5"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, framealpha=0.9, fontsize=7)

    fig.savefig(out_path)
    plt.close(fig)
    print(f"\nFigure sauvegardée dans : {out_path}")


if __name__ == "__main__":
    main()
