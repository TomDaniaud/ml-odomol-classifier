"""
Slide 7 : Courbe ROC (haut) vs Courbe Précision-Rappel (bas) en fort déséquilibre.
Dépendances : numpy, scikit-learn, matplotlib
Sorties     : slide07_auroc_vs_auprc.svg et .png
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)


def fmt_fr(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


# --- 1. Données synthétiques représentatives de GS-LF (~3,5 % de positifs) ---
rng = np.random.default_rng(42)
n_total = 100_000
prevalence = 0.035
n_pos = int(n_total * prevalence)
n_neg = n_total - n_pos

y_true = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
scores = np.concatenate([
    rng.normal(loc=1.812, scale=1.0, size=n_pos),
    rng.normal(loc=0.0, scale=1.0, size=n_neg),
])

# --- 2. Calcul des courbes exactes ---
fpr, tpr, roc_thresh = roc_curve(y_true, scores)
auroc = auc(fpr, tpr)

precision, recall, pr_thresh = precision_recall_curve(y_true, scores)
auprc = average_precision_score(y_true, scores)

# Point de fonctionnement commun : précision ≈ 50 %
valid = (recall[:-1] > 0.15) & (recall[:-1] < 0.70)
idx_pr = np.where(valid)[0][np.argmin(np.abs(precision[:-1][valid] - 0.50))]
tau_star = pr_thresh[idx_pr]
rec_star = recall[idx_pr]
prec_star = precision[idx_pr]

idx_roc = np.argmin(np.abs(roc_thresh - tau_star))
fpr_star = fpr[idx_roc]
tpr_star = tpr[idx_roc]

# --- 3. Mise en forme (charte Bento Slides, format vertical 2x1) ---
NAVY = "#0F172A"
BLUE = "#0099E5"
RED = "#DC2626"
GRAY = "#64748B"
LIGHT_GRAY = "#E2E8F0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": LIGHT_GRAY,
    "axes.linewidth": 1.0,
})

fig, (ax_roc, ax_pr) = plt.subplots(2, 1, figsize=(5.8, 7.0), dpi=300)
fig.patch.set_facecolor("white")

# === Panneau haut : Courbe ROC ===
ax_roc.plot(fpr, tpr, color=BLUE, lw=2.6, label=f"Modèle (AUROC = {fmt_fr(auroc, 2)})")
ax_roc.fill_between(fpr, tpr, color=BLUE, alpha=0.12)
ax_roc.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1.3, label="Hasard (0,50)")

ax_roc.scatter([fpr_star], [tpr_star], color=RED, s=55, zorder=5)
ax_roc.annotate(
    f"Même seuil τ*\nFPR = {fmt_fr(fpr_star * 100, 1)} %\nTPR = {tpr_star * 100:.0f} %",
    xy=(fpr_star, tpr_star),
    xytext=(0.18, 0.54),
    va="center",
    fontsize=9.2,
    color=NAVY,
    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=RED, lw=1.1),
    arrowprops=dict(arrowstyle="->", color=RED, lw=1.3, connectionstyle="arc3,rad=0.15"),
)

ax_roc.set_title("Courbe ROC — flatteuse", fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
ax_roc.set_xlabel("Taux de faux positifs (FPR)", fontsize=9.8, color=NAVY)
ax_roc.set_ylabel("Taux de vrais positifs (TPR)", fontsize=9.8, color=NAVY)
ax_roc.set_xlim(-0.02, 1.02)
ax_roc.set_ylim(-0.02, 1.04)
ax_roc.grid(color=LIGHT_GRAY, lw=0.7)
ax_roc.spines["top"].set_visible(False)
ax_roc.spines["right"].set_visible(False)
ax_roc.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=8.8)

# === Panneau bas : Courbe Précision-Rappel ===
ax_pr.plot(recall, precision, color=NAVY, lw=2.6, label=f"Même modèle (AUPRC = {fmt_fr(auprc, 2)})")
ax_pr.fill_between(recall, precision, color=NAVY, alpha=0.10)
ax_pr.axhline(
    prevalence,
    color=GRAY,
    ls="--",
    lw=1.3,
    label=f"Hasard ({fmt_fr(prevalence * 100, 1)} % de positifs)",
)

ax_pr.scatter([rec_star], [prec_star], color=RED, s=55, zorder=5)
ax_pr.annotate(
    f"Même seuil τ*\nRappel = {rec_star * 100:.0f} %\nPrécision = {prec_star * 100:.0f} %",
    xy=(rec_star, prec_star),
    xytext=(0.47, 0.52),
    va="center",
    fontsize=9.2,
    color=NAVY,
    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=RED, lw=1.1),
    arrowprops=dict(arrowstyle="->", color=RED, lw=1.3, connectionstyle="arc3,rad=-0.12"),
)

ax_pr.set_title("Courbe Précision-Rappel — stricte", fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
ax_pr.set_xlabel("Rappel (TPR)", fontsize=9.8, color=NAVY)
ax_pr.set_ylabel("Précision", fontsize=9.8, color=NAVY)
ax_pr.set_xlim(-0.02, 1.02)
ax_pr.set_ylim(-0.02, 1.04)
ax_pr.grid(color=LIGHT_GRAY, lw=0.7)
ax_pr.spines["top"].set_visible(False)
ax_pr.spines["right"].set_visible(False)
ax_pr.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=8.8)

fig.suptitle(
    "Même classifieur sur un descripteur rare (3,5 % de positifs)",
    fontsize=10.5,
    color=GRAY,
    y=0.985,
)

plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.8)
fig.savefig("slide07_auroc_vs_auprc.svg", bbox_inches="tight")
fig.savefig("slide07_auroc_vs_auprc.png", dpi=300, bbox_inches="tight")
print("Généré : slide07_auroc_vs_auprc.svg et .png")