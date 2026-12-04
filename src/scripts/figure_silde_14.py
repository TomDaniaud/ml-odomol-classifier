"""
Slide 14 : Version épurée — Perte ASL vs BCE sur un exemple négatif (y = 0).
Dépendances : numpy, matplotlib
Sorties     : slide14_asl_vs_bce.svg et .png
"""

import numpy as np
import matplotlib.pyplot as plt

# --- 1. Fonctions de perte exactes pour y = 0 ---
gamma_neg = 2.0
margin_c = 0.05

p = np.linspace(0.0, 0.85, 1000)
bce_neg = -np.log(1.0 - p)

p_shifted = np.maximum(p - margin_c, 0.0)
asl_neg = -(p_shifted ** gamma_neg) * np.log(1.0 - p_shifted)

# --- 2. Mise en forme minimaliste (charte Bento Slides) ---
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

fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=300)
fig.patch.set_facecolor("white")

# Zone morte (p̂ < 0,05)
ax.axvspan(0.0, margin_c, color=RED, alpha=0.14, label="Zone morte ($\\hat{p} < 0{,}05$)")
ax.axvline(margin_c, color=RED, ls=":", lw=1.3)

# Deux courbes uniquement
ax.plot(p, bce_neg, color=GRAY, ls="--", lw=2.3, label="BCE standard")
ax.plot(p, asl_neg, color=BLUE, lw=3.0, label="ASL ($\\gamma_- = 2,\\ c = 0{,}05$)")

ax.set_title(
    "Perte sur un négatif ($y = 0$) selon la probabilité prédite",
    fontsize=11.5,
    fontweight="bold",
    color=NAVY,
    pad=10,
)
ax.set_xlabel("Probabilité prédite $\\hat{p}$", fontsize=10, color=NAVY)
ax.set_ylabel("Perte", fontsize=10, color=NAVY)
ax.set_xlim(0.0, 0.85)
ax.set_ylim(-0.04, 2.0)
ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
ax.set_xticklabels(["0", "0,2", "0,4", "0,6", "0,8"])
ax.grid(color=LIGHT_GRAY, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Légende décalée juste à droite de la zone rouge, dans le grand espace libre
ax.legend(
    loc="upper left",
    bbox_to_anchor=(0.07, 0.98),
    frameon=True,
    facecolor="white",
    edgecolor=LIGHT_GRAY,
    fontsize=9.2,
)

plt.tight_layout()
fig.savefig("slide14_asl_vs_bce.svg", bbox_inches="tight")
fig.savefig("slide14_asl_vs_bce.png", dpi=300, bbox_inches="tight")
print("Généré : slide14_asl_vs_bce.svg et .png")