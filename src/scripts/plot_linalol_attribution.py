"""
Figure 4.7 (rapport V2) / Slide 22 :
Structure 2D du linalol avec scores d'importance atomique (style Figure 2.1).

Dépendances : rdkit, numpy, matplotlib, pillow
Sorties     : figure_4_7_linalol_attribution.pdf et .png
"""

from io import BytesIO
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

# --- Paramètres ---
MODE_ILLUSTRATION = True   # Passer à False en Phase II avec les vrais scores
SHOW_ATOM_INDICES = True   # Numérotation 0..10 identique à la Figure 2.1
MIN_HIGHLIGHT = 0.15       # En dessous de ce score, l'atome reste sans disque

LINALOL_SMILES = "C=CC(C)(O)CCC=C(C)C"

# --- Scores d'importance par atome lourd (indices 0 à 10) ---
# Phase I : valeurs illustratives ; Phase II : remplacer par les scores du modèle.
scores_floral = np.array([
    0.45,  # 0 : C (=CH2)
    0.58,  # 1 : C (=CH-)
    0.82,  # 2 : C (centre stéréogène)
    0.18,  # 3 : C (méthyle)
    0.96,  # 4 : O (-OH)
    0.35,  # 5 : C (-CH2-)
    0.22,  # 6 : C (-CH2-)
    0.40,  # 7 : C (=CH-)
    0.30,  # 8 : C (=C<)
    0.10,  # 9 : C (méthyle)
    0.10,  # 10: C (méthyle)
])

scores_lavender = np.array([
    0.18,  # 0 : C (=CH2)
    0.28,  # 1 : C (=CH-)
    0.65,  # 2 : C (centre stéréogène)
    0.14,  # 3 : C (méthyle)
    0.78,  # 4 : O (-OH)
    0.42,  # 5 : C (-CH2-)
    0.55,  # 6 : C (-CH2-)
    0.95,  # 7 : C (=CH-, extrémité insaturée)
    0.88,  # 8 : C (=C<)
    0.36,  # 9 : C (méthyle)
    0.36,  # 10: C (méthyle)
])


def build_scientific_cmap():
    """Palette sobre (blanc -> ambre Figure 2.1 -> orange brûlé -> rouge brique)."""
    return LinearSegmentedColormap.from_list(
        "linalol_importance",
        [
            (0.00, "#FFFFFF"),
            (0.25, "#FEF3C7"),
            (0.55, "#FCD34D"),  # Teinte ambre proche de l'atome 2 (Figure 2.1)
            (0.80, "#EA580C"),
            (1.00, "#991B1B"),
        ],
    )


def render_linalol_clean(mol, weights: np.ndarray, cmap, size=(1100, 620)):
    """Rendu RDKit haute définition avec disques propres sur les atomes."""
    w = np.clip(np.asarray(weights, dtype=float), 0.0, 1.0)

    highlight_atoms = []
    atom_colors = {}
    atom_radii = {}

    for idx, val in enumerate(w):
        if val >= MIN_HIGHLIGHT:
            r, g, b, _ = cmap(val)
            highlight_atoms.append(idx)
            # Transparence légère (alpha=0.72) pour garder les liaisons parfaitement nettes
            atom_colors[idx] = (r, g, b, 0.72)
            atom_radii[idx] = 0.36

    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    opts.addAtomIndices = SHOW_ATOM_INDICES
    opts.bondLineWidth = 2.0
    opts.annotationFontScale = 0.85
    opts.fillHighlights = True
    opts.continuousHighlight = False
    opts.padding = 0.12

    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=highlight_atoms,
        highlightBonds=[],
        highlightAtomColors=atom_colors,
        highlightAtomRadii=atom_radii,
    )
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText()))


def main():
    mol = Chem.MolFromSmiles(LINALOL_SMILES)
    rdDepictor.SetPreferCoordGen(False)  # Layout RDKit identique à la Figure 2.1
    rdDepictor.Compute2DCoords(mol)

    cmap = build_scientific_cmap()
    img_floral = render_linalol_clean(mol, scores_floral, cmap)
    img_lavender = render_linalol_clean(mol, scores_lavender, cmap)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    })

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3), dpi=300)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0], img_floral, "(a) Descripteur floral"),
        (axes[1], img_lavender, "(b) Descripteur lavender"),
    ]

    for ax, img, subtitle in panels:
        ax.imshow(img)
        ax.set_title(subtitle, fontsize=11.5, color="#111827", pad=6)
        ax.axis("off")

    plt.subplots_adjust(wspace=0.08, top=0.89, bottom=0.28)

    # Séparateur vertical très discret entre les deux panneaux
    fig.add_artist(
        plt.Line2D(
            [0.5, 0.5],
            [0.28, 0.89],
            color="#E5E7EB",
            lw=0.9,
            transform=fig.transFigure,
        )
    )

    # Barre de couleur fine et sobre en bas (position explicite pour éviter tout chevauchement)
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=cmap)
    cax = fig.add_axes([0.16, 0.19, 0.68, 0.032])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0,00", "0,25", "0,50", "0,75", "1,00"])
    cbar.set_label(
        "Score d'importance normalisé par atome",
        fontsize=9.5,
        color="#1F2937",
        labelpad=5,
    )
    cbar.outline.set_edgecolor("#9CA3AF")
    cbar.outline.set_linewidth(0.7)
    cbar.ax.tick_params(labelsize=8.5, colors="#374151", length=3)

    if MODE_ILLUSTRATION:
        fig.text(
            0.5,
            0.02,
            "Illustration du rendu attendu (scores synthétiques — calcul réel prévu en phase II).",
            ha="center",
            va="bottom",
            fontsize=8.5,
            style="italic",
            color="#6B7280",
        )

    fig.savefig("figure_4_7_linalol_attribution.png", dpi=300, bbox_inches="tight")
    fig.savefig("figure_4_7_linalol_attribution.pdf", bbox_inches="tight")
    print("Généré : figure_4_7_linalol_attribution.png et .pdf")


if __name__ == "__main__":
    main()