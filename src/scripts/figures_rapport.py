"""Figures du rapport : le linalol comme fil conducteur, et les fréquences des descripteurs de GS-LF.

Les conformations sont générées avec le même algorithme que src/scripts/generate_3D_repr.ipynb, et l'encodage
avec le même code que l'entraînement (mol_to_unimol_tensors).
Usage : uv run src/scripts/figures_rapport.py [dossier_de_sortie]"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from unimol_tools.data import Dictionary
from unimol_tools.weights import get_weight_dir

from src.data.components.unimol_transforms import mol_to_unimol_tensors

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "documentation/rapport/Images"
OUT.mkdir(parents=True, exist_ok=True)
LINALOL = "C=CC(C)(O)CCC=C(C)C"  # ligne 118 de GS-LF

plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.dpi": 300, "savefig.bbox": "tight"})
COLORS = {"C": "#404040", "O": "#d62728", "H": "#c8c8c8"}


def conformers(smiles: str, max_confs: int = 15, rmsd: float = 0.25, seed: int = 42):
    """Même procédure que generate_3D_repr.ipynb : ETKDGv3 + élagage RMSD, puis relaxation MMFF94."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed, params.pruneRmsThresh, params.useSmallRingTorsions = seed, rmsd, True
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=max_confs, params=params))
    raw = Chem.Mol(mol)
    AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=200)
    return raw, mol, ids


def draw_3d(ax, mol, coords, title):
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        has_h = "H" in (mol.GetAtomWithIdx(i).GetSymbol(), mol.GetAtomWithIdx(j).GetSymbol())
        double = b.GetBondType() == Chem.BondType.DOUBLE
        width = 0.6 if has_h else (2.6 if double else 1.3)
        ax.plot(*coords[[i, j]].T, color="#555555" if double else "#999999", lw=width)
    for a in mol.GetAtoms():
        s = a.GetSymbol()
        ax.scatter(*coords[a.GetIdx()], s=60 if s != "H" else 14, color=COLORS[s], edgecolors="k", linewidths=0.3,
                   depthshade=False)
    ax.set_title(title, fontsize=8, pad=-4)
    frame(ax, coords)


def frame(ax, coords):
    """Cube centré sur la molécule, vue de face le long de l'axe y (x horizontal à l'écran)."""
    center, half = coords.mean(axis=0), np.ptp(coords, axis=0).max() / 2 + 0.6
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=1.45)
    ax.view_init(elev=35, azim=-90)
    ax.set_axis_off()


def principal_axes(xyz):
    """Oriente la molécule selon ses axes principaux : plus grande extension en x, puis z, puis y (profondeur)."""
    centered = xyz - xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    rot = vt[[0, 2, 1]].T
    if np.linalg.det(rot) < 0:  # rotation propre : ne change pas la chiralité
        rot[:, 2] *= -1
    return centered @ rot


# --- A. Structure 2D, atomes lourds numérotés, centre stéréogène en évidence -------------------------------------
mol2d = Chem.MolFromSmiles(LINALOL)
d = rdMolDraw2D.MolDraw2DCairo(600, 400)
d.drawOptions().addAtomIndices = True
d.drawOptions().annotationFontScale = 0.8
stereo = [i for i, _ in Chem.FindMolChiralCenters(mol2d, includeUnassigned=True)]
d.DrawMolecule(mol2d, highlightAtoms=stereo, highlightAtomColors={i: (1.0, 0.85, 0.4) for i in stereo})
d.FinishDrawing()
(OUT / "linalol_2d.png").write_bytes(d.GetDrawingText())

# --- B. Conformations : une géométrie brute, une relaxée, superposition des relaxées --------------------------------
raw, mol, ids = conformers(LINALOL)
heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() != "H"]
for cid in ids[1:]:
    rdMolAlign.AlignMol(mol, mol, prbCid=cid, refCid=ids[0], atomMap=[(i, i) for i in heavy])
rot_ref = mol.GetConformer(ids[0]).GetPositions()
_, _, vt0 = np.linalg.svd(rot_ref - rot_ref.mean(axis=0), full_matrices=False)
R0 = vt0[[0, 2, 1]].T
if np.linalg.det(R0) < 0:
    R0[:, 2] *= -1
orient = lambda p: (p - rot_ref.mean(axis=0)) @ R0  # noqa: E731
fig = plt.figure(figsize=(7.0, 2.3))
ax = fig.add_subplot(1, 3, 1, projection="3d")
raw_xyz = raw.GetConformer(ids[0]).GetPositions()
draw_3d(ax, raw, principal_axes(raw_xyz), "(a) géométrie ETKDG brute")
ax = fig.add_subplot(1, 3, 2, projection="3d")
draw_3d(ax, mol, orient(mol.GetConformer(ids[0]).GetPositions()), "(b) après relaxation MMFF94")
ax = fig.add_subplot(1, 3, 3, projection="3d")
cmap = plt.get_cmap("viridis", len(ids))
for k, cid in enumerate(ids):
    xyz = orient(mol.GetConformer(cid).GetPositions())
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in heavy and j in heavy:
            ax.plot(*xyz[[i, j]].T, color=cmap(k), lw=1.0, alpha=0.8)
ax.set_title(f"(c) {len(ids)} conformations relaxées", fontsize=8, pad=-4)
frame(ax, orient(mol.GetConformer(ids[0]).GetPositions()))
fig.subplots_adjust(wspace=0.0)
fig.savefig(OUT / "linalol_conformations.png")
plt.close(fig)

# --- C. Encodage Uni-Mol : matrice des distances avec [CLS] et [SEP] ----------------------------------------------
dictionary = Dictionary.load(str(Path(get_weight_dir()) / "mol.dict.txt"))
dictionary.add_symbol("[MASK]", is_special=True)
symbols = [a.GetSymbol() for a in mol.GetAtoms()]
coords = torch.tensor(mol.GetConformer(ids[0]).GetPositions(), dtype=torch.float32)
t = mol_to_unimol_tensors(symbols, coords, dictionary)
names = ["[CLS]", *symbols, "[SEP]"]
fig, ax = plt.subplots(figsize=(3.4, 3.0))
im = ax.imshow(t["src_distance"].numpy(), cmap="magma_r")
ax.set_xticks(range(len(names)), names, rotation=90, fontsize=5)
ax.set_yticks(range(len(names)), names, fontsize=5)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="distance (Å)")
fig.savefig(OUT / "linalol_distances.png")
plt.close(fig)

# --- D. Énantiomères : l'image miroir a exactement les mêmes distances --------------------------------------------
xyz = orient(mol.GetConformer(ids[0]).GetPositions())
mirror = xyz * np.array([-1.0, 1.0, 1.0])  # miroir vertical à l'écran
labels = []
for pos in (xyz, mirror):
    m = Chem.Mol(mol, confId=ids[0])
    m.RemoveAllConformers()
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, p in enumerate(pos):
        conf.SetAtomPosition(i, p.tolist())
    m.AddConformer(conf)
    Chem.AssignStereochemistryFrom3D(m)
    labels.append(dict(Chem.FindMolChiralCenters(m))[stereo[0]])
dist = lambda p: np.linalg.norm(p[:, None] - p[None], axis=-1)  # noqa: E731
gap = np.abs(dist(xyz) - dist(mirror)).max()
fig = plt.figure(figsize=(3.4, 1.8))
for k, (pos, lab) in enumerate(zip((xyz, mirror), labels, strict=True)):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    draw_3d(ax, mol, pos, f"({lab})-linalol")
fig.savefig(OUT / "linalol_enantiomeres.png")
plt.close(fig)

# --- E. Fréquence des descripteurs de GS-LF ------------------------------------------------------------------------
df = pd.read_csv(ROOT / "data/smiles_odor_dataset.csv")
y = df.drop(columns=["nonStereoSMILES", "descriptors"])
freq = y.sum().sort_values(ascending=False)
lin_labels = set(y.columns[y.iloc[118].to_numpy() == 1])
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.bar(range(len(freq)), freq.to_numpy(), width=1.0,
       color=["#d62728" if c in lin_labels else "#7f7f7f" for c in freq.index])
ax.set_yscale("log")
ax.set_xlabel("descripteurs (triés par fréquence)")
ax.set_ylabel("nombre de molécules")
ax.set_xlim(-1, len(freq))
ax.set_ylim(20, 5000)
for name in (freq.index[0], freq.index[-1]):
    i = list(freq.index).index(name)
    ax.annotate(f"{name} ({freq[name]})", (i, freq[name]), fontsize=6, xytext=(5 if i == 0 else -60, 2),
                textcoords="offset points")
fig.savefig(OUT / "gslf_frequences.png")
plt.close(fig)

# --- Chiffres cités dans le texte --------------------------------------------------------------------------------
print("labels linalol :", sorted(lin_labels))
print("atomes (avec H) :", mol.GetNumAtoms(), "| lourds :", len(heavy),
      "| liaisons rotatives :", rdMolDescriptors.CalcNumRotatableBonds(mol2d), "| stéréocentre :", stereo)
print("conformations :", len(ids), "| énergies MMFF (kcal/mol) :",
      [round(e, 2) for _, e in AllChem.MMFFOptimizeMoleculeConfs(Chem.Mol(mol), maxIters=0)])
print("tokens :", t["src_tokens"].tolist())
print("symboles :", names)
print("taille du vocabulaire :", len(dictionary), "| C, O, H =", [dictionary.index(s) for s in "COH"])
print("type de paire C-O :", t["src_edge_type"][1 + 3, 1 + 4].item() if symbols[3] == "C" else None,
      "| symboles 3,4 :", symbols[3], symbols[4])
print("distances [CLS]-atomes (min/max Å) :", t["src_distance"][0, 1:-1].min().item(),
      t["src_distance"][0, 1:-1].max().item())
print("énantiomères :", labels, "| écart max des distances :", gap)
print("labels par molécule :", y.sum(axis=1).mean(), "| min/max positifs :", freq.min(), freq.max(),
      "| médiane :", freq.median(), "| <100 :", (freq < 100).sum())
print("odorless :", int(y["odorless"].sum()) if "odorless" in y else None)

# --- Recadrage des marges blanches laissées par les axes 3D -----------------------------------------------------------
for name in ("linalol_conformations", "linalol_enantiomeres", "linalol_distances", "gslf_frequences", "linalol_2d"):
    img = Image.open(OUT / f"{name}.png").convert("RGB")
    box = ImageOps.invert(img).getbbox()
    pad = 20
    img.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, img.width),
              min(box[3] + pad, img.height))).save(OUT / f"{name}.png")
