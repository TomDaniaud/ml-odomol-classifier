"""Planning effectif de la phase I (annexe du rapport), reconstitué à partir de
l'historique Git et des dates des expériences (noms des dossiers experiments/).

Usage : uv run python -m src.scripts.gantt_rapport [dossier_de_sortie]
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "documentation/rapport/Images")
plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.dpi": 300, "savefig.bbox": "tight"})

D = date.fromisoformat
# (lot, tâche, début, fin) ; fin incluse
TASKS = [
    ("Mise en place", "Dépôt, configuration, jeu GS-LF", "2026-10-13", "2026-10-14"),
    ("Mise en place", "Décodeur, métriques, pondération", "2026-10-14", "2026-10-15"),
    ("Représentations figées", "Expériences 1 à 7", "2026-10-14", "2026-10-15"),
    ("Conformations 3D", "Conformations, augmentation, encodeur", "2026-10-18", "2026-10-19"),
    ("Conformations 3D", "Seuil optimal, squelettes, GPU Intel Arc", "2026-10-19", "2026-10-21"),
    ("Conformations 3D", "Expériences 8 à 13", "2026-10-18", "2026-10-21"),
    ("Fonction de perte", "Pertes focale et asymétrique, F1 micro", "2026-10-25", "2026-10-26"),
    ("Fonction de perte", "Expériences 14 et 15", "2026-10-25", "2026-11-03"),
    ("Encodage et dégel", "Correction de l'encodage, dégel", "2026-11-03", "2026-11-06"),
    ("Encodage et dégel", "Expériences 16 et 17", "2026-11-04", "2026-11-05"),
    ("Encodage et dégel", "Analyse des expériences 15 à 17", "2026-11-06", "2026-11-14"),
    ("Évaluation", "Suivi des expériences, schémas", "2026-11-16", "2026-11-16"),
    ("Évaluation", "Validation croisée à cinq plis", "2026-11-16", "2026-11-17"),
    ("Évaluation", "Protocole de référence, découpage", "2026-11-18", "2026-11-24"),
    ("Phase II", "Intégration d'Uni-Mol2", "2026-11-24", "2026-11-24"),
    ("Rédaction", "Rapport de phase I", "2026-11-22", "2026-11-24"),
]
COLORS = {
    "Mise en place": "#4C72B0",
    "Représentations figées": "#55A868",
    "Conformations 3D": "#C44E52",
    "Fonction de perte": "#8172B2",
    "Encodage et dégel": "#CCB974",
    "Évaluation": "#64B5CD",
    "Phase II": "#8C8C8C",
    "Rédaction": "#DD8452",
}
START, END = D("2026-10-13"), D("2026-11-24")

fig, ax = plt.subplots(figsize=(7.2, 3.6))
for i, (lot, _, a, b) in enumerate(TASKS):
    ax.barh(i, (D(b) - D(a)).days + 1, left=D(a), height=0.6, color=COLORS[lot], edgecolor="black", linewidth=0.4)

# réunion hebdomadaire avec les encadrants, chaque mardi midi
tuesday = START
while tuesday <= END:
    ax.axvline(tuesday + timedelta(hours=12), color="grey", linestyle=":", linewidth=0.7, zorder=0)
    tuesday += timedelta(days=7)

ax.set_yticks(range(len(TASKS)), [t[1] for t in TASKS])
ax.invert_yaxis()
ax.set_xlim(START - timedelta(days=1), END + timedelta(days=2))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.TU))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
ax.tick_params(axis="both", length=2)
ax.set_xlabel("Date (les pointillés marquent la réunion hebdomadaire du mardi)")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec="black", lw=0.4) for c in COLORS.values()]
ax.legend(handles, COLORS.keys(), loc="lower left", ncol=2, frameon=False, fontsize=7)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "planning_effectif.png")
print(OUT / "planning_effectif.png")
