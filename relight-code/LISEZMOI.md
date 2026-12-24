# Relight, Don't Predict — code et sorties

Code et résultats de l'article *Relight, Don't Predict: Energy-Efficient LED Parking Guidance in a Digital Twin of Four Car Parks* (D. Mahni, A. Bounceur, M. Belkadi, A. Oulefki, A. Amira). Cette archive est prévue pour le dépôt public cité par `\coderepo` dans l'article.

## Contenu

| Dossier | Fichiers | Rôle |
|---|---|---|
| `scripts/` | `load_sessions.py` | reconstruit les sessions à partir des fichiers de barrières (chaque sortie donne une session : arrivée = sortie − durée) |
| | `sim.py` | rejeu à la minute : règles à seuil, Minimaliste, choix du quantile du seuil prédictif |
| | `sim_ct.py` | rejeu à la seconde : trajet barrière → place, délai de rallumage, panneau d'entrée, réserve rallumée |
| | `forecast.py` | régression ridge, calibration conforme, seuils du seuil prédictif |
| | `exp_final.py`, `exp_extra.py`, `exp_robust.py`, `exp_demand.py`, `exp_revision.py`, `check_layout_pat.py`, `time_reserve.py` | expériences de l'article |
| | `make_figures.py`, `make_tables.py` | Fig. 2 et 3 ; lignes LaTeX des Tableaux II à V |
| `data/` | `ga_`, `ps_`, `qat_`, `ge_sessions.npz` | sessions reconstruites de Grand Arcade, Park Street, Queen Anne's Terrace, Grafton East |
| | `ridge.npz`, `lstm_forecasts.npz` | arrivées par 5 min et prévisions LSTM de Grand Arcade (projet d'origine) |
| `out/` | `*.json` | sorties utilisées par l'article |
| | `run_all.sh` (racine) | reproduit tout |

## Reproduire

```
pip install numpy pandas scipy matplotlib openpyxl
bash run_all.sh
```

Environ 10 minutes sur deux cœurs. Versions utilisées : Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18, Matplotlib 3.11. Le rejeu est déterministe : relancé depuis un dossier vide, il redonne les mêmes résultats que les fichiers de `out/` ; seuls les temps de calcul enregistrés (champ `sec`) changent.

## Données d'origine

Cambridge City Council, *Cambridge city parking data, October 2018 to September 2019* : https://opendata.cambridgeshireinsight.org.uk/node/254 (fichiers d'octobre à mars et d'avril à septembre de chaque parking). Pour reconstruire un fichier de sessions :

```
python3 -I scripts/load_sessions.py data/ga_sessions.npz <fichier octobre-mars> <fichier avril-septembre>
```

Capacités des niveaux : liste du conseil (https://www.cambridge.gov.uk/media/11383/parking-spaces-data.pdf). Un niveau de Grafton East est illisible ; il est fixé à 72 places pour retrouver le total publié de 888. Park Street est modélisé en cinq niveaux de 78 places (390 places en 2019).

## Où trouver chaque chiffre de l'article

| Article | Fichier | Clé |
|---|---|---|
| Tableau II, intervalles bootstrap, nuit | `out/final.json` | `main` |
| Fig. 2 (délai de rallumage) | `out/final.json` | `relight` |
| Fig. 3 (temps de trajet) | `out/final.json` | `travel` |
| Tableau III (panneau réparti) | `out/extra.json` | `spread_sign_constant` |
| Niveaux égaux | `out/extra.json` (`layout_5xN`) et sortie de `check_layout_pat.py` | |
| Tableau IV (demande) | `out/demand.json` | `rows` |
| Tableau V (constantes du panneau) | `out/revision.json` | `task = "sens"` |
| Service jour par jour | `out/revision.json` | `task = "daily"` |
| Bootstrap apparié prévision / comptages | `out/revision.json` | `task = "boot_4"`, `"boot_300"` |
| Conducteurs qui ignorent le panneau | `out/robust.json` | `compliance` |

Les énergies des fichiers JSON sont à 5 W par indicateur ; l'article les donne à 0,7 W (× 0,14).

## Correction du 20 décembre 2026

Dans `sim_ct.py`, un conducteur dont le niveau s'est rempli pendant le trajet était renvoyé vers le niveau le plus libre et compté guidé s'il y trouvait une LED allumée. Il est maintenant compté non guidé (champ `redirected` de chaque résultat). Effet sur les résultats principaux : −0,07 point de guidage à Grand Arcade, −0,01 point à Queen Anne's Terrace, rien ailleurs ; aucun réglage choisi ne change. Les chiffres de l'archive `test-reserve-locale.zip`, antérieure, sont remplacés par ceux-ci.
