#!/bin/bash
# Reproduit toutes les sorties de l'article « Relight, Don't Predict » (environ 10 minutes sur 2 cœurs).
# À lancer depuis le dossier relight-code/ : bash run_all.sh
set -e
S=scripts
LSTM=data/lstm_forecasts.npz
python3 -I $S/exp_final.py $S $LSTM out/final.json              # Tableau II, Fig. 2 et 3, balayages trajet et délai, bootstrap
python3 -I $S/exp_extra.py $S out/final.json out/extra.json      # panneau réparti (Tableau III), niveaux égaux, pics, nuit
python3 -I $S/exp_robust.py $S data/ga_sessions.npz out/final.json out/robust.json   # conducteurs qui ignorent le panneau
python3 -I $S/exp_demand.py $S out/final.json out/demand.json    # demande ×0,6 à ×1,4 sur les quatre parkings (Tableau IV)
python3 -I $S/exp_revision.py $S $LSTM out/revision.json         # constantes du panneau (Tableau V), jour par jour, bootstrap apparié
python3 -I $S/check_layout_pat.py $S data/ga_sessions.npz data/ridge.npz $LSTM      # seuil prédictif sur 5 x 190 places
python3 -I $S/make_figures.py out/final.json figures             # Fig. 2 et Fig. 3
python3 -I $S/make_tables.py out > out/tableaux.tex              # lignes LaTeX des Tableaux II à V
