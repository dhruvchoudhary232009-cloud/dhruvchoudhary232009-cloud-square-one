# IITG.ai Square One: Task 1 (Chess Elo Prediction)

**Name:** Dhruv Choudhary
**Roll number:** 260106023

## Overview
`task1/solution.ipynb` contains the full pipeline: EDA, cleaning, feature engineering, validation, model training, and the code that writes `task1/submission.csv`.

## Approach
1. **EDA and cleaning:** removed 1,500 duplicate `game_id`s from train; stripped the provisional "?" from Elo values and dropped placeholder values (-1, 0, 9999 and other impossible ratings); normalised the many spellings of `result` and `time_control`; removed move numbers from `moves_san`; recomputed `num_moves` from `moves_uci`.
2. **Features:** per-side counts from the move text (captures, checks, castling, queen and knight moves, checkmate), game length, time control, an out-of-fold target encoding of the first six moves, and out-of-fold Ridge predictions from TF-IDF n-grams of the full move text.
3. **Validation:** fixed 80/20 split (seed 42-'The answer to everything is 42'); the median baseline and every model are scored by MAE on the same validation set. Target encoding and the TF-IDF/Ridge stacking are fitted on training data only (cross-fitted), to avoid leakage.
4. **Model:** CatBoost with an MAE loss, one model each for white and black Elo, with parameters tuned using Optuna. The final models are trained on all cleaned training data.

## Validation results (MAE, lower is better)
| Model | MAE |
|---|---|
| Median baseline | 246.35 |
| RandomForest (basic columns) | 242.32 |
| RandomForest (min_samples_leaf=200) | 241.93 |
| CatBoost with move features, opening encoding and TF-IDF/Ridge stack | 164.60 |
| CatBoost with move features, opening encoding and TF-IDF/Ridge stack after parameter tuning | 163.64 |

The final model is retrained on all training data, so it has no separate held-out score.

## Reproducing
Run `task1/solution.ipynb` top to bottom on Kaggle with the competition data attached (paths are under `/kaggle/input/`). Install the packages in `task1/requirements.txt` if running elsewhere. The Optuna and RidgeCV tuning cells are switched off (`condition=False`) because they take a long time; their results are already used in the final cell.
