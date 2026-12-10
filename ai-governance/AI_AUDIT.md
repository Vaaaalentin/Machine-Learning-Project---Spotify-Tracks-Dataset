# AI audit

We used Claude, to draft the first code of some models and analyse results. This file lists four cases where the AI produced bad machine learning logic or a false statement, how we found each one, and how we corrected it.

## 1. Leakage between train and test through duplicate songs

What the AI said: We asked it to check `02_baseline_model.ipynb` for data leakage we might have missed. It stated that our split (GroupShuffleSplit grouped by track_id, then StratifiedGroupKFold) already prevented data leakage. This assumed that each track_id is a different song.

Why it was wrong: the same song often has several `track_id` values, (a single and the album version). After dropping the row with missing values, 4,747 songs (same title and artists) have more than one `track_id`. So a split grouped by `track_id` can put one copy in the training set and another in the test set, with almost identical audio features. The duplicate songs caused data leakage: the test score could reward memorisation instead of measuring generalisation.

How we caught it: we asked for counts on the real CSV instead of a reading of the code and we saw the real duplicates (number of distinct track_id per song title and artist)

Correction: `src/preprocess.py` now builds `song_id = lower(track_name) + "||" + lower(artists)` and keeps one row per song (its most popular release), which leaves 81,056 rows. The baseline CV ROC-AUC rose from 0.807 to 0.849. Removing a leak usually lowers scores, but here the same song had different popularity values, so it removed contradictory labels.

Version: commit de2db26 (Fix song-level leakage, add AutoML v0.1).

## 2. Outliers that did not exist (`duration_ms = 0`)

What the AI said: After finishing the data cleaning, the AI reviewed our cleaning and listed tracks with `duration_ms = 0` among the outliers to clean. It had not queried the data.

Why it was wrong:The raw CSV had only one row with `duration_ms = 0` and it was already removed by `dropna()`.

How we caught it: the next check counted outliers on the CSV. The real ones are `tempo = 0` (157 rows) and `time_signature = 0` (163 rows).

Correction: the claim was withdrawn before it reached the EDA or the report. `preprocess.py` keeps the `duration_ms <= 0` filter as a guard; it removes no row on the current data. Since then we ask for the code and the count behind every statement about the data.

Version: no commit, since the claim was caught before any code used it.

## 3. F1 computed at the default 0.5 threshold on imbalanced classes

What the AI did: We had bad scores in the first versions of the LightGBM, Random Forest and Voting notebooks tuned with a hyperparameter search but classified with the default threshold of 0.5 At that threshold LightGBM found 53% of the popular songs (test recall 0.528, F1 0.602). And we asked for solutions to AI in order to improve the model. The problem was that AI told us to increase the threshold to 0.6 at first.

How we caught it: the team wanted to maximize the F1 score, because we believed it was the best in our case. The F1-optimal threshold showed it was near 0.3, far from 0.6.

Correction: each notebook now chooses the threshold that maximises F1 on out-of-fold predictions of the training set and applies it once to the test set, so the test set plays no part in the choice. with a ratio of 1:3 the imbalance is low, so we did not need resampling such as SMOTE. Test F1 moved from 0.610 to 0.655 for LightGBM (threshold 0.32), from 0.603 to 0.654 for the Random Forest (0.30) and from 0.613 to 0.659 for the weighted Voting (0.31).

Version: 731a45c used the 0.5 threshold; 18258c2 adds the threshold step.

## 4. Search space too narrow for LightGBM

What the AI did: it designed the first version `RandomizedSearchCV` grid for LightGBM (15 draws) and chose its hyperparameters. Three of the best values sat on the edge of the grid: `n_estimators` = 200 (smallest value), `learning_rate` = 0.1 (largest) and `min_child_samples` = 20 (smallest), so the optimum could lie outside the grid and we would not know.

How we caught it: We compared the best parameters with the grid bounds and saw that most of them were at the limits.

Correction: the ranges were extended in those directions (`n_estimators` 100 to 800, `learning_rate` 0.03 to 0.2, `min_child_samples` 5 to 50, `num_leaves` up to 255) with 30 draws. The new best model uses 800 trees and a learning rate of 0.03. CV ROC-AUC went from 0.8704 to 0.8728, test ROC-AUC from 0.8721 to 0.8748. The Random Forest got a second, finer grid around its first optimum for the same reason (CV 0.8651 to 0.8677).

Version: 731a45c to 18258c2.