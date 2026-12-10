# AI audit

We used Claude (Anthropic), through Claude Code, to draft code, run notebooks and analyse results. This file lists five cases where the AI produced flawed machine learning logic or a false statement, how we found each one, and what changed in the repository. The numbers come from the notebooks and from re-running the checks on the raw Kaggle CSV.

## 1. Leakage between train and test through duplicate songs

What the AI said: reviewing `02_baseline_model.ipynb`, it described the split (`GroupShuffleSplit` grouped by `track_id`, then `StratifiedGroupKFold`) as the part of the project that already prevented leakage. It assumed that one `track_id` is one song.

Why it was wrong: the same song often has several `track_id` values, for example a single and the album version. After dropping the row with missing values, 4,747 songs (same lowercase title and artists) have more than one `track_id`. A split grouped by `track_id` can put one copy in the training set and another in the test set, with almost identical audio features.

How we caught it: we asked for counts on the real CSV instead of a reading of the code.

Correction: `src/preprocess.py` now builds `song_id = lower(track_name) + "||" + lower(artists)` and keeps one row per song (its most popular release), which leaves 81,056 rows. The baseline CV ROC-AUC rose from 0.807 to 0.849. Removing a leak usually lowers scores; here the copies of a song often had different popularity values, so the deduplication also removed contradictory labels.

Version: commit `de2db26` (Fix song-level leakage, add AutoML v0.1).

## 2. Outliers that did not exist (`duration_ms = 0`)

What the AI said: in its first review it listed tracks with `duration_ms = 0` among the outliers to clean. It had not queried the data.

Why it was wrong: the raw CSV has one row with `duration_ms = 0`, and it is the single row with missing values, which `dropna()` already removes.

How we caught it: the next check counted outliers on the CSV. The real ones are `tempo = 0` (157 rows) and `time_signature = 0` (163 rows).

Correction: the claim was withdrawn before it reached the EDA or the report. `preprocess.py` keeps the `duration_ms <= 0` filter as a guard; it removes no row on the current data. Since then we ask for the code and the count behind every statement about the data.

Version: no commit, since the claim was caught before any code used it.

## 3. F1 computed at the default 0.5 threshold on imbalanced classes

What the AI did: 25% of the songs are popular. The first versions of the LightGBM, Random Forest and Voting notebooks computed F1 with `predict()`, which applies a 0.5 threshold, and reported it as the model's F1. At that threshold LightGBM found 53% of the popular songs (test recall 0.528, F1 0.602).

How we caught it: the team found the F1 too low and asked why. Measuring the F1-optimal threshold showed it was near 0.3, far from 0.5.

Correction: each notebook now chooses the threshold that maximises F1 on out-of-fold predictions of the training set and applies it once to the test set. The test set plays no part in the choice. Test F1 moved from 0.610 to 0.655 for LightGBM (threshold 0.32), from 0.603 to 0.654 for the Random Forest (0.30) and from 0.613 to 0.659 for the weighted Voting (0.31). ROC-AUC does not change. Precision falls (0.70 to 0.59 for LightGBM), since about a third of the songs are now predicted popular instead of a fifth.

Version: `731a45c` reported F1 at 0.5; `18258c2` adds the threshold step.

## 4. Search space too narrow for LightGBM

What the AI did: it designed the `RandomizedSearchCV` grid for LightGBM (15 draws). Three of the best values sat on the edge of the grid: `n_estimators` = 200 (smallest value), `learning_rate` = 0.1 (largest) and `min_child_samples` = 20 (smallest), so the optimum could lie outside the grid.

How we caught it: comparing the best parameters with the grid bounds. The first conclusion listed this as a limit, but nobody reran the search until we asked to optimise the models.

Correction: the ranges were extended in those directions (`n_estimators` 100 to 800, `learning_rate` 0.03 to 0.2, `min_child_samples` 5 to 50, `num_leaves` up to 255) with 30 draws. The new best model uses 800 trees and a learning rate of 0.03. CV ROC-AUC went from 0.8704 to 0.8728, test ROC-AUC from 0.8721 to 0.8748. The Random Forest got a second, finer grid around its first optimum for the same reason (CV 0.8651 to 0.8677).

Version: `731a45c` to `18258c2`.

## 5. Equal weights in the Voting ensemble

What the AI did: the first Voting averaged Logistic Regression, Random Forest and LightGBM with equal weights, although the logistic regression is much weaker (CV ROC-AUC 0.849 against 0.870 for LightGBM). The ensemble gained 0.0002 CV ROC-AUC over LightGBM alone, less than the standard deviation across folds (0.0015).

How we caught it: a gain smaller than the noise between folds pointed to the weak model in the average.

Correction: a grid search over weights in {0, 1, 2, 3} for each model, scored on out-of-fold predictions of the training set. The best weights are 0 for Logistic Regression, 1 for the Random Forest and 2 for LightGBM: out-of-fold ROC-AUC 0.8746 against 0.8717 with equal weights, test ROC-AUC 0.8769. The weights are chosen and scored on the same predictions, so the CV gain is slightly optimistic; the test set, used once, confirms a small gain over LightGBM (0.8769 against 0.8748).

Version: the equal-weight notebook was never pushed; the weighted version is in `18258c2`.
