## AI Prompt Log

### 1. Initial Exploratory Data Analysis (EDA)
* **Prompt:**
  > *"Do an EDA on this Spotify dataset. Check the target variable "Popularity", missing values, and anything weird in the features."*
* **AI Response Summary:**
  > The dataset contains 114,000 tracks across 114 genres with 10 continuous features (`danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_ms`) and categorical metadata (`track_genre`, `explicit`, `key`, `mode`, `time_signature`).
  > - **Target framing:** The `popularity` score (0–100) is roughly symmetric (skewness 0.05) but has a large spike at 0 (16,020 tracks, 14%). Binarizing at `popularity >= 50` (`is_popular`) creates an imbalanced binary classification task (~74–75% non-popular vs. ~25–26% popular).
  > - **Data quality:** Only 1 row contains missing values (`artists`, `album_name`, `track_name`). `duration_ms` shows extreme outliers (153 tracks > 15 minutes), some rows have `tempo = 0` or `time_signature = 0`, and `track_genre` is a high-cardinality categorical variable that strongly drives popularity differences.

---

### 2. Detecting Song Duplicates & Leakage Risks
* **Prompt:**
  > *"Are there duplicate songs in the dataset? How should we deal with them before splitting into train and test?"*
* **AI Response Summary:**
  > Yes, there are significant duplicates in two forms:
  > 1. **Repeated `track_id`s (24,259 extra rows):** The same Spotify track appears several times, almost always under different `track_genre` tags (16,299 of the 16,641 repeated tracks).
  > 2. **Re-releases / Compilation duplicates:** The same song title and artist (`track_name` + `artists`) can appear under different `track_id`s (e.g., single vs. album vs. compilation).
  > - **Recommended action:** Deduplicate repeated `(track_name, artists)` entries during preprocessing so a song is represented once (keeping its most popular release, with a stable sort so ties are broken the same way on every machine). After this step every `track_id` appears only once, so the deduplication is what prevents leakage; `GroupShuffleSplit` and `StratifiedGroupKFold` grouped by `track_id` are kept as a safety net.

---

### 3. Selecting Advanced Models Beyond the Linear Baseline
* **Prompt:**
  > *"Given our data and the fact that Logistic Regression is around 0.85 ROC-AUC while simple models like k-NN and Decision Tree do worse, what advanced models should we try to predict song popularity?"*
* **AI Response Summary:**
  > Since single decision trees suffer from high variance (about `0.69` CV ROC-AUC) and linear models cannot capture interactions between musical genre and audio attributes (for instance, high `danceability` or `loudness` boosting popularity in `pop` or `hip-hop` much more than in `classical` or `ambient`), tree-based ensemble methods are the strongest candidates for tabular data:
  > 1. **Random Forest (Bagging):** Averages hundreds of decorrelated deep trees trained on bootstrap samples, drastically reducing variance while modeling non-linear feature splits.
  > 2. **LightGBM (Gradient Boosting):** Builds trees sequentially to correct residual errors, uses histogram binning for fast training on ~81k rows, and typically achieves top accuracy and ROC-AUC on mixed numerical/one-hot tabular datasets.

---

### 4. Implementing LightGBM in the Scikit-Learn Pipeline
* **Prompt:**
  > *"How do I add LightGBM to our existing preprocessing pipeline in Scikit-Learn?"*
* **AI Response Summary:**
  > Wrap the `ColumnTransformer` (`StandardScaler` on numerical audio features + `OneHotEncoder(handle_unknown='ignore')` on categorical features) and `LGBMClassifier` inside a single `sklearn.pipeline.Pipeline`:
  > ```python
  > from lightgbm import LGBMClassifier
  > from sklearn.pipeline import Pipeline
  >
  > lgbm_pipeline = Pipeline([
  >     ('prep', preprocessor),
  >     ('model', LGBMClassifier(subsample_freq=1, random_state=42, n_jobs=-1, verbose=-1)),
  > ])
  > ```
  > Passing this pipeline to `cross_validate` or a search object with `cv=StratifiedGroupKFold(n_splits=5)` ensures the scaler and one-hot encoder are fitted only on the 4 training folds at each iteration before transforming the validation fold. The scaler is not needed by LightGBM itself but does no harm and keeps the same preprocessing for every model. Note that `subsample_freq=1` must be set alongside `subsample < 1.0` for row subsampling to take effect in LightGBM.

---

### 5. Implementing Hyper-Parameter Tuning with `RandomizedSearchCV`
* **Prompt:**
  > *"How can I use RandomizedSearchCV to tune LightGBM with our grouped cross-validation?"*
* **AI Response Summary:**
  > Because the full parameter grid contains 4,608 combinations, `RandomizedSearchCV` (`n_iter=30`) efficiently explores the space while respecting track groups when `groups=groups_train` is passed to `.fit()`:
  > ```python
  > from sklearn.model_selection import RandomizedSearchCV
  >
  > search = RandomizedSearchCV(
  >     estimator=lgbm_pipeline,
  >     param_distributions=params,
  >     n_iter=30,
  >     cv=StratifiedGroupKFold(n_splits=5),
  >     scoring=['accuracy', 'f1', 'roc_auc'],
  >     refit='roc_auc',
  >     return_train_score=True,
  >     random_state=42,
  > )
  > search.fit(X_train, y_train, groups=groups_train)
  > ```
  > Setting `return_train_score=True` also lets you compare `mean_train_roc_auc` against `mean_test_roc_auc` to monitor overfitting across tree complexity (`num_leaves`).

---

### 6. Handling Class Imbalance & Decision Threshold Optimization
* **Prompt:**
  > *"Only 25% of the songs are popular, so the recall is pretty low with the default 0.5 threshold. How can we adjust the threshold to get a better F1 score without cheating on the test set?"*
* **AI Response Summary:**
  > Never tune the classification threshold on `X_test`. Instead, generate out-of-fold probability predictions on `X_train` using `cross_val_predict(..., method='predict_proba')` with the exact same `StratifiedGroupKFold` splitter, compute the Precision-Recall curve on those training out-of-fold predictions, and select the threshold that maximizes F1 (`0.32` for LightGBM, `0.30` for Random Forest). Applying that frozen threshold to `X_test` raises LightGBM's F1-score from `0.6101` to `0.6552` (recall `0.54` → `0.74`) with zero test leakage.

---

### 7. Feature Importance & Model Interpretability
* **Prompt:**
  > *"How do I plot LightGBM feature importance while grouping all the one-hot encoded `track_genre` columns together?"*
* **AI Response Summary:**
  > Extract the transformed feature names via `best_lgbm.named_steps['prep'].get_feature_names_out()`, map each prefixed name (`num__...` or `cat__track_genre_...`) back to its original column name, and group the booster's `feature_importance('gain')` values by original variable before normalizing by the total gain. This reveals that `track_genre` accounts for ~54% of total split gain, far ahead of each individual audio feature (`duration_ms`, `acousticness`, `loudness`, `energy`, `liveness`, about 4–6% each).

---

### 8. Full Data Leakage Audit of the Pipeline
* **Prompt:**
  > *"Can you do a full audit of my pipeline to make sure there is no data leakage anywhere?"*
* **AI Response Summary:**
  > An audit of notebooks `01` to `06` checks five points for data leakage:
  > 1. **Pre-split deduplication & grouping:** Duplicate songs are removed before splitting, so each track appears once, and `GroupShuffleSplit` (`track_id`) gives an 80/20 split with no track shared between `X_train` and `X_test`.
  > 2. **Leakage-free preprocessing:** `StandardScaler` and `OneHotEncoder` live inside a Scikit-Learn `Pipeline`, so statistics are computed exclusively on training folds.
  > 3. **Grouped cross-validation:** All CV loops (`cross_validate`, `RandomizedSearchCV`, `GridSearchCV`, `cross_val_predict`) use `StratifiedGroupKFold(n_splits=5)` with `groups=groups_train`.
  > 4. **Out-of-fold threshold selection:** The F1-optimal thresholds of LightGBM (`0.32`), Random Forest (`0.30`) and the weighted Voting are derived only from `X_train` out-of-fold probabilities before being evaluated once on `X_test`.
  > 5. **Strict test set isolation:** `X_test` is never used during feature selection, hyper-parameter search, or threshold tuning—only for final metric reporting.