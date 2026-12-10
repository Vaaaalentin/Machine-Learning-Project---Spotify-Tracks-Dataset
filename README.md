# Predicting song popularity on Spotify

ESILV A4 Machine Learning project (2026-2027).
Team: Alexandre JULLIEN-GAILDRAUD, Jean JAUNET, Valentin GOURMELON.

**Question:** can we predict whether a song is popular on Spotify from its audio features and its genre, and which attributes matter most?

**Task:** binary classification. `is_popular = 1` when the Spotify popularity score (0 to 100) is at least 50. After cleaning, 25% of the 81,056 songs are popular.

**Data:** [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) on Kaggle: 114,000 tracks, 114 genres, 20 columns.

## Results

Test set of 16,212 songs, never used for any choice. F1, precision and recall use each model's decision threshold, chosen on out-of-fold training predictions.

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Threshold |
|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.851 | 0.652 | 0.628 | 0.540 | 0.750 | 0.29 |
| Random Forest | 0.871 | 0.704 | 0.654 | 0.582 | 0.745 | 0.30 |
| LightGBM | 0.875 | 0.704 | 0.655 | 0.590 | 0.737 | 0.32 |
| **Weighted Voting (RF x1, LightGBM x2)** | **0.877** | **0.710** | **0.659** | **0.592** | 0.744 | 0.31 |

A random model scores 0.500 ROC-AUC and 0.254 PR-AUC (the share of popular songs).

- Tree ensembles beat the linear baseline by 0.02 to 0.026 ROC-AUC. All of them stop near 0.87: the limit comes from the features, not the algorithm.
- The genre carries 54% of LightGBM's importance; each audio feature brings 3.6 to 5.6%.
- Tuning the decision threshold (about 0.3 instead of 0.5) adds about 0.05 F1 to every model.
- LightGBM alone is almost as good as the Voting, with a 2.5 MB model instead of 63 MB.

## Repository

```
├── src/
│   ├── download_data.py         downloads the raw CSV from Kaggle into data/raw/
│   └── preprocess.py            cleaning, one row per song, target -> data/processed/
├── notebooks/
│   ├── 01_eda.ipynb             exploration and statistical tests
│   ├── 02_baseline_model.ipynb  Dummy and logistic regression (saves results/baseline_scores.csv)
│   ├── 03_automl.ipynb          AutoML v0.1: 4 standard models, automatic feature selection
│   ├── 04_lightgbm.ipynb        LightGBM, RandomizedSearchCV, decision threshold
│   ├── 05_random_forest.ipynb   Random Forest, GridSearchCV, decision threshold
│   └── 06_voting_ensemble.ipynb weighted soft Voting, final comparison, model cost, saved models
├── results/figures/             figures produced by the notebooks
├── ai-governance/
│   ├── PROMPT_LOG.md            critical prompts used with the AI
│   └── AI_AUDIT.md              AI errors we caught and how we corrected them
├── Reports/                     project reports
└── requirements.txt             pinned versions
```

`data/`, `models/` and the CSV files are not versioned (see `.gitignore`): the steps below recreate them.

## How to run

The results were produced with **Python 3.13** and the versions pinned in `requirements.txt`. Another Python or library version can give slightly different scores.

macOS / Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS, LightGBM needs the OpenMP runtime: if `import lightgbm` fails with `Library not loaded: libomp.dylib`, run `brew install libomp`.

Then, from the root of the repository:

```bash
python src/download_data.py
python src/preprocess.py
```

`preprocess.py` writes `data/processed/spotify_clean.csv` (81,056 rows, 18 columns). Run the notebooks **in order, 01 to 06**: `03_automl.ipynb` reads the scores saved by `02_baseline_model.ipynb`, and `06_voting_ensemble.ipynb` saves the final models in `models/`. The LightGBM and Random Forest searches take the longest.

To check that you have exactly the same data, the MD5 of the cleaned file must be `ee17ce53e078af2f19ec5f23cafd32fb`:

```bash
md5 data/processed/spotify_clean.csv                       # macOS
md5sum data/processed/spotify_clean.csv                    # Linux
certutil -hashfile data\processed\spotify_clean.csv MD5    # Windows
```

## Method

1. **Cleaning** (`src/preprocess.py`): remove the incomplete row, exact duplicates and impossible values (`tempo = 0`, `time_signature = 0`), then keep **one row per song** (same title and artists), its most popular release. The same song often exists as a single and an album track; keeping both would let one copy sit in training and another in the test set (leakage). A stable sort keeps the same row on every machine.
2. **Split and validation:** `GroupShuffleSplit` 80/20 (64,844 / 16,212 songs, `random_state=42`), then `StratifiedGroupKFold(n_splits=5)` on the training set. Every notebook uses the same split and folds.
3. **Pipeline:** `StandardScaler` on the 10 numeric audio features and `OneHotEncoder(handle_unknown='ignore')` on `explicit`, `key`, `mode`, `time_signature` and `track_genre` (144 columns), fitted inside each training fold only.
4. **Models:** Dummy and logistic regression (baseline); AutoML v0.1 (Linear SVM, k-NN, decision tree, Naive Bayes, with `SelectKBest` feature selection); tuned LightGBM and Random Forest; a soft Voting whose weights are chosen by grid search.
5. **Metrics:** ROC-AUC (main metric and refit criterion), F1 on the popular class, PR-AUC, precision, recall. Accuracy is for reference only: always predicting "not popular" already gives 75%.
6. **Decision threshold:** the threshold that maximises F1 on out-of-fold training predictions, applied once to the test set.

## AI usage

We used Claude to draft code and analyse results. The critical prompts are in [`ai-governance/PROMPT_LOG.md`](ai-governance/PROMPT_LOG.md). Four AI errors we caught (leakage through duplicate songs, outliers that did not exist, wrong threshold advice, a search grid too narrow) are documented with their corrections in [`ai-governance/AI_AUDIT.md`](ai-governance/AI_AUDIT.md).
