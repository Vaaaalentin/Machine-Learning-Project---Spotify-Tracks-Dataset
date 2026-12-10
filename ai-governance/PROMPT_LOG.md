# PROMPT_LOG.md

## Interaction 1 — Feature engineering et prévention du data leakage

**Contexte :** choix des features et préparation des données pour le baseline.

**Prompt 1 :**
"J'ai un dataset Spotify Tracks avec plein de colonnes (audio features, popularity, etc.). Je veux construire un modèle de classification pour prédire la target. Aide-moi à choisir les features pertinentes et à éviter le data leakage. Quelles colonnes je dois exclure absolument ? Comment gérer les variables catégorielles et les éventuelles colonnes ID ?"

**Prompt 2 :**
"Pour mon baseline, je dois séparer X et y. Comment je m'assure que le split train/test est propre et qu'il n'y a pas de fuite d'information ? Est-ce que je dois faire le scaling avant ou après le split ? Montre-moi un exemple de pipeline sklearn simple qui évite le leakage."

**Prompt 3 :**
"J'ai des variables comme 'time_signature' ou 'key' qui sont catégorielles mais encodées en nombres. Est-ce que je dois les traiter comme catégorielles ou numériques ? Et pour 'explicit' (booléen), comment l'encoder proprement ?"

**Résultat utilisé :** sélection des features, exclusion des identifiants, pipeline avec ColumnTransformer et split stratifié.

---

## Interaction 2 — Sélection des tests statistiques et vérification des hypothèses

**Contexte :** avant de modéliser, on veut vérifier les hypothèses (normalité, colinéarité, déséquilibre de classes).

**Prompt 1 :**
"Je veux vérifier la normalité des variables numériques de mon dataset Spotify avant de faire des tests stats. Quels tests tu me conseilles (Shapiro-Wilk, Kolmogorov-Smirnov, Anderson-Darling) et comment je les applique facilement en Python ? Je veux aussi des QQ-plots."

**Prompt 2 :**
"Comment détecter la colinéarité entre les features audio (danceability, energy, loudness, etc.) ? Je pensais calculer la matrice de corrélation et le VIF. Tu peux me donner le code pour le VIF et m'expliquer comment interpréter les seuils ?"

**Prompt 3 :**
"Si je fais de la classification, comment je vérifie le déséquilibre de classes dans ma target ? Quelles métriques je dois regarder en priorité si les classes sont déséquilibrées ? Est-ce que je dois utiliser des techniques de rééchantillonnage ou plutôt ajuster les poids de classe ?"

**Résultat utilisé :** tests de normalité, matrice de corrélation, VIF, analyse de la distribution des classes.

---

## Interaction 3 — Sélection du modèle et choix des métriques

**Contexte :** choix du modèle baseline et des métriques d'évaluation.

**Prompt 1 :**
"Pour mon baseline sur Spotify Tracks, je veux comparer plusieurs modèles simples : Logistic Regression, Random Forest, et un DummyClassifier. Quel modèle tu me conseilles de prendre comme baseline principal et pourquoi ? Je veux rester simple mais justifier le choix."

**Prompt 2 :**
"Quelles métriques je dois utiliser pour évaluer mon modèle de classification ? Je pensais à accuracy, f1-score (macro/micro ?), et peut-être ROC-AUC. Mais si les classes sont déséquilibrées, l'accuracy est trompeuse. Aide-moi à choisir les métriques les plus adaptées et à les interpréter."

**Prompt 3 :**
"Comment je peux comparer objectivement deux modèles (par exemple Logistic Regression vs Random Forest) sur mon dataset ? Je veux utiliser la validation croisée. Quel type de CV (StratifiedKFold ?) et quelles métriques agréger ?"

**Résultat utilisé :** choix du modèle baseline, métriques adaptées (f1 macro, ROC-AUC), comparaison via validation croisée.

---

## Interaction 4 — Hyperparameter tuning

**Contexte :** optimisation des hyperparamètres du modèle retenu.

**Prompt 1 :**
"Je veux faire du hyperparameter tuning pour mon modèle (par exemple Random Forest) sur le dataset Spotify. Je veux utiliser GridSearchCV ou RandomizedSearchCV. Quels hyperparamètres sont les plus importants à tuner pour un Random Forest ? Et comment je choisis la grille de valeurs sans que ça prenne 3 heures ?"

**Prompt 2 :**
"Comment j'évite l'overfitting pendant le tuning ? Je veux utiliser une validation croisée imbriquée ou au moins un jeu de validation séparé. Tu peux me montrer un exemple de code propre avec GridSearchCV et un scoring adapté (f1_macro par exemple) ?"

**Prompt 3 :**
"Après le tuning, comment je sélectionne le meilleur modèle et je vérifie qu'il généralise bien ? Je veux évaluer sur le test set et comparer avec le baseline non tuné. Quelles précautions prendre pour ne pas biaiser l'évaluation ?"

**Résultat utilisé :** grille de recherche, validation croisée, sélection du meilleur modèle, évaluation finale sur test set.
