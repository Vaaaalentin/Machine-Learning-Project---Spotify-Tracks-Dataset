# Prompt logs — EDA & Baseline model

## EDA

### Prompt 1 — [Modèle: ChatGPT/Claude/etc.] — [Date]
**Objectif :** démarrer l’EDA du dataset Spotify Tracks.
**Prompt :**
"J’ai un dataset Spotify Tracks en CSV. Je veux faire une EDA rapide et propre en Python. Fais-moi un notebook avec pandas/seaborn qui charge le fichier, affiche shape, dtypes, valeurs manquantes, doublons, describe, et quelques distributions des variables principales. Fais simple, pas trop de blabla."

**Résultat utilisé :** structure de base du notebook EDA / chargement + premières stats.

### Prompt 2 — [Modèle] — [Date]
**Objectif :** visualisations utiles pour comprendre le dataset.
**Prompt :**
"Maintenant fais-moi les plots les plus utiles pour une EDA Spotify : distribution de popularity, danceability, energy, valence, tempo, et une matrice de corrélation. Style lisible, pas trop chargé. Je veux pouvoir mettre les figures dans results/figures."

**Résultat utilisé :** figures EDA et matrice de corrélation.

### Prompt 3 — [Modèle] — [Date]
**Objectif :** nettoyage basique sans trop transformer les données.
**Prompt :**
"Propose-moi un code de nettoyage basique pour ce dataset : gérer les valeurs manquantes, vérifier les doublons, repérer les outliers importants, et lister les variables catégorielles. Je veux rester sur un truc simple pour un projet ML, pas un nettoyage de fou."

**Résultat utilisé :** étapes de préparation / nettoyage dans l’EDA.

### Prompt 4 — [Modèle] — [Date]
**Objectif :** résumé des insights pour justifier le baseline.
**Prompt :**
"À partir d’une EDA Spotify tracks, quels insights tu retiendrais pour justifier un baseline model ? Je veux 5–6 points max, orientés features à utiliser et pièges à éviter."

**Résultat utilisé :** conclusion de l’EDA / choix des features du baseline.

---

## Baseline model

### Prompt 5 — [Modèle] — [Date]
**Objectif :** coder un premier baseline simple.
**Prompt :**
"Je veux un baseline model simple pour le dataset Spotify Tracks. Fais-moi un script Python avec train_test_split, un pipeline sklearn, standard scaler si besoin, et un modèle simple type logistic regression ou dummy classifier selon la target. Ajoute accuracy, f1-score, confusion matrix. Pas de deep learning, je veux un baseline rapide."

**Résultat utilisé :** première version du baseline model.

### Prompt 6 — [Modèle] — [Date]
**Objectif :** avoir une baseline naïve de comparaison.
**Prompt :**
"Ajoute un DummyClassifier pour comparer avec le vrai modèle. Je veux voir si mon baseline fait mieux qu’un modèle naïf. Fais-moi le code proprement et sauvegarde les résultats/figures dans results/figures."

**Résultat utilisé :** comparaison baseline vs dummy.

### Prompt 7 — [Modèle] — [Date]
**Objectif :** éviter le data leakage et choisir target/features.
**Prompt :**
"Aide-moi à choisir la target et les features pour un baseline Spotify sans data leakage. Je veux un truc simple : quelles colonnes garder, lesquelles exclure, et comment séparer X/y proprement."

**Résultat utilisé :** sélection des features / préparation X et y.

### Prompt 8 — [Modèle] — [Date]
**Objectif :** rendre le notebook présentable.
**Prompt :**
"Transforme ce code baseline en notebook propre avec des sections Markdown : chargement des données, préparation, modèle baseline, évaluation, conclusion. Garde le code simple et lisible pour un rendu de projet."

**Résultat utilisé :** notebook baseline final / structure du rendu.

### Prompt 9 — [Modèle] — [Date]
**Objectif :** debug rapide.
**Prompt :**
"J’ai une erreur sklearn dans mon baseline Spotify, probablement sur X/y ou les colonnes catégorielles. Peux-tu me donner une version corrigée simple sans changer toute la logique du code ?"

**Résultat utilisé :** correction d’erreur dans le baseline.
