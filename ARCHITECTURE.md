# 🏗️ Architecture Détaillée du Projet

## Vue d'Ensemble de l'Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    COUCHE PRÉSENTATION                       │
├─────────────────────────────────────────────────────────────┤
│  streamlit_app.py          │  app.py                        │
│  (Interface Simple)        │  (Interface Avancée)           │
│  - RAG Direct              │  - Meilleur Modèle             │
│  - ChromaDB                │  - Benchmark                  │
└──────────────┬──────────────┴──────────────┬─────────────────┘
               │                             │
               └──────────────┬──────────────┘
                              │
┌─────────────────────────────▼───────────────────────────────┐
│                    COUCHE LOGIQUE MÉTIER                    │
├─────────────────────────────────────────────────────────────┤
│  rag_chatbot.py                                             │
│  - JuridicalRAGSystem                                       │
│    ├── Split Train/Test (80/20)                            │
│    ├── Augmentation (Train uniquement)                      │
│    ├── Indexation ChromaDB                                 │
│    ├── Retrieval (Similarity Search)                       │
│    └── Génération (Llama 3.2)                              │
└──────────────┬──────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────────┐
│              COUCHE AUGMENTATION DE DONNÉES                  │
├─────────────────────────────────────────────────────────────┤
│  data_augmentation.py                                       │
│  - DataAugmenter                                            │
│    ├── paraphrase_description()                            │
│    ├── generate_example_variations()                        │
│    └── generate_keyword_synonyms()                          │
│                                                              │
│  run_augmentation.py                                        │
│  - Interface utilisateur pour l'augmentation                │
└──────────────┬──────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────────┐
│              COUCHE BENCHMARK & SÉLECTION                    │
├─────────────────────────────────────────────────────────────┤
│  train_and_benchmark.py                                     │
│  - ModelBenchmark                                           │
│    ├── Test TF-IDF                                          │
│    ├── Test CamemBERT                                       │
│    ├── Test Nomic-Ollama                                    │
│    └── Sélection du meilleur → best_model.pkl              │
└──────────────┬──────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────────┐
│              COUCHE UTILITAIRES                              │
├─────────────────────────────────────────────────────────────┤
│  nlp_utils.py                                               │
│  - TextPreprocessor                                         │
│    └── Prétraitement texte (tokenisation, stopwords, etc.) │
└──────────────────────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────────┐
│              COUCHE DONNÉES                                  │
├─────────────────────────────────────────────────────────────┤
│  dataset_sanctions_tunisie.json                             │
│  - Infractions originales + augmentées                      │
│                                                              │
│  chroma_db/ & chroma_db_rag/                                │
│  - Embeddings vectoriels                                    │
│  - Métadonnées                                              │
└──────────────────────────────────────────────────────────────┘
```

## Flux de Données Détaillé

### 1. Pipeline d'Augmentation

```
Dataset Original (JSON)
    ↓
[run_augmentation.py]
    ↓
[data_augmentation.py]
    ├── Backup automatique
    ├── Pour chaque infraction:
    │   ├── Paraphrase (Llama 3.2)
    │   ├── Nouveaux exemples
    │   └── Synonymes
    ↓
Dataset Augmenté (même fichier)
```

### 2. Pipeline RAG (rag_chatbot.py)

```
Dataset JSON
    ↓
Split 80/20 (Train/Test)
    ↓
Augmentation Train Set uniquement
    ↓
Création Embeddings (Nomic)
    ↓
Indexation ChromaDB
    ↓
┌─────────────────┐
│  Question User  │
└────────┬────────┘
         ↓
    Embedding Question
         ↓
    Recherche Similarité
         ↓
    Top-K Documents
         ↓
    Construction Contexte
         ↓
    Génération (Llama 3.2)
         ↓
    Réponse Finale
```

### 3. Pipeline Benchmark (train_and_benchmark.py)

```
Dataset JSON
    ↓
Split 80/20
    ↓
Augmentation Train
    ↓
┌─────────────────────────────────┐
│  Test Modèle 1: TF-IDF         │
│  Test Modèle 2: CamemBERT       │
│  Test Modèle 3: Nomic-Ollama   │
└──────────────┬──────────────────┘
               ↓
    Calcul Métriques
               ↓
    Sélection Meilleur
               ↓
    Sauvegarde best_model.pkl
```

## Interactions Entre Composants

### Dépendances

```
app.py
  ├── best_model.pkl (créé par train_and_benchmark.py)
  ├── benchmark_results.csv (créé par train_and_benchmark.py)
  └── nlp_utils.py

streamlit_app.py
  └── dataset_sanctions_tunisie.json

rag_chatbot.py
  ├── data_augmentation.py
  └── dataset_sanctions_tunisie.json

train_and_benchmark.py
  ├── data_augmentation.py
  └── dataset_sanctions_tunisie.json

run_augmentation.py
  └── data_augmentation.py
```

## Technologies et Bibliothèques

### Backend
- **Ollama**: LLM (Llama 3.2) + Embeddings (Nomic)
- **ChromaDB**: Base de données vectorielle
- **scikit-learn**: Split, métriques, TF-IDF

### Frontend
- **Streamlit**: Interface web
- **Plotly**: Graphiques interactifs

### NLP
- **NLTK**: Prétraitement texte
- **Transformers** (optionnel): CamemBERT

## Sécurité des Données

### Protection contre Data Leakage

1. **Split AVANT augmentation**: Le test set reste vierge
2. **Augmentation uniquement sur train**: Pas de contamination
3. **Backups automatiques**: Restauration possible
4. **IDs traçables**: `id_aug_X` pour les versions augmentées

### Validation

- Vérification des catégories avant stratification
- Gestion des erreurs (fallback sur split aléatoire)
- Logs détaillés pour traçabilité
