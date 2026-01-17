# 🤖 Chatbot Juridique Tunisien - Documentation Complète

## 📋 Table des Matières

1. [Vue d'ensemble](#vue-densemble)
2. [Démonstration Vidéo](#-démonstration-vidéo)
3. [Architecture du Projet](#architecture-du-projet)
4. [Fichiers du Projet](#fichiers-du-projet)
5. [Fichiers à Supprimer](#-fichiers-à-supprimer-nettoyage)
6. [Workflow d'Utilisation](#workflow-dutilisation)
7. [Installation et Prérequis](#installation-et-prérequis)
8. [Déploiement avec Ngrok](#-déploiement-avec-ngrok)

> 📖 Pour une architecture détaillée, voir [ARCHITECTURE.md](ARCHITECTURE.md)

---

## 🎯 Vue d'ensemble

Ce projet est un **système RAG (Retrieval-Augmented Generation)** pour un chatbot juridique tunisien spécialisé dans la cybercriminalité et les infractions sur les réseaux sociaux.

Le système utilise l'intelligence artificielle pour :
- 🔍 **Rechercher** des informations juridiques pertinentes dans une base de connaissances
- 🤖 **Générer** des réponses précises basées sur la législation tunisienne
- 📚 **Augmenter** intelligemment les données d'entraînement pour améliorer les performances

### Technologies Utilisées

- **LLM**: Llama 3.2 (via Ollama)
- **Embeddings**: Nomic Embed Text (via Ollama)
- **Base de données vectorielle**: ChromaDB
- **Interface Web**: Streamlit
- **Augmentation de données**: IA (Ollama/Llama 3.2)

---
## 🎥 Démonstration Vidéo

<div align="center">

### 📹 Vidéo de Démonstration

<!-- Affiche une image cliquable ou un lien direct car GitHub n'affiche pas directement les vidéos locales -->

[![Regarder la vidéo de démonstration](https://img.shields.io/badge/▶️_Lancer-La_Vidéo_de_Démonstration-0052CC?style=for-the-badge&logo=google-chrome&logoColor=white)](Video/vidéo.mp4)

<br>  

**[🔗 Lien direct vers le fichier vidéo (MP4)](Video/vidéo.mp4)**

*Cliquez sur le bouton ou le lien ci-dessus pour télécharger/voir la démonstration*

</div>


### 📝 Comment Ajouter Votre Vidéo


2. **Si vous avez une vidéo locale** :
   - Uploadez-la sur YouTube, Vimeo, ou un autre service
   - Ou ajoutez un lien direct vers votre fichier vidéo


> 💡 **Astuce**: Vous pouvez aussi ajouter un lien direct vers une vidéo hébergée ailleurs ou un GIF animé pour la démonstration.

---

## 🏗️ Architecture du Projet

```
chatbot_juridique/
│
├── 📊 DONNÉES
│   ├── dataset_sanctions_tunisie.json          # Dataset principal (original + augmenté)
│   ├── dataset_sanctions_tunisie_backup_*.json # Backups automatiques
│   └── data/                                    # Fichiers PDF sources
│
├── 🧠 BACKEND RAG
│   ├── rag_chatbot.py                          # Système RAG avec augmentation sécurisée
│   ├── data_augmentation.py                    # Moteur d'augmentation intelligente
│   ├── run_augmentation.py                     # Interface simple pour l'augmentation
│   └── train_and_benchmark.py                  # Benchmark et sélection du meilleur modèle
│
├── 🌐 INTERFACES WEB
│   ├── streamlit_app.py                        # Interface Streamlit simple (RAG direct)
│   └── app.py                                  # Interface Streamlit avancée (avec meilleur modèle)
│
├── 🛠️ UTILITAIRES
│   ├── nlp_utils.py                            # Prétraitement texte (NLTK)
│   └── deploy_ngrok.py                         # Script de déploiement automatique
│
├── 💾 STOCKAGE
│   ├── chroma_db/                              # Base ChromaDB (streamlit_app.py)
│   ├── chroma_db_rag/                          # Base ChromaDB (rag_chatbot.py)
│   └── best_model.pkl                          # Meilleur modèle sauvegardé
│
└── 📄 DOCUMENTATION
    └── README.md                               # Ce fichier
```

### Flux de Données

```
1. Dataset JSON (Original)
   ↓
2. Split 80/20 (Train/Test) ← CRUCIAL: Avant augmentation
   ↓
3. Augmentation Intelligente (Train Set uniquement)
   ↓
4. Création d'Embeddings (Nomic Embed)
   ↓
5. Indexation dans ChromaDB
   ↓
6. RAG Pipeline:
   - Question utilisateur → Embedding
   - Recherche dans ChromaDB
   - Génération réponse (Llama 3.2)
```

---

## 📁 Fichiers du Projet

### 🎯 Fichiers Principaux (ESSENTIELS)

#### `rag_chatbot.py` ⭐ **CORE**
- **Rôle**: Backend RAG complet avec augmentation sécurisée
- **Fonctionnalités**:
  - ✅ Split 80/20 **AVANT** augmentation (évite la fuite de données)
  - ✅ Augmentation intelligente uniquement sur le train set
  - ✅ Indexation dans ChromaDB (`chroma_db_rag/`)
  - ✅ Pipeline RAG complet (retrieval + génération)
  - ✅ Évaluation sur test set vierge
- **Utilisation**: `python rag_chatbot.py`
- **Mode**: Console interactive (menu)

#### `data_augmentation.py` ⭐ **CORE**
- **Rôle**: Moteur d'augmentation de données intelligente
- **Fonctionnalités**:
  - ✅ Paraphrase des descriptions (Llama 3.2)
  - ✅ Génération de nouveaux exemples concrets
  - ✅ Ajout de synonymes et mots-clés
  - ✅ Backup automatique avant modification
  - ✅ Sauvegarde dans le fichier original
- **Classe principale**: `DataAugmenter`
- **Utilisé par**: `rag_chatbot.py`, `run_augmentation.py`, `train_and_benchmark.py`

#### `run_augmentation.py` ⭐ **RECOMMANDÉ**
- **Rôle**: Interface simple pour lancer l'augmentation
- **Fonctionnalités**:
  - ✅ Trouve automatiquement tous les datasets
  - ✅ Interface interactive avec questions
  - ✅ Affiche statistiques détaillées
  - ✅ Traite tous les datasets disponibles
- **Utilisation**: `python run_augmentation.py`
- **Note**: Utilise `data_augmentation.py` en interne

#### `streamlit_app.py` ⭐ **INTERFACE WEB**
- **Rôle**: Interface Streamlit simple (RAG direct)
- **Fonctionnalités**:
  - ✅ Interface web conviviale
  - ✅ Chatbot interactif
  - ✅ Évaluation du système
  - ✅ Affichage des sources
- **Utilisation**: `streamlit run streamlit_app.py`
- **Base de données**: `chroma_db/`

#### `app.py` ⭐ **INTERFACE WEB AVANCÉE**
- **Rôle**: Interface Streamlit avec meilleur modèle sélectionné
- **Fonctionnalités**:
  - ✅ Utilise `best_model.pkl` (TF-IDF, CamemBERT, ou Nomic)
  - ✅ Streaming des réponses (mot par mot)
  - ✅ Dashboard de performance
  - ✅ Graphiques comparatifs
- **Utilisation**: `streamlit run app.py`
- **Prérequis**: Exécuter `train_and_benchmark.py` d'abord

#### `train_and_benchmark.py` ⭐ **BENCHMARK**
- **Rôle**: Entraînement et sélection du meilleur modèle
- **Fonctionnalités**:
  - ✅ Teste 3 modèles: TF-IDF, CamemBERT, Nomic-Ollama
  - ✅ Calcule métriques (accuracy, F1, precision, recall)
  - ✅ Détection d'overfitting
  - ✅ Sauvegarde du meilleur modèle dans `best_model.pkl`
  - ✅ Génère `benchmark_results.csv`
- **Utilisation**: `python train_and_benchmark.py`
- **Durée**: ~10-30 minutes selon le dataset

---

### 🛠️ Fichiers Utilitaires

#### `nlp_utils.py`
- **Rôle**: Prétraitement texte pour français
- **Fonctionnalités**:
  - ✅ Tokenisation (NLTK)
  - ✅ Suppression stopwords (français + juridique)
  - ✅ Stemming (SnowballStemmer)
- **Utilisé par**: `app.py`

#### `deploy_ngrok.py`
- **Rôle**: Script de déploiement automatique avec Ngrok
- **Fonctionnalités**:
  - ✅ Vérifie que Ngrok et Streamlit sont installés
  - ✅ Lance automatiquement Streamlit
  - ✅ Crée le tunnel Ngrok
  - ✅ Ouvre le dashboard Ngrok
  - ✅ Gère l'arrêt proprement
- **Utilisation**: `python deploy_ngrok.py`
- **Options**: Port personnalisé, domaine réservé

---

### 📊 Fichiers de Données

#### `dataset_sanctions_tunisie.json` ⭐ **ESSENTIEL**
- **Rôle**: Base de données principale des infractions
- **Structure**:
  ```json
  {
    "dataset_info": {...},
    "infractions": [
      {
        "id": 1,
        "categorie": "...",
        "infraction": "...",
        "description": "...",
        "article": "...",
        "sanction_prison": "...",
        "sanction_amende": "...",
        "mots_cles": [...],
        "exemples": [...]
      }
    ]
  }
  ```
- **Utilisé par**: Tous les scripts principaux

#### `dataset_sanctions_tunisie_backup_*.json`
- **Rôle**: Backups automatiques créés avant augmentation
- **Format**: `*_backup_YYYYMMDD_HHMMSS.json`
- **Action recommandée**: ⚠️ **Peut être supprimé** (garder le plus récent si besoin)

#### `best_model.pkl`
- **Rôle**: Meilleur modèle de retrieval sauvegardé
- **Créé par**: `train_and_benchmark.py`
- **Utilisé par**: `app.py`
- **Contenu**: Modèle, embeddings, IDs, données brutes

#### `benchmark_results.csv`
- **Rôle**: Résultats du benchmark des modèles
- **Créé par**: `train_and_benchmark.py`
- **Utilisé par**: `app.py` (dashboard)

---

### 📂 Dossiers

#### `chroma_db/` et `chroma_db_rag/`
- **Rôle**: Bases de données vectorielles persistantes
- **Contenu**: Embeddings et métadonnées des documents
- **Action**: ⚠️ **Ne pas supprimer** (contient les indexations)

#### `data/`
- **Rôle**: Fichiers PDF sources (lois tunisiennes)
- **Action**: ⚠️ **Ne pas supprimer** (sources de référence)

#### `chatbot311/`
- **Rôle**: Environnement virtuel Python
- **Action**: ⚠️ **Ne pas supprimer** (dépendances)

---

## 🚀 Workflow d'Utilisation

### Workflow Recommandé

```
1. Préparation des Données
   └── (Optionnel) Augmenter: python run_augmentation.py

2. Entraînement et Benchmark
   └── python train_and_benchmark.py
       → Génère best_model.pkl et benchmark_results.csv

3. Utilisation
   ├── Interface Web Avancée: streamlit run app.py
   ├── Interface Web Simple: streamlit run streamlit_app.py
   └── Backend Console: python rag_chatbot.py
```

### Scénarios d'Utilisation

#### Scénario 1: Démarrage Rapide (Sans Augmentation)
```bash
# 1. Lancer l'interface simple
streamlit run streamlit_app.py
```

#### Scénario 2: Avec Augmentation et Benchmark
```bash
# 1. Augmenter le dataset
python run_augmentation.py

# 2. Entraîner et benchmarker
python train_and_benchmark.py

# 3. Lancer l'interface avancée
streamlit run app.py
```

#### Scénario 3: Test Backend RAG
```bash
# 1. Tester le système RAG complet
python rag_chatbot.py
# Choisir option 1 pour entraîner et évaluer
# Choisir option 2 pour poser des questions
```

---

## 📦 Installation et Prérequis

### Prérequis Système

1. **Python 3.8+**
2. **Ollama** installé et lancé
   ```bash
   # Installer Ollama: https://ollama.ai
   # Lancer le service
   ollama serve
   ```

### Installation des Dépendances

```bash
# Activer l'environnement virtuel
# Windows:
.\chatbot311\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

### Modèles Ollama Requis

```bash
# Télécharger les modèles
ollama pull llama3.2:latest
ollama pull nomic-embed-text:latest
```

### Structure des Dépendances

- **Ollama**: LLM et embeddings
- **ChromaDB**: Base de données vectorielle
- **Streamlit**: Interface web
- **scikit-learn**: Split et métriques
- **NLTK**: Prétraitement texte
- **Plotly**: Graphiques
- **Transformers** (optionnel): CamemBERT

---

## ⚠️ Fichiers à Supprimer (Nettoyage)

### ✅ Fichiers à Supprimer (Sécurisés)

#### Backups Anciens
- `dataset_sanctions_tunisie_backup_20260111_160923.json` (84 KB)


**Note**: Les backups sont créés automatiquement avant chaque augmentation. Vous pouvez supprimer les anciens pour libérer de l'espace.

### ❌ Fichiers à CONSERVER (Importants)

- ✅ Tous les fichiers `.py` (scripts essentiels)
- ✅ `dataset_sanctions_tunisie.json` (dataset principal)
- ✅ `best_model.pkl` (modèle entraîné)
- ✅ `benchmark_results.csv` (résultats benchmark)
- ✅ `chroma_db/` et `chroma_db_rag/` (bases vectorielles)
- ✅ `data/` (sources PDF)

### 🧹 Script de Nettoyage

Pour supprimer automatiquement les backups anciens:

```bash
# Utiliser le script de nettoyage
python cleanup_backups.py
```

Le script:
- ✅ Liste tous les backups
- ✅ Garde le plus récent
- ✅ Supprime les anciens (avec confirmation)
- ✅ Affiche l'espace libéré

---

## 🔍 Détails Techniques

### Augmentation de Données

L'augmentation est **intelligente** (pas de duplication):
- **Paraphrase**: Reformulation avec même sens juridique
- **Nouveaux exemples**: Situations similaires mais différentes
- **Synonymes**: Mots-clés enrichis

### Séparation Train/Test

**IMPORTANT**: Le split 80/20 se fait **AVANT** l'augmentation pour éviter:
- ❌ Fuite de données (data leakage)
- ❌ Biais d'évaluation
- ❌ Surenflement des métriques

### Modèles de Retrieval

1. **TF-IDF**: Rapide, baseline
2. **CamemBERT**: Spécialisé français, meilleure qualité
3. **Nomic-Ollama**: Équilibré, intégré avec Ollama

Le meilleur modèle est sélectionné automatiquement selon:
- Accuracy sur test set
- F1-Score
- Score régularisé (anti-overfitting)

---

## 📞 Support

Pour toute question ou problème:
1. Vérifier que Ollama est lancé: `ollama serve`
2. Vérifier que les modèles sont installés: `ollama list`
3. Consulter les logs d'erreur dans la console

---

## 📝 Notes Importantes

- ⚠️ **Ne jamais augmenter le test set** (seulement le train)
- ⚠️ **Toujours faire un backup** avant modification (automatique)
- ⚠️ **Le dataset peut être augmenté plusieurs fois** (backup créé à chaque fois)
- ✅ **L'augmentation est réversible** via les backups

---

## 🎯 Résumé des Commandes Essentielles

```bash
# Augmentation
python run_augmentation.py

# Benchmark
python train_and_benchmark.py

# Interface Web Simple
streamlit run streamlit_app.py

# Interface Web Avancée
streamlit run app.py

# Backend Console
python rag_chatbot.py

# Déploiement avec Ngrok
python deploy_ngrok.py
```

---

---

## 🌐 Déploiement avec Ngrok

### Qu'est-ce que Ngrok ?

Ngrok permet d'exposer votre application Streamlit locale sur Internet via un tunnel sécurisé, créant une URL publique accessible depuis n'importe où.

### 📋 Prérequis

1. **Compte Ngrok** (gratuit) : https://ngrok.com
2. **Token d'authentification** : Récupéré depuis votre dashboard Ngrok
3. **Application Streamlit** fonctionnelle localement

### 🚀 Installation de Ngrok

#### Windows

```bash
# Option 1: Téléchargement direct
# Téléchargez depuis https://ngrok.com/download
# Extrayez ngrok.exe dans un dossier accessible

# Option 2: Via Chocolatey (si installé)
choco install ngrok

# Option 3: Via Scoop (si installé)
scoop install ngrok
```

#### Linux/Mac

```bash
# Via Homebrew (Mac)
brew install ngrok/ngrok/ngrok

# Via apt (Linux)
curl -s https://ngrok-agent.s3.amazonaws.com/ngrok.asc | sudo tee /etc/apt/trusted.gpg.d/ngrok.asc >/dev/null
echo "deb https://ngrok-agent.s3.amazonaws.com buster main" | sudo tee /etc/apt/sources.list.d/ngrok.list
sudo apt update && sudo apt install ngrok
```

### ⚙️ Configuration

1. **Créer un compte Ngrok** : https://dashboard.ngrok.com/signup

2. **Récupérer votre token** :
   - Connectez-vous à https://dashboard.ngrok.com
   - Allez dans "Your Authtoken"
   - Copiez votre token

3. **Configurer Ngrok** :
   ```bash
   ngrok config add-authtoken VOTRE_TOKEN_ICI
   ```

### 🎯 Déploiement de l'Application Streamlit

#### Méthode 1 : Déploiement Simple (Tunnel Temporaire)

```bash
# Terminal 1 : Lancer Streamlit
streamlit run streamlit_app.py --server.port 8501

# Terminal 2 : Créer le tunnel Ngrok
ngrok http 8501
```

Ngrok affichera une URL publique comme :
```
Forwarding  https://xxxx-xx-xx-xx-xx.ngrok-free.app -> http://localhost:8501
```

**⚠️ Note**: Cette URL change à chaque redémarrage de Ngrok (plan gratuit).

#### Méthode 2 : Déploiement avec Domaine Fixe (Recommandé)

1. **Créer un domaine réservé** (plan gratuit) :
   - Allez sur https://dashboard.ngrok.com/cloud-edge/domains
   - Créez un domaine gratuit (ex: `mon-chatbot-juridique.ngrok-free.app`)

2. **Lancer avec le domaine fixe** :
   ```bash
   # Terminal 1 : Streamlit
   streamlit run streamlit_app.py --server.port 8501
   
   # Terminal 2 : Ngrok avec domaine fixe
   ngrok http 8501 --domain=mon-chatbot-juridique.ngrok-free.app
   ```

#### Méthode 3 : Script Automatique (Recommandé)

Un script `deploy_ngrok.py` est déjà inclus dans le projet :

```bash
# Déploiement automatique
python deploy_ngrok.py
```

Le script :
- ✅ Vérifie que Ngrok et Streamlit sont installés
- ✅ Lance automatiquement Streamlit
- ✅ Crée le tunnel Ngrok
- ✅ Ouvre le dashboard Ngrok (http://localhost:4040)
- ✅ Gère l'arrêt proprement (Ctrl+C)

**Options disponibles** :
- Choisir le port Streamlit
- Utiliser un domaine Ngrok réservé (optionnel)

### 🔒 Sécurité et Configuration

#### Configuration Streamlit pour Ngrok

Créez un fichier `.streamlit/config.toml` :

```toml
[server]
port = 8501
enableCORS = false
enableXsrfProtection = true

[browser]
gatherUsageStats = false
```

#### Variables d'Environnement (Optionnel)

```bash
# Windows PowerShell
$env:STREAMLIT_SERVER_PORT = "8501"
$env:STREAMLIT_SERVER_ADDRESS = "0.0.0.0"

# Linux/Mac
export STREAMLIT_SERVER_PORT=8501
export STREAMLIT_SERVER_ADDRESS=0.0.0.0
```

### 📱 Accès Mobile

Une fois déployé avec Ngrok, votre application est accessible :
- ✅ Depuis n'importe quel navigateur
- ✅ Depuis un smartphone/tablette
- ✅ Depuis n'importe où dans le monde

**URL publique** : `https://votre-domaine.ngrok-free.app`

### ⚠️ Limitations du Plan Gratuit

- ⏱️ **Sessions limitées** : 2 heures par session
- 🔄 **URL changeante** : L'URL change à chaque redémarrage (sauf avec domaine réservé)
- 👥 **Connexions simultanées** : Limitées
- 📊 **Trafic** : Limité

**Solutions** :
- Utiliser un domaine réservé (gratuit) pour URL fixe
- Redémarrer Ngrok si la session expire
- Passer au plan payant pour plus de fonctionnalités

### 🛠️ Dépannage

#### Erreur : "ngrok: command not found"
```bash
# Vérifier que Ngrok est dans le PATH
# Windows : Ajouter le dossier contenant ngrok.exe au PATH
# Linux/Mac : Vérifier l'installation
```

#### Erreur : "Authtoken not configured"
```bash
ngrok config add-authtoken VOTRE_TOKEN
```

#### Erreur : "Port already in use"
```bash
# Changer le port Streamlit
streamlit run streamlit_app.py --server.port 8502
# Puis utiliser ce port dans Ngrok
ngrok http 8502
```

#### L'application ne charge pas
- Vérifier que Streamlit tourne sur le bon port
- Vérifier les logs Ngrok pour les erreurs
- S'assurer que le firewall n'bloque pas les connexions

### 📝 Exemple de Workflow Complet

```bash
# 1. Activer l'environnement virtuel
.\chatbot311\Scripts\activate  # Windows
# source chatbot311/bin/activate  # Linux/Mac

# 2. Lancer Streamlit (Terminal 1)
streamlit run streamlit_app.py

# 3. Dans un nouveau terminal, lancer Ngrok (Terminal 2)
ngrok http 8501

# 4. Copier l'URL HTTPS affichée par Ngrok
# Exemple: https://abc123.ngrok-free.app

# 5. Partager l'URL avec vos utilisateurs
```

### 🔗 Ressources

- **Documentation Ngrok** : https://ngrok.com/docs
- **Dashboard Ngrok** : https://dashboard.ngrok.com
- **Streamlit Cloud** (Alternative) : https://streamlit.io/cloud

---

**Dernière mise à jour**: 2026-01-11
