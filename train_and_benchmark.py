"""
Script de Benchmark et Sélection du Meilleur Modèle RAG

"""

import json
import numpy as np
import pandas as pd
import pickle
import os
import time
import ollama
import torch
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import CamembertTokenizer, CamembertModel
from tqdm import tqdm
import warnings
import sys

# Import de votre classe d'augmentation
try:
    from data_augmentation import DataAugmenter
except ImportError:
    print("❌ Erreur: 'data_augmentation.py' introuvable.")
    sys.exit(1)

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
DATASET_PATH = "dataset_sanctions_tunisie.json"
RESULTS_FILE = "benchmark_results.csv"
BEST_MODEL_FILE = "best_model.pkl"

class ModelBenchmark:
    def __init__(self, json_path):
        print("\n" + "="*60)
        print("🚀 LANCEMENT DU BENCHMARK RAG")
        print("="*60)
        
        # 1. Chargement
        with open(json_path, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f).get('infractions', [])
        
        # 2. Split 80/20 (Avant augmentation !)
        self.train_data, self.test_data = self._split_data()
        
        # 3. Augmentation du Train Set uniquement
        self.train_data = self._augment_train(self.train_data)
        
        # 4. Préparation des textes et labels
        self.X_train_txt, self.y_train = self._prepare_text(self.train_data)
        self.X_test_txt, self.y_test = self._prepare_text(self.test_data)
        
        self.results = []

    def _split_data(self):
        print("\n✂️  Division Train/Test (80/20)...")
        cats = [d.get('categorie', 'Autre') for d in self.raw_data]
        try:
            # Stratification si possible
            train, test = train_test_split(self.raw_data, test_size=0.2, random_state=42, stratify=cats)
        except:
            train, test = train_test_split(self.raw_data, test_size=0.2, random_state=42)
        print(f"   Train (Base): {len(train)} | Test (Vierge): {len(test)}")
        return train, test

    def _augment_train(self, data):
        print("\n🧬 Augmentation du Train Set (Llama 3.2)...")
        augmenter = DataAugmenter("llama3.2:latest")
        aug_data = []
        for item in tqdm(data, desc="Génération"):
            try:
                # On ajoute l'original
                aug_data.append(item)
                # On ajoute 1 variation
                vars = augmenter.augment_infraction(item, augmentation_factor=1)
                aug_data.extend(vars)
            except:
                aug_data.append(item)
        print(f"   Train (Augmenté): {len(aug_data)} documents")
        return aug_data

    def _prepare_text(self, data):
        texts = []
        ids = []
        for item in data:
            # Texte riche pour l'embedding
            t = f"{item['infraction']} {item['description']} {item['article']} {' '.join(item['mots_cles'])}"
            texts.append(t)
            # L'ID sert de label (on nettoie les _aug_)
            clean_id = str(item['id']).split('_aug_')[0]
            ids.append(clean_id)
        return texts, ids

    def evaluate_model(self, name, encode_func, model_obj=None):
        print(f"\n⚙️ Test du modèle : {name}...")
        start_time = time.time()
        
        try:
            # 1. Encodage de la Base (Train)
            # Pour éviter les erreurs mémoire avec CamemBERT, on batch si besoin
            if name == "CamemBERT":
                train_embs = encode_func(self.X_train_txt, batch_size=8)
                test_embs = encode_func(self.X_test_txt, batch_size=8)
            else:
                train_embs = encode_func(self.X_train_txt)
                test_embs = encode_func(self.X_test_txt)

            # Matrice de similarité (Test x Train)
            sim_matrix = cosine_similarity(test_embs, train_embs)
            
            # On prend l'index du max pour chaque ligne
            preds_indices = np.argmax(sim_matrix, axis=1)
            
            # On convertit les indices en IDs réels
            y_pred = [self.y_train[i] for i in preds_indices]
            
            # 3. Calcul Métriques
            acc = accuracy_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            prec = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
            
            # Score Train (pour détection Overfitting)
            # On fait la même chose sur le train (auto-évaluation)
            sim_train = cosine_similarity(train_embs, train_embs)
            # On ignore la diagonale (soi-même) pour être réaliste ? Non, en RAG on a le droit de se trouver.
            y_pred_train = [self.y_train[i] for i in np.argmax(sim_train, axis=1)]
            acc_train = accuracy_score(self.y_train, y_pred_train)

            # Pénalité Overfitting
            gap = acc_train - acc
            score_final = acc - (max(0, gap - 0.10) * 2) # Pénalité si gap > 10%

            print(f"   ✅ Test Accuracy: {acc:.2%} | F1: {f1:.2%}")
            print(f"   ⚠️  Train Accuracy: {acc_train:.2%} (Gap: {gap:.2f})")
            
            self.results.append({
                'name': name,
                'accuracy': acc,
                'f1_score': f1,
                'precision': prec,
                'recall': rec,
                'train_acc': acc_train,
                'score_final': score_final,
                'time': time.time() - start_time,
                'model_obj': model_obj,
                'embeddings': train_embs # On garde les embeddings du train pour le chatbot
            })

        except Exception as e:
            print(f"❌ Échec {name}: {e}")

    def run(self):
        # --- 1. TF-IDF (Rapide & Baseline) ---
        print("\n🔹 Modèle 1: TF-IDF")
        vec = TfidfVectorizer()
        vec.fit(self.X_train_txt)
        self.evaluate_model("TF-IDF", 
                          lambda x, **k: vec.transform(x), 
                          model_obj=vec)

        # --- 2. CamemBERT (Français Expert) ---
        print("\n🔹 Modèle 2: CamemBERT")
        try:
            tok = CamembertTokenizer.from_pretrained('camembert-base')
            mod = CamembertModel.from_pretrained('camembert-base')
            
            def enc_camembert(texts, batch_size=8):
                res = []
                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i+batch_size]
                    inp = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=128)
                    with torch.no_grad(): out = mod(**inp)
                    res.extend(out.last_hidden_state.mean(dim=1).numpy())
                return np.array(res)

            self.evaluate_model("CamemBERT", enc_camembert, model_obj="camembert")
        except Exception as e: print(f"⚠️ CamemBERT ignoré: {e}")

        # --- 3. Nomic Embed (Ollama) ---
        print("\n🔹 Modèle 3: Nomic Embed (Ollama)")
        try:
            def enc_nomic(texts, **k):
                res = []
                for t in tqdm(texts, desc="Embedding"):
                    # Nettoyage basique
                    clean_t = t if t.strip() else "."
                    r = ollama.embeddings(model='nomic-embed-text', prompt=clean_t)
                    res.append(r['embedding'])
                return np.array(res)

            self.evaluate_model("Nomic-Ollama", enc_nomic, model_obj="nomic")
        except Exception as e: print(f"⚠️ Nomic ignoré (Ollama off ?): {e}")

        self._save_results()

    def _save_results(self):
        if not self.results: return
        
        # 1. Sauvegarde CSV (Pour l'analyse)
        df = pd.DataFrame(self.results).drop(columns=['model_obj', 'embeddings'])
        df.to_csv(RESULTS_FILE, index=False)
        print(f"\n📊 Résultats sauvegardés dans {RESULTS_FILE}")
        print(df[['name', 'accuracy', 'f1_score', 'train_acc', 'score_final']])

        # 2. Sélection du Champion
        best = sorted(self.results, key=lambda x: x['score_final'], reverse=True)[0]
        print(f"\n🏆 CHAMPION : {best['name']} (Score: {best['score_final']:.2%})")

        # 3. Sauvegarde pour le Chatbot
        # On sauvegarde tout ce dont le chatbot a besoin
        package = {
            'model_name': best['name'],
            'model_obj': best['model_obj'],
            'doc_embeddings': best['embeddings'], # Les vecteurs du Train Set (notre base de connaissance)
            'doc_ids': self.y_train, # Les IDs correspondants
            'raw_data': self.train_data # Les textes correspondants pour l'affichage
        }
        
        with open(BEST_MODEL_FILE, 'wb') as f:
            pickle.dump(package, f)
        print(f"💾 Modèle prêt : {BEST_MODEL_FILE}")

if __name__ == "__main__":
    bm = ModelBenchmark(DATASET_PATH)
    bm.run()