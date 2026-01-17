"""
RAG Chatbot Backend - Système RAG avec Augmentation Sécurisée (Post-Split)
Exécution: python rag_chatbot.py
"""

import json
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
import ollama
from sklearn.model_selection import train_test_split
import chromadb
from chromadb.config import Settings
import time
import os
import sys

# Import de votre script d'augmentation existant
try:
    from data_augmentation import DataAugmenter
except ImportError:
    print("❌ Erreur: Le fichier 'data_augmentation.py' est introuvable dans le dossier.")
    sys.exit(1)

@dataclass
class EvaluationMetrics:
    precision: float
    recall: float
    f1_score: float
    accuracy: float
    avg_response_time: float

class JuridicalRAGSystem:
    def __init__(self, dataset_path: str, apply_augmentation: bool = True):
        print("\n" + "="*70)
        print("🚀 INITIALISATION DU SYSTÈME RAG (Avec Augmentation Sécurisée)")
        print("="*70)
        
        self.apply_augmentation = apply_augmentation
        
        # 1. Vérifications techniques
        self._check_ollama()
        self.llm_model = "llama3.2:latest"
        self.embed_model = "nomic-embed-text:latest"
        self._check_models()
        
        # 2. Chargement Brut (Données Originales uniquement)
        self.raw_dataset = self._load_dataset(dataset_path)
        
        # 3. Division Train/Test (CRUCIAL : Avant toute augmentation)
        self.train_data, self.test_data = self._split_dataset()
        
        # 4. Augmentation (Uniquement sur le Train Set)
        if self.apply_augmentation:
            self.train_data = self._augment_training_set(self.train_data)
        
        # 5. ChromaDB & Indexation
        print("\n📦 Initialisation de ChromaDB...")
        self.chroma_client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            is_persistent=True,
            persist_directory="./chroma_db_rag"
        ))
        
        # On recrée la collection pour être propre
        try:
            self.chroma_client.delete_collection("juridical_tn_v2")
        except: pass
        
        self.collection = self.chroma_client.create_collection(
            name="juridical_tn_v2",
            metadata={"description": "Législation Tunisienne Augmentée"}
        )
        
        # Indexation des données d'entraînement (Originales + Augmentées)
        self._index_documents()
        
        print("\n✅ Système RAG prêt et entraîné proprement!")

    def _check_ollama(self):
        try:
            ollama.list()
            print("✅ Ollama détecté.")
        except:
            print("❌ Erreur: Ollama n'est pas lancé. Exécutez 'ollama serve'")
            sys.exit(1)

    def _check_models(self):
        print("🔍 Vérification des modèles Ollama...")
        try:
            models = [m['name'] for m in ollama.list()['models']]
            for target in [self.llm_model, self.embed_model]:
                clean_target = target.split(':')[0] # enlève :latest pour la vérif
                found = any(clean_target in m for m in models)
                if not found:
                    print(f"⬇️ Téléchargement de {target}...")
                    ollama.pull(target)
                else:
                    print(f"✅ Modèle {target} présent.")
        except Exception as e:
            print(f"⚠️ Erreur vérification modèles: {e}")

    def _load_dataset(self, path: str) -> List[Dict]:
        print(f"\n📚 Chargement: {path}")
        if not os.path.exists(path):
            print(f"❌ Fichier introuvable: {path}")
            sys.exit(1)
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # On s'assure de prendre les données brutes, pas celles déjà augmentées
            return data.get('infractions', data)

    def _split_dataset(self) -> Tuple[List[Dict], List[Dict]]:
        """Divise les données brutes AVANT toute modification"""
        print("\n✂️  Division Train/Test (80/20)...")
        # On essaie de stratifier par catégorie si possible
        categories = [d.get('categorie', 'Autre') for d in self.raw_dataset]
        
        try:
            # Vérif si on a assez de données par catégorie pour stratifier
            from collections import Counter
            counts = Counter(categories)
            if all(c > 1 for c in counts.values()):
                train, test = train_test_split(
                    self.raw_dataset, test_size=0.2, random_state=42, stratify=categories
                )
            else:
                raise ValueError("Pas assez de données pour stratifier")
        except:
            print("⚠️ Stratification impossible, split aléatoire simple.")
            train, test = train_test_split(
                self.raw_dataset, test_size=0.2, random_state=42
            )
            
        print(f"   Données Originales: {len(self.raw_dataset)}")
        print(f"   Train Set (Base):   {len(train)}")
        print(f"   Test Set (Propre):  {len(test)}")
        return train, test

    def _augment_training_set(self, train_data: List[Dict]) -> List[Dict]:
        """Augmente UNIQUEMENT les données d'entraînement"""
        print("\n🧬 Augmentation du Train Set en cours (via DataAugmenter)...")
        # Instanciation de votre classe d'augmentation
        augmenter = DataAugmenter(self.llm_model)
        
        augmented_train = []
        total = len(train_data)
        
        print("⏳ Génération des variations (cela peut prendre du temps)...")
        for i, item in enumerate(train_data):
            print(f"   Traitement {i+1}/{total}: {item.get('infraction','Inconnu')[:30]}...", end='\r')
            try:
                # Facteur 1 = l'original + 1 variation complète
                # On utilise votre méthode existante 'augment_infraction'
                variations = augmenter.augment_infraction(item, augmentation_factor=1)
                augmented_train.extend(variations)
            except Exception as e:
                # En cas d'erreur, on garde au moins l'original
                augmented_train.append(item)
                
        print(f"\n✅ Augmentation terminée.")
        print(f"   Train Set Final: {len(augmented_train)} documents (Original + Augmenté)")
        return augmented_train

    def _create_document_text(self, item: Dict) -> str:
        # Création d'un texte riche pour l'embedding
        return f"""
        INFRACTION: {item.get('infraction', '')}
        CATEGORIE: {item.get('categorie', '')}
        DESCRIPTION: {item.get('description', '')}
        LOI: {item.get('article', '')}
        SANCTIONS: {item.get('sanction_prison', '')} prison, {item.get('sanction_amende', '')} amende
        MOTS-CLES: {', '.join(item.get('mots_cles', []))}
        EXEMPLES: {', '.join(item.get('exemples', []))}
        """.strip()

    def _index_documents(self):
        """Vectorisation et Indexation"""
        print(f"\n📦 Indexation de {len(self.train_data)} documents dans ChromaDB...")
        
        docs, embeds, metas, ids = [], [], [], []
        
        for i, item in enumerate(self.train_data):
            text = self._create_document_text(item)
            try:
                # Appel à Nomic pour l'embedding
                emb = ollama.embeddings(model=self.embed_model, prompt=text)['embedding']
                
                docs.append(text)
                embeds.append(emb)
                
            
                clean_id = str(item.get('id', i))
                
                meta = {
                    "id": clean_id,
                    "cat": item.get('categorie', 'Autre'),
                
                    "source": "augmented" if "_aug_" in clean_id else "original"
                }
                metas.append(meta)
                
                ids.append(f"doc_{i}")
                print(f"   Vectorisation {i+1}/{len(self.train_data)}", end='\r')
            except Exception as e: 
                continue
            
        self.collection.add(documents=docs, embeddings=embeds, metadatas=metas, ids=ids)
        print("\n✅ Indexation terminée.")

    def query(self, user_text: str) -> str:
        """Processus RAG complet"""
        # 1. Embedding question
        q_emb = ollama.embeddings(model=self.embed_model, prompt=user_text)['embedding']
        
        # 2. Retrieval
        results = self.collection.query(query_embeddings=[q_emb], n_results=3)
        
        if not results['documents'] or not results['documents'][0]:
            return "Désolé, je ne trouve pas d'information pertinente."
            
        # 3. Construction Contexte
        context = "\n---\n".join(results['documents'][0])
        
        # 4. Generation
        prompt = f"""Tu es un assistant juridique tunisien expert.
        
        CONTEXTE JURIDIQUE TROUVÉ :
        {context}
        
        QUESTION UTILISATEUR : 
        {user_text}
        
        INSTRUCTIONS :
        Réponds à la question en utilisant UNIQUEMENT le contexte ci-dessus.
        Cite l'article de loi et les sanctions précises.
        Sois clair et professionnel.
        """
        
        print("\n🤖 Génération de la réponse avec Llama 3.2...")
        resp = ollama.generate(model=self.llm_model, prompt=prompt)
        return resp['response']

    def evaluate(self):
        """Évaluation sur le Test Set (qui n'a jamais été vu ni augmenté)"""
        print("\n" + "="*70)
        print("📊 ÉVALUATION DU MODÈLE (Sur données vierges)")
        print("="*70)
        
        correct = 0
        total = len(self.test_data)
        times = []
        
        for i, item in enumerate(self.test_data):
            start = time.time()
            
            # On simule une question utilisateur
            query = f"Quelles sont les sanctions pour {item.get('infraction')} ?"
            
            # Retrieval
            q_emb = ollama.embeddings(model=self.embed_model, prompt=query)['embedding']
            results = self.collection.query(query_embeddings=[q_emb], n_results=3)
            
            times.append(time.time() - start)
            
            # Vérification : Est-ce qu'on a retrouvé l'ID original ?
            found_ids = [m['id'] for m in results['metadatas'][0]]
            target_id = str(item['id'])
            
            # L'ID trouvé peut être "1" (original) ou "1_aug_1" (augmenté).
            # On vérifie si la racine correspond.
            is_found = any(fid.split('_aug_')[0] == target_id for fid in found_ids)
            
            if is_found: correct += 1
            status = "✅" if is_found else "❌"
            print(f"   Test {i+1}/{total}: {status} - {item.get('infraction')[:40]}...")
            
        acc = correct / total
        avg_time = sum(times) / len(times) if times else 0
        
        print("\n📈 RÉSULTATS FINAUX :")
        print(f"   Précision (Accuracy) : {acc:.2%} ({correct}/{total})")
        print(f"   Temps moyen recherche : {avg_time:.3f}s")
        
        if acc > 0.8:
            print("\n🌟 EXCELLENT RÉSULTAT ! L'augmentation a bien fonctionné sans fuite de données.")
        elif acc > 0.6:
            print("\n👍 BON RÉSULTAT. Le modèle généralise bien.")
        else:
            print("\n⚠️ RÉSULTAT MOYEN. Essayez d'augmenter le facteur d'augmentation.")

# --- MAIN ---
if __name__ == "__main__":
    # Nom de votre fichier JSON original (NON augmenté)
    DATASET_FILE = "dataset_sanctions_tunisie.json"
    
    # Mode Interactif
    while True:
        print("\n" + "="*30)
        print(" MENU RAG SYSTEM ")
        print("="*30)
        print("1. Entraîner & Évaluer (Load -> Split -> Augment -> Index)")
        print("2. Poser une question (Chatbot)")
        print("3. Quitter")
        
        choix = input("\n👉 Choix : ").strip()
        
        if choix == "1":
            # On lance tout le processus proprement
            rag = JuridicalRAGSystem(DATASET_FILE, apply_augmentation=True)
            rag.evaluate()
            
        elif choix == "2":
            # On initialise juste (si pas fait) et on discute
            if 'rag' not in locals():
                print("⚠️ Chargement du système...")
                rag = JuridicalRAGSystem(DATASET_FILE, apply_augmentation=True)
            
            while True:
                q = input("\n💬 Votre question (ou 'm' pour menu) : ")
                if q.lower() == 'm': break
                print(f"\n{rag.query(q)}\n")
                
        elif choix == "3":
            print("Au revoir !")
            break