"""
Interface Streamlit pour le Chatbot Juridique Tunisien
SOLUTION COMPLÈTE - Tout dans un seul fichier
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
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

# =====================================================================
# BACKEND RAG - Classe JuridicalRAGSystem
# =====================================================================

@dataclass
class EvaluationMetrics:
    """Métriques d'évaluation du système RAG"""
    precision: float
    recall: float
    f1_score: float
    accuracy: float
    avg_response_time: float

class JuridicalRAGSystem:
    """Système RAG pour le chatbot juridique tunisien"""
    
    def __init__(self, dataset_path: str):
        """Initialise le système RAG"""
        print("🚀 Initialisation du système RAG...")
        
        # Charger le dataset
        self.dataset = self._load_dataset(dataset_path)
        
        # Configuration Ollama
        self.llm_model = "llama3.2:latest"
        self.embed_model = "nomic-embed-text:latest"
        
        # Initialiser ChromaDB
        self.chroma_client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            is_persistent=True,
            persist_directory="./chroma_db"
        ))
        
        # Créer la collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="juridical_tn",
            metadata={"description": "Législation tunisienne cybercriminalité"}
        )
        
        # Split train/test
        self.train_data, self.test_data = self._split_dataset()
        
        # Embeddings et stockage
        self._index_documents()
        
        # Métriques
        self.metrics = None
    
    def _load_dataset(self, path: str) -> List[Dict]:
        """Charge le dataset JSON"""
        print(f"📚 Chargement du dataset: {path}")
        
        if not os.path.exists(path):
            raise FileNotFoundError(f"❌ Le fichier '{path}' n'existe pas!\n"
                                  f"   Chemin actuel: {os.getcwd()}\n"
                                  f"   Créez le fichier ou modifiez le nom dans le code.")
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        infractions = data['infractions']
        print(f"✅ {len(infractions)} infractions chargées")
        return infractions
    
    def _split_dataset(self) -> Tuple[List[Dict], List[Dict]]:
        """Divise le dataset 80/20 avec sécurité anti-crash"""
        print("✂️  Division du dataset (80% train / 20% test)...")
        
        # 1. Récupération et analyse des catégories
        # On utilise .get() pour éviter les erreurs si la clé manque
        categories = [d.get('categorie', 'Autre') for d in self.dataset]
        
        # 2. Calculs statistiques
        n_total = len(self.dataset)
        n_test = int(n_total * 0.2)  # Nombre d'éléments qui iront dans le test
        unique_classes = set(categories)
        n_classes = len(unique_classes)
        
        print(f"   Stats: {n_total} éléments, {n_classes} catégories.")
        print(f"   Taille cible du Test Set: ~{n_test} éléments.")

        # 3. Logique de décision pour la stratification
        stratify_option = None
        
        # Condition A : A-t-on assez de place dans le test set pour mettre une de chaque catégorie ?
        if n_test < n_classes:
            print(f"⚠️  Stratification impossible : Le test set ({n_test}) est plus petit que le nombre de catégories ({n_classes}).")
            print("   -> Passage en mode aléatoire simple.")
            stratify_option = None
            
        # Condition B : Est-ce que chaque catégorie existe au moins 2 fois ?
        else:
            from collections import Counter
            counts = Counter(categories)
            min_count = min(counts.values())
            
            if min_count < 2:
                print(f"⚠️  Stratification impossible : Certaines catégories n'apparaissent qu'une fois.")
                print("   -> Passage en mode aléatoire simple.")
                stratify_option = None
            else:
                print("✅ Stratification activée (Distribution équilibrée garantie).")
                stratify_option = categories

        # 4. Exécution du split avec filet de sécurité
        try:
            train, test = train_test_split(
                self.dataset, 
                test_size=0.2, 
                random_state=42,
                stratify=stratify_option
            )
        except ValueError as e:
            # Si malgré les vérifications ça plante, on force le mode aléatoire
            print(f"⚠️  Erreur inattendue lors de la stratification : {e}")
            print("   -> Force mode aléatoire.")
            train, test = train_test_split(
                self.dataset, 
                test_size=0.2, 
                random_state=42,
                stratify=None
            )
        
        print(f"📊 Train set: {len(train)} exemples")
        print(f"📊 Test set: {len(test)} exemples")
        
        return train, test
    
    def _create_document_text(self, infraction: Dict) -> str:
        """Crée un texte structuré pour chaque infraction"""
        text = f"""
INFRACTION: {infraction['infraction']}
CATÉGORIE: {infraction['categorie']}
DESCRIPTION: {infraction['description']}
ARTICLE DE LOI: {infraction['article']}
SANCTION PRISON: {infraction['sanction_prison']}
SANCTION AMENDE: {infraction['sanction_amende']}
AGGRAVATION: {infraction.get('aggravation', 'Non spécifié')}
MOTS-CLÉS: {', '.join(infraction['mots_cles'])}
EXEMPLES: {' | '.join(infraction['exemples'])}
"""
        return text.strip()
    
    def _get_embedding(self, text: str) -> List[float]:
        """Génère un embedding avec Ollama nomic-embed-text"""
        response = ollama.embeddings(
            model=self.embed_model,
            prompt=text
        )
        return response['embedding']
    
    def _index_documents(self):
        """Indexe les documents du train set dans ChromaDB"""
        print("🔨 Création des embeddings et indexation...")
        
        # Vérifier si déjà indexé
        if self.collection.count() > 0:
            print(f"ℹ️  Collection déjà indexée ({self.collection.count()} documents)")
            return
        
        documents = []
        embeddings = []
        metadatas = []
        ids = []
        
        for i, infraction in enumerate(self.train_data):
            # Créer le texte
            doc_text = self._create_document_text(infraction)
            documents.append(doc_text)
            
            # Créer l'embedding
            embedding = self._get_embedding(doc_text)
            embeddings.append(embedding)
            
            # Métadonnées
            metadatas.append({
                'id': str(infraction['id']),
                'categorie': infraction['categorie'],
                'article': infraction['article'],
                'sanction_prison': infraction['sanction_prison'],
                'sanction_amende': infraction['sanction_amende']
            })
            
            ids.append(f"doc_{i}")
            
            if (i + 1) % 10 == 0:
                print(f"   Indexé: {i + 1}/{len(self.train_data)} documents")
        
        # Ajouter à ChromaDB
        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"✅ {len(documents)} documents indexés dans ChromaDB")
    
    def retrieve_relevant_docs(self, query: str, top_k: int = 3) -> List[Dict]:
        """Récupère les documents pertinents pour une requête"""
        # Créer embedding de la requête
        query_embedding = self._get_embedding(query)
        
        # Rechercher dans ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        relevant_docs = []
        for i in range(len(results['documents'][0])):
            relevant_docs.append({
                'document': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i] if 'distances' in results else None
            })
        
        return relevant_docs
    
    def generate_response(self, query: str, relevant_docs: List[Dict]) -> str:
        """Génère une réponse avec Llama 3.2"""
        
        # Construire le contexte
        context = "\n\n".join([
            f"DOCUMENT {i+1}:\n{doc['document']}" 
            for i, doc in enumerate(relevant_docs)
        ])
        
        # Prompt pour Llama
        prompt = f"""Tu es un assistant juridique expert en droit tunisien, spécialisé dans la cybercriminalité et les infractions sur les réseaux sociaux.

CONTEXTE JURIDIQUE:
{context}

QUESTION DE L'UTILISATEUR:
{query}

INSTRUCTIONS:
1. Analyse la question et identifie l'infraction concernée
2. Fournis une réponse claire et structurée avec:
   - L'infraction identifiée
   - L'article de loi applicable
   - Les sanctions prévues (prison + amende)
   - Les circonstances aggravantes si applicables
   - Des conseils juridiques pratiques
   - Des recommandations pour éviter cette infraction

Réponds en français de manière professionnelle et accessible."""

        # Génération avec Llama 3.2
        response = ollama.generate(
            model=self.llm_model,
            prompt=prompt,
            options={
                'temperature': 0.3,
                'top_p': 0.9,
                'max_tokens': 1000
            }
        )
        
        return response['response']
    
    def query(self, user_question: str) -> Dict:
        """Pipeline complet de requête RAG"""
        start_time = time.time()
        
        # 1. Récupération des documents pertinents
        relevant_docs = self.retrieve_relevant_docs(user_question, top_k=3)
        
        # 2. Génération de la réponse
        response = self.generate_response(user_question, relevant_docs)
        
        response_time = time.time() - start_time
        
        return {
            'question': user_question,
            'response': response,
            'relevant_docs': relevant_docs,
            'response_time': response_time
        }
    
    def evaluate_system(self, num_test_samples: int = None) -> EvaluationMetrics:
        """Évalue le système sur le test set"""
        print("\n" + "="*60)
        print("📊 ÉVALUATION DU SYSTÈME RAG")
        print("="*60)
        
        test_samples = self.test_data[:num_test_samples] if num_test_samples else self.test_data
        
        correct_retrievals = 0
        total_samples = len(test_samples)
        response_times = []
        
        print(f"\n🧪 Test sur {total_samples} exemples du test set...\n")
        
        for i, infraction in enumerate(test_samples):
            # Créer une question synthétique
            query = f"Que dit la loi sur {infraction['infraction'].lower()}?"
            
            # Requête RAG
            start_time = time.time()
            relevant_docs = self.retrieve_relevant_docs(query, top_k=3)
            response_time = time.time() - start_time
            response_times.append(response_time)
            
            # Vérifier si le document correct est dans les top-3
            target_id = str(infraction['id'])
            retrieved_ids = [doc['metadata']['id'] for doc in relevant_docs]
            
            if target_id in retrieved_ids:
                correct_retrievals += 1
            
            # Afficher progression
            if (i + 1) % 5 == 0:
                progress = (i + 1) / total_samples * 100
                print(f"   Progress: {i+1}/{total_samples} ({progress:.1f}%)")
        
        # Calculer les métriques
        accuracy = correct_retrievals / total_samples
        precision = accuracy
        recall = accuracy
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        avg_response_time = np.mean(response_times)
        
        metrics = EvaluationMetrics(
            precision=precision,
            recall=recall,
            f1_score=f1,
            accuracy=accuracy,
            avg_response_time=avg_response_time
        )
        
        self.metrics = metrics
        
        # Afficher les résultats
        print("\n" + "="*60)
        print("📈 RÉSULTATS DE L'ÉVALUATION")
        print("="*60)
        print(f"\n📊 TRAIN SET: {len(self.train_data)} exemples (80%)")
        print(f"📊 TEST SET: {len(self.test_data)} exemples (20%)")
        print(f"\n✅ Documents correctement récupérés: {correct_retrievals}/{total_samples}")
        print(f"\n🎯 Accuracy: {accuracy:.2%}")
        print(f"🎯 Precision: {precision:.2%}")
        print(f"🎯 Recall: {recall:.2%}")
        print(f"🎯 F1-Score: {f1:.2%}")
        print(f"⚡ Temps de réponse moyen: {avg_response_time:.3f}s")
        print("="*60 + "\n")
        
        return metrics
    
    def get_statistics(self) -> Dict:
        """Retourne les statistiques du système"""
        categories = {}
        for infraction in self.dataset:
            cat = infraction['categorie']
            categories[cat] = categories.get(cat, 0) + 1
        
        return {
            'total_infractions': len(self.dataset),
            'train_size': len(self.train_data),
            'test_size': len(self.test_data),
            'categories': categories,
            'num_categories': len(categories)
        }

# =====================================================================
# INTERFACE STREAMLIT
# =====================================================================

# Configuration de la page
st.set_page_config(
    page_title="Chatbot Juridique Tunisien",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    font-weight: bold;
    color: #1E3A8A;
    text-align: center;
    padding: 1rem;
}
.info-box {
    background-color: #EFF6FF;
    border-left: 4px solid #3B82F6;
    padding: 1.5rem;
    border-radius: 8px;
    margin: 1rem 0;
}
.warning-box {
    background-color: #FEF3C7;
    border-left: 4px solid #F59E0B;
    padding: 1.5rem;
    border-radius: 8px;
    margin: 1rem 0;
}
.success-box {
    background-color: #D1FAE5;
    border-left: 4px solid #10B981;
    padding: 1.5rem;
    border-radius: 8px;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">⚖️ Chatbot Juridique Tunisien</div>', unsafe_allow_html=True)
st.markdown("### 🤖 Assistant IA - Llama 3.2 & RAG")

# ⚠️ IMPORTANT: Changez le nom de votre fichier dataset ici ⚠️
DATASET_FILE = 'dataset_sanctions_tunisie.json'  # 👈 MODIFIEZ ICI

# Vérifier si le fichier existe
if not os.path.exists(DATASET_FILE):
    st.error(f"""
    ❌ **Fichier dataset introuvable**: `{DATASET_FILE}`
    
    **Solutions:**
    1. Créez un fichier `{DATASET_FILE}` dans le dossier actuel
    2. Ou modifiez la variable `DATASET_FILE` ligne 349 avec le bon nom
    
    **Chemin actuel:** `{os.getcwd()}`
    """)
    st.stop()

# Initialiser le système RAG
@st.cache_resource
def init_rag_system():
    return JuridicalRAGSystem(DATASET_FILE)

with st.spinner("⚙️ Initialisation du système RAG..."):
    try:
        rag_system = init_rag_system()
    except Exception as e:
        st.error(f"❌ Erreur d'initialisation: {str(e)}")
        st.stop()

# Sidebar
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/c/ce/Flag_of_Tunisia.svg/1200px-Flag_of_Tunisia.svg.png", width=150)
    st.title("📊 Informations")
    
    stats = rag_system.get_statistics()
    
    st.metric("📚 Total Infractions", stats['total_infractions'])
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("🎓 Train", f"{stats['train_size']}")
    with col2:
        st.metric("🧪 Test", f"{stats['test_size']}")
    
    st.metric("🏷️ Catégories", stats['num_categories'])
    
    st.divider()
    
    st.subheader("🤖 Modèles IA")
    st.info("**LLM:** llama3.2\n\n**Embed:** nomic-embed-text")
    
    st.divider()
    
    # Bouton d'évaluation
    if st.button("📊 Évaluer", type="primary"):
        with st.spinner("⚙️ Évaluation en cours..."):
            metrics = rag_system.evaluate_system()
            st.session_state['metrics'] = metrics
            st.success("✅ Terminé!")
    
    # Afficher métriques
    if 'metrics' in st.session_state:
        st.divider()
        st.subheader("📈 Performance")
        metrics = st.session_state['metrics']
        
        st.metric("Accuracy", f"{metrics.accuracy:.1%}")
        st.metric("F1-Score", f"{metrics.f1_score:.1%}")
        st.metric("Temps", f"{metrics.avg_response_time:.3f}s")

# Main - Chat
st.markdown("### 💬 Posez votre question juridique")

with st.expander("💡 Exemples"):
    st.markdown("""
    - Quelles sanctions pour le piratage informatique ?
    - Que risque-t-on pour les fausses infos sur Facebook ?
    - Comment la loi punit le cyberharcèlement ?
    """)

user_question = st.text_area(
    "Votre question:",
    height=120,
    placeholder="Ex: Que dit la loi sur le phishing en Tunisie ?"
)

col1, col2 = st.columns([3, 1])
with col1:
    ask_button = st.button("🔍 Demander", type="primary")
with col2:
    clear_button = st.button("🗑️ Effacer")

if clear_button:
    st.rerun()

if ask_button and user_question:
    with st.spinner("🤔 Analyse..."):
        result = rag_system.query(user_question)
    
    st.markdown("### 📝 Réponse")
    st.markdown(f"""
    <div class="info-box">
        {result["response"]}
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="warning-box">
        ⚠️ <b>Info uniquement.</b> Consultez un avocat pour des conseils personnalisés.
    </div>
    """, unsafe_allow_html=True)
    
    with st.expander("📚 Sources"):
        for i, doc in enumerate(result['relevant_docs']):
            relevance = (1 - doc['distance']) * 100 if doc['distance'] else 100
            st.markdown(f"**Source {i+1}** - {relevance:.1f}%")
            st.code(doc['document'][:300] + "...", language="text")
    
    st.caption(f"⚡ {result['response_time']:.2f}s")