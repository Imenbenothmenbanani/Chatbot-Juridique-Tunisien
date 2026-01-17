import streamlit as st
import pandas as pd
import numpy as np
import pickle
import ollama
import os
import time
import torch
import plotly.graph_objects as go
from sklearn.metrics.pairwise import cosine_similarity

from nlp_utils import TextPreprocessor

# --- 1. CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="Avocat IA Tunisien",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. CSS PERSONNALISÉ (DESIGN) ---
st.markdown("""
<style>
    .main-header {
        font-family: 'Arial', sans-serif;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 30px;
    }
    .chat-row {
        display: flex;
        margin-bottom: 15px;
    }
    .source-box {
        background-color: #F3F4F6;
        border-left: 4px solid #3B82F6;
        padding: 10px;
        margin-top: 5px;
        border-radius: 4px;
        font-size: 0.9em;
    }
    .stat-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    /* Cacher le menu hamburger par défaut */
    #MainMenu {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --- 3. CHARGEMENT DU MODÈLE (BACKEND) ---
@st.cache_resource
def load_engine():
    """Charge le meilleur modèle entraîné (TF-IDF, CamemBERT ou Nomic)"""
    if not os.path.exists("best_model.pkl"):
        return None
    
    with open("best_model.pkl", "rb") as f:
        data = pickle.load(f)
    
    # Si c'est CamemBERT, on doit recharger le moteur PyTorch
    if data['model_name'] == "CamemBERT":
        try:
            data['tokenizer'] = CamembertTokenizer.from_pretrained('camembert-base')
            data['engine'] = CamembertModel.from_pretrained('camembert-base')
        except Exception as e:
            st.error(f"Erreur chargement CamemBERT: {e}")
            return None
            
    return data

# Initialisation
engine = load_engine()
preprocessor = TextPreprocessor()

# --- 4. FONCTION DE RECHERCHE (RAG RETRIEVAL) ---
def search_documents(query, top_k=3):
    if not engine: return []
    
    # Nettoyage (Identique à l'entraînement)
    q_clean = preprocessor.clean(query)
    name = engine['model_name']
    
    try:
        if name == "TF-IDF":
            q_vec = engine['model_obj'].transform([q_clean])
            sims = cosine_similarity(q_vec, engine['doc_embeddings'])[0]
            
        elif name == "Nomic-Ollama":
            # Appel à Ollama pour vectoriser la question
            r = ollama.embeddings(model='nomic-embed-text', prompt=q_clean)
            q_vec = np.array(r['embedding']).reshape(1, -1)
            sims = cosine_similarity(q_vec, engine['doc_embeddings'])[0]
            
        elif name == "CamemBERT":
            inp = engine['tokenizer'](q_clean, return_tensors='pt', padding=True, truncation=True)
            with torch.no_grad():
                out = engine['engine'](**inp)
            q_vec = out.last_hidden_state.mean(dim=1).numpy()
            sims = cosine_similarity(q_vec, engine['doc_embeddings'])[0]
            
        else: # MiniLM (Par défaut)
            q_vec = engine['model_obj'].encode([q_clean])
            sims = cosine_similarity(q_vec.reshape(1, -1), engine['doc_embeddings'])[0]

        # Récupération des meilleurs indices
        top_idx = np.argsort(sims)[-top_k:][::-1]
        results = []
        
        for idx in top_idx:
            # Filtre de pertinence (Seuil minimum)
            if sims[idx] > 0.15:
                # On récupère l'ID du document
                target_id = engine['doc_ids'][idx]
                
                # On cherche les infos complètes dans raw_data
                # Note: raw_data peut contenir des doublons (augmentation), on prend le premier match
                found_item = next((item for item in engine['raw_data'] 
                                   if str(item['id']).split('_aug_')[0] == target_id), None)
                
                if found_item:
                    results.append({'inf': found_item, 'score': sims[idx]})
                    
        return results

    except Exception as e:
        st.error(f"Erreur recherche : {str(e)}")
        return []

# --- 5. FONCTION DE GÉNÉRATION (LLAMA 3.2 STREAMING) ---
def stream_answer(query, context):
    """Génère la réponse mot par mot"""
    
    # Construction du contexte juridique
    context_str = ""
    for r in context:
        inf = r['inf']
        context_str += f"""
        --- DOCUMENT ---
        INFRACTION : {inf.get('infraction', 'Non spécifié')}
        ARTICLE : {inf.get('article', 'Non spécifié')}
        DESCRIPTION : {inf.get('description', '')}
        SANCTION PRISON : {inf.get('sanction_prison', '')}
        SANCTION AMENDE : {inf.get('sanction_amende', '')}
        """
    
    prompt = f"""Tu es un avocat expert en droit pénal tunisien.
    
    CONTEXTE JURIDIQUE :
    {context_str}
    
    QUESTION CLIENT : 
    "{query}"
    
    INSTRUCTIONS :
    1. Base-toi UNIQUEMENT sur le contexte fourni.
    2. Cite toujours l'article de loi précis.
    3. Structure la réponse :
       ### 🏛️ Analyse Juridique
       ### ⚖️ Sanctions (Prison & Amende)
       ### 💡 Conseils Pratiques
    
    Si le contexte ne contient pas la réponse, dis-le clairement.
    """
    
    try:
        stream = ollama.chat(
            model='llama3.2', 
            messages=[{'role': 'user', 'content': prompt}],
            options={'temperature': 0.3}, # Faible température = plus factuel
            stream=True
        )
        
        for chunk in stream:
            content = chunk['message']['content']
            if content:
                yield content

    except Exception as e:
        yield f"⚠️ Erreur de connexion avec Ollama : {e}"

# --- 6. INTERFACE UTILISATEUR ---

# Menu latéral
st.sidebar.title("Navigation")
page = st.sidebar.radio("Aller vers :", ["💬 Chatbot Juridique", "📊 Performance IA"])

# =========================================================
# PAGE 1 : CHATBOT
# =========================================================
if page == "💬 Chatbot Juridique":
    st.markdown('<h1 class="main-header">⚖️ Assistant Juridique Tunisien</h1>', unsafe_allow_html=True)
    
    if not engine:
        st.warning("⚠️ Aucun modèle détecté.")
        st.info("Veuillez d'abord exécuter le script d'entraînement : `python train_and_benchmark.py`")
        st.stop()

    # --- SIDEBAR (Catégories) ---
    with st.sidebar:
        st.markdown("### 🤖 Moteur Actif")
        st.success(f"**{engine['model_name']}**")
        st.caption("Sélectionné automatiquement pour ses performances.")
        
        st.markdown("### 📚 Exemples Rapides")
        
        # Extraction dynamique des catégories pour le menu
        cats = sorted(list(set([d.get('categorie', 'Autre').split(' - ')[0] for d in engine['raw_data']])))
        selected_cat = st.selectbox("Thème :", ["-- Choisir --"] + cats)
        
        if "input_text" not in st.session_state:
            st.session_state.input_text = ""

        if selected_cat != "-- Choisir --":
            # Trouver un exemple pour cette catégorie
            example_inf = next((i for i in engine['raw_data'] if selected_cat in i.get('categorie', '')), None)
            if example_inf:
                ex_q = f"Quelles sanctions pour {example_inf['infraction'].lower()} ?"
                if st.button("👉 Essayer cet exemple"):
                    st.session_state.input_text = ex_q

    # --- ZONE DE CHAT ---
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Afficher l'historique
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Zone de saisie (priorité au bouton, sinon champ texte)
    user_query = st.chat_input("Posez votre question juridique ici...")
    
    if st.session_state.input_text:
        query = st.session_state.input_text
        st.session_state.input_text = "" # Reset
    else:
        query = user_query

    # TRAITEMENT
    if query:
        # 1. Afficher User
        st.chat_message("user").markdown(query)
        st.session_state.messages.append({"role": "user", "content": query})
        
        # 2. Recherche & Réponse
        with st.chat_message("assistant"):
            # Recherche des documents
            with st.spinner("Analyse des textes de loi..."):
                results = search_documents(query)
            
            if results:
                # Streaming de la réponse Llama
                full_response = st.write_stream(stream_answer(query, results))
                
                # Affichage des sources (Transparence)
                with st.expander("📄 Voir les textes de loi utilisés"):
                    for r in results:
                        st.markdown(f"""
                        <div class="source-box">
                            <b>{r['inf'].get('infraction')}</b><br>
                            Ref: {r['inf'].get('article')} | Pertinence: {r['score']:.2f}
                        </div>
                        """, unsafe_allow_html=True)
            else:
                full_response = "Je n'ai pas trouvé d'information précise dans ma base de données actuelle pour répondre à cette question."
                st.markdown(full_response)
        
        # 3. Sauvegarder dans l'historique
        st.session_state.messages.append({"role": "assistant", "content": full_response})

# =========================================================
# PAGE 2 : STATISTIQUES
# =========================================================
elif page == "📊 Performance IA":
    st.markdown('<h1 class="main-header">📊 Benchmark des Modèles</h1>', unsafe_allow_html=True)
    
    if os.path.exists("benchmark_results.csv"):
        df = pd.read_csv("benchmark_results.csv")
        
        # Le meilleur modèle est celui avec le plus haut score final
        best_model = df.loc[df['score_final'].idxmax()]
        
        # KPIs
        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="stat-card"><h3>🏆 Champion</h3><h2>{best_model["name"]}</h2></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="stat-card"><h3>🎯 Précision Test</h3><h2>{best_model["accuracy"]:.1%}</h2></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="stat-card"><h3>📉 Score Régularisé</h3><h2>{best_model["score_final"]:.1%}</h2></div>', unsafe_allow_html=True)
        
        st.write("---")
        
        # Graphique Comparatif
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name='Train Accuracy', x=df['name'], y=df['train_acc'], 
            marker_color='#93C5FD', text=df['train_acc'].apply(lambda x: f"{x:.1%}")
        ))
        fig.add_trace(go.Bar(
            name='Test Accuracy (Réel)', x=df['name'], y=df['accuracy'], 
            marker_color='#10B981', text=df['accuracy'].apply(lambda x: f"{x:.1%}")
        ))
        
        fig.update_layout(
            title="Comparaison Apprentissage (Train) vs Généralisation (Test)",
            barmode='group',
            height=500,
            yaxis_title="Précision"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("### 📋 Données détaillées")
        st.dataframe(df.style.highlight_max(axis=0, color='#d1fae5'), use_container_width=True)
        
    else:
        st.info("Aucune donnée de benchmark disponible. Veuillez lancer `python train_and_benchmark.py`.")