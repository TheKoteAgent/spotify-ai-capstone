import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

# Додаємо папку src до шляху, щоб імпортувати наші класи
sys.path.append(os.path.abspath('src'))
from recommender_models import ContentBasedRecommender, ClusterBasedRecommender, HybridRecommender

# Налаштування сторінки
st.set_page_config(page_title="Spotify AI Recommender", layout="wide")
st.title("🎵 Spotify AI: Музична Система Рекомендацій")


# Завантаження даних (кешуємо, щоб не вантажити щоразу)
@st.cache_data
def load_data():
    df = pd.read_csv('data/processed_with_clusters.csv')
    audio_embeddings = np.load('data/audio_embeddings.npy')
    text_embeddings = np.load('data/text_embeddings.npy')
    return df, audio_embeddings, text_embeddings


df, audio_embeddings, text_embeddings = load_data()
audio_features = ['danceability', 'energy', 'loudness', 'speechiness',
                  'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']


# Завантаження моделей
@st.cache_resource
def load_models():
    cb_rec = ContentBasedRecommender(df, audio_features)
    cluster_rec = ClusterBasedRecommender(df)
    hybrid_rec = HybridRecommender(df, audio_embeddings, text_embeddings)
    return cb_rec, cluster_rec, hybrid_rec


cb_rec, cluster_rec, hybrid_rec = load_models()

# --- ІНТЕРФЕЙС ---
st.subheader("Оберіть трек для пошуку рекомендацій")

# Створюємо зручний список для пошуку: "Назва треку - Артист"
# Беремо підвибірку (наприклад, перші 10000 треків), щоб інтерфейс не зависав
track_list = df['track_name'].astype(str) + " — " + df['artists'].astype(str)
selected_track_str = st.selectbox("Почніть вводити назву:", track_list.head(10000))

if st.button("Знайти схожі треки", type="primary"):
    # Знаходимо індекс обраного треку
    track_index = track_list[track_list == selected_track_str].index[0]

    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.header("🎧 Content-Based")
        st.caption("Клони за звучанням (Cosine Similarity)")
        recs = cb_rec.recommend(track_index, n_recs=5)
        for _, row in recs.iterrows():
            st.success(f"**{row['track_name']}**\n\n🎤 {row['artists']}")

    with col2:
        st.header("🗂️ Cluster-Based")
        st.caption("Пошук по кластерах (+30% discovery)")
        recs = cluster_rec.recommend(track_index, n_recs=5)
        for _, row in recs.iterrows():
            st.info(f"**{row['track_name']}**\n\n🎤 {row['artists']}")

    with col3:
        st.header("🤖 Hybrid AI")
        st.caption("Аудіо + Текст (Autoencoder & NLP)")
        recs = hybrid_rec.recommend(track_index, n_recs=5)
        for _, row in recs.iterrows():
            st.warning(f"**{row['track_name']}**\n\n🎤 {row['artists']}")