import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

class ContentBasedRecommender:
    def __init__(self, df, audio_features):
        self.df = df
        self.audio_features = audio_features
        # Шукаємо сусідів за cosine similarity
        self.nn = NearestNeighbors(n_neighbors=6, metric='cosine', n_jobs=-1)
        # ДОДАНО .values, щоб sklearn не сипав попередженнями про назви колонок
        self.nn.fit(self.df[self.audio_features].values)

    def recommend(self, track_index, n_recs=5):
        features = self.df.iloc[track_index][self.audio_features].values.reshape(1, -1)
        distances, indices = self.nn.kneighbors(features, n_neighbors=n_recs+1)
        rec_indices = indices[0][1:] # Виключаємо сам запитуваний трек
        return self.df.iloc[rec_indices]

class ClusterBasedRecommender:
    def __init__(self, df):
        self.df = df

    def recommend(self, track_index, n_recs=5):
        target_cluster = self.df.iloc[track_index]['cluster']
        same_cluster = self.df[self.df['cluster'] == target_cluster]
        other_clusters = self.df[self.df['cluster'] != target_cluster]

        # Discovery mode: 70% з того ж кластера, 30% з іншого
        n_same = int(n_recs * 0.7)
        n_other = n_recs - n_same

        # Виключаємо сам трек із вибірки
        same_cluster = same_cluster.drop(track_index, errors='ignore')

        recs_same = same_cluster.sample(n=min(n_same, len(same_cluster)), random_state=np.random.RandomState())
        recs_other = other_clusters.sample(n=min(n_other, len(other_clusters)), random_state=np.random.RandomState())

        return pd.concat([recs_same, recs_other])

class HybridRecommender:
    def __init__(self, df, audio_embeddings, text_embeddings):
        self.df = df
        # L2-нормалізація обох наборів, щоб жоден не домінував
        audio_norm = normalize(audio_embeddings, norm='l2')
        text_norm = normalize(text_embeddings, norm='l2')

        # Зважена конкатенація: 70% audio + 30% text
        self.hybrid_embeddings = np.hstack([audio_norm * 0.7, text_norm * 0.3])
        self.nn = NearestNeighbors(n_neighbors=6, metric='cosine', n_jobs=-1)
        self.nn.fit(self.hybrid_embeddings)

    def recommend(self, track_index, n_recs=5):
        target_emb = self.hybrid_embeddings[track_index].reshape(1, -1)
        distances, indices = self.nn.kneighbors(target_emb, n_neighbors=n_recs+1)
        rec_indices = indices[0][1:] # Виключаємо сам трек
        return self.df.iloc[rec_indices]