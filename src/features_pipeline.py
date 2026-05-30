import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

# Завантаження чистих даних
df = pd.read_csv('../data/processed.csv')

print("=== ЕТАП 4: КЛАСТЕРИЗАЦІЯ (K-Means) ===")
# 1. Підготовка фіч для кластеризації (без тривалості, як радить підказка)
cluster_features = ['danceability', 'energy', 'loudness', 'speechiness',
                    'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']
X_cluster = df[cluster_features]

# Скейлинг
scaler_cluster = StandardScaler()
X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)

# 2. K-Means Кластеризація (використовуємо k=10 як базовий варіант)
n_clusters = 10
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_cluster_scaled)
print(f"Треки успішно розбито на {n_clusters} кластерів.")

# 3. Збереження моделей для кластеризації
os.makedirs('../models/clustering', exist_ok=True)
joblib.dump(kmeans, '../models/clustering/kmeans_model.pkl')
joblib.dump(scaler_cluster, '../models/clustering/scaler.pkl')
# Зберігаємо оновлений датасет з колонкою 'cluster'
df.to_csv('../data/processed_with_clusters.csv', index=False)


print("\n=== ЕТАП 5: NLP-АНАЛІЗ (TF-IDF + SVD) ===")
# 1. Об'єднання текстових полів у єдиний "документ" для кожного треку
# Замінюємо NaN на пусті рядки, щоб уникнути помилок
df['text_data'] = df['track_name'].fillna('') + " " + df['artists'].fillna('') + " " + df['album_name'].fillna('')

# 2. Очищення тексту (до нижнього регістру)
df['text_data'] = df['text_data'].str.lower()

# 3. Векторизація TF-IDF (як у завданні)
print("Векторизація тексту...")
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=5, stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['text_data'])

# 4. Зниження розмірності до 50 вимірів (Dense Text Embeddings)
print("Зниження розмірності (SVD)...")
svd = TruncatedSVD(n_components=50, random_state=42)
text_embeddings = svd.fit_transform(tfidf_matrix)

# 5. Збереження текстових ембедингів та моделей
os.makedirs('../models/nlp', exist_ok=True)
np.save('../data/text_embeddings.npy', text_embeddings)
joblib.dump(tfidf, '../models/nlp/tfidf_vectorizer.pkl')
joblib.dump(svd, '../models/nlp/svd_model.pkl')

print("\nТекстові ембединги успішно згенеровано та збережено у 'data/text_embeddings.npy'!")