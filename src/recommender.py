import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist
from recommender_models import ContentBasedRecommender, ClusterBasedRecommender, HybridRecommender

# 1. Завантаження даних та ембедингів
df = pd.read_csv('../data/processed_with_clusters.csv')
audio_features = ['danceability', 'energy', 'loudness', 'speechiness',
                  'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']

audio_embeddings = np.load('../data/audio_embeddings.npy')
text_embeddings = np.load('../data/text_embeddings.npy')

# 2. Ініціалізація рекомендаційних систем
print("Ініціалізація систем (це може зайняти кілька секунд)...")
cb_rec = ContentBasedRecommender(df, audio_features)
cluster_rec = ClusterBasedRecommender(df)
hybrid_rec = HybridRecommender(df, audio_embeddings, text_embeddings)

# 3. Функції для обчислення метрик якості
def calculate_diversity(recommended_indices, feature_matrix):
    # Середня попарна відстань (cosine) між рекомендованими треками
    if len(recommended_indices) < 2: return 0
    recs_features = feature_matrix[recommended_indices]
    distances = pdist(recs_features, metric='cosine')
    return np.mean(distances)

def calculate_novelty(recommended_df):
    # Наскільки рідкісні треки. Висока Novelty = низька популярність.
    # Беремо (100 - popularity), щоб вище значення означало кращу "рідкісність"
    return (100 - recommended_df['popularity']).mean()

# 4. Оцінка на 100 випадкових треках
np.random.seed(42)
test_indices = np.random.choice(df.index, size=100, replace=False)

metrics = {
    'Content-Based': {'Diversity': [], 'Novelty': []},
    'Cluster-Based': {'Diversity': [], 'Novelty': []},
    'Hybrid': {'Diversity': [], 'Novelty': []}
}

feature_matrix_for_div = df[audio_features].values

print("\n=== ОЦІНКА ЯКОСТІ РЕКОМЕНДАЦІЙ ===")
for idx in test_indices:
    recs_cb = cb_rec.recommend(idx, n_recs=5)
    recs_cl = cluster_rec.recommend(idx, n_recs=5)
    recs_hy = hybrid_rec.recommend(idx, n_recs=5)

    metrics['Content-Based']['Diversity'].append(calculate_diversity(recs_cb.index, feature_matrix_for_div))
    metrics['Content-Based']['Novelty'].append(calculate_novelty(recs_cb))

    metrics['Cluster-Based']['Diversity'].append(calculate_diversity(recs_cl.index, feature_matrix_for_div))
    metrics['Cluster-Based']['Novelty'].append(calculate_novelty(recs_cl))

    metrics['Hybrid']['Diversity'].append(calculate_diversity(recs_hy.index, feature_matrix_for_div))
    metrics['Hybrid']['Novelty'].append(calculate_novelty(recs_hy))

# 5. Вивід середніх результатів
for model_name, model_metrics in metrics.items():
    avg_div = np.mean(model_metrics['Diversity'])
    avg_nov = np.mean(model_metrics['Novelty'])
    print(f"--- {model_name} ---")
    print(f"Diversity (різноманітність): {avg_div:.4f}")
    print(f"Novelty (рідкісність): {avg_nov:.2f} (з 100)\n")