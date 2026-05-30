import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Завантажуємо вже очищені дані
df = pd.read_csv('../data/processed.csv')

# 1. Описова статистика аудіо-фіч
audio_features = ['danceability', 'energy', 'loudness', 'speechiness',
                  'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']

print("Описова статистика аудіо-фіч:\n")
print(df[audio_features].describe())

# Налаштування стилю для графіків
sns.set_theme(style="whitegrid")

# Візуалізація 1: Кореляційна матриця
plt.figure(figsize=(10, 8))
# Рахуємо кореляцію між аудіо-фічами та популярністю
correlation_matrix = df[audio_features + ['popularity']].corr()
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
plt.title("Кореляційна матриця: Як фічі пов'язані між собою та з популярністю", pad=20)
plt.tight_layout()
plt.show()

# Візуалізація 2: "Карта настроїв" (Валентність vs Енергія)
plt.figure(figsize=(10, 6))
# Беремо вибірку з 5000 треків, щоб графік не перетворився на суцільну пляму
sample_df = df.sample(n=5000, random_state=42)
sns.scatterplot(data=sample_df, x='valence', y='energy', alpha=0.5, hue='popularity', palette='viridis')
plt.title("Карта настроїв: Валентність (Позитив) vs Енергія", pad=20)
plt.xlabel("Валентність (від сумного до веселого)")
plt.ylabel("Енергія (від спокійного до драйвового)")
plt.tight_layout()
plt.show()

# Візуалізація 3: Розподіл популярності (гістограма)
plt.figure(figsize=(10, 6))
sns.histplot(df['popularity'], bins=50, kde=True, color='purple')
plt.title("Розподіл популярності треків: Більшість треків мають середню популярність", pad=20)
plt.xlabel("Популярність")
plt.ylabel("Кількість треків")
plt.tight_layout()
plt.show()

# Візуалізація 4: Топ-10 жанрів за середньою популярністю
plt.figure(figsize=(12, 6))
# Групуємо по жанрах і рахуємо середню популярність
top_genres = df.groupby('track_genre')['popularity'].mean().sort_values(ascending=False).head(10)
sns.barplot(x=top_genres.values, y=top_genres.index, hue=top_genres.index, palette='magma', legend=False)
plt.title("Топ-10 жанрів за середньою популярністю: Поп-музика домінує", pad=20)
plt.xlabel("Середня популярність")
plt.ylabel("Жанр")
plt.tight_layout()
plt.show()

# Візуалізація 5: Порівняння 'danceability' (танцювальності) між топ-5 жанрами
plt.figure(figsize=(12, 6))
top_5_genres = top_genres.head(5).index
df_top_5 = df[df['track_genre'].isin(top_5_genres)]
sns.boxplot(data=df_top_5, x='track_genre', y='danceability', hue='track_genre', palette='Set2', legend=False)
plt.title("Порівняння танцювальності у топ-5 жанрах", pad=20)
plt.xlabel("Жанр")
plt.ylabel("Танцювальність (danceability)")
plt.tight_layout()
plt.show()

# Візуалізація 6: Розподіл акустичності (acousticness)
plt.figure(figsize=(10, 6))
sns.histplot(df['acousticness'], bins=50, kde=True, color='green')
plt.title("Розподіл акустичності: Більшість треків у датасеті є електронними (низька акустичність)", pad=20)
plt.xlabel("Акустичність")
plt.ylabel("Кількість треків")
plt.tight_layout()
plt.show()