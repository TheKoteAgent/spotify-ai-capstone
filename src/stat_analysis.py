import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest

df = pd.read_csv('../data/processed.csv')

print("--- 1. ПЕРЕВІРКА СТАТИСТИЧНИХ ГІПОТЕЗ ---\n")

# Гіпотеза 1: Чи пов'язана енергійність треку з його гучністю?
# H0: Кореляції між energy та loudness немає.
# H1: Існує значуща кореляція.
corr1, p_value1 = stats.pearsonr(df['energy'], df['loudness'])
print(f"Гіпотеза 1 (Pearson): Кореляція energy та loudness = {corr1:.3f}, p-value = {p_value1}")

# Гіпотеза 2: Чи відрізняється танцювальність у популярних (popularity > 50) та непопулярних треків?
# H0: Середня танцювальність однакова.
# H1: Середня танцювальність відрізняється.
pop_dance = df[df['popularity'] > 50]['danceability']
unpop_dance = df[df['popularity'] <= 50]['danceability']
t_stat, p_value2 = stats.ttest_ind(pop_dance, unpop_dance, equal_var=False)
print(f"Гіпотеза 2 (T-test): T-statistic = {t_stat:.3f}, p-value = {p_value2}")

# Гіпотеза 3: Чи правда, що чим більш акустичний трек, тим менше в ньому енергії?
# H0: Кореляції між acousticness та energy немає.
# H1: Існує негативна кореляція.
corr3, p_value3 = stats.pearsonr(df['acousticness'], df['energy'])
print(f"Гіпотеза 3 (Pearson): Кореляція acousticness та energy = {corr3:.3f}, p-value = {p_value3}\n")


print("--- 2. ПОШУК АНОМАЛІЙ (Isolation Forest) ---")
# Беремо для аналізу лише числові аудіо-фічі
features_for_anomaly = ['danceability', 'energy', 'loudness', 'speechiness',
                        'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']

# Налаштовуємо модель відсікати 1% найбільш "дивних" треків
iso_forest = IsolationForest(contamination=0.01, random_state=42)
df['anomaly'] = iso_forest.fit_predict(df[features_for_anomaly])

# Isolation Forest повертає -1 для аномалій і 1 для нормальних даних
anomalies_count = len(df[df['anomaly'] == -1])
print(f"Знайдено та видалено аномальних треків: {anomalies_count} (1% від датасету)")

# Залишаємо тільки нормальні треки і видаляємо службову колонку 'anomaly'
df_clean = df[df['anomaly'] == 1].drop(columns=['anomaly'])

# Зберігаємо фінальний ідеальний датасет поверх старого
df_clean.to_csv('../data/processed.csv', index=False)
print("Фінальний чистий датасет збережено у 'data/processed.csv'!")