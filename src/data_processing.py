import pandas as pd

# 1. Завантаження датасету
# Переконайся, що файл датасету лежить у папці data/
# Якщо назва файлу інша, просто заміни 'dataset.csv'
df = pd.read_csv('../data/dataset.csv')
print(f"Початковий розмір: {df.shape}")

# 2. Перевірка та обробка пропусків [cite: 29]
print("\nПропуски по колонках:")
print(df.isnull().sum())
df = df.dropna() # Видаляємо рядки з порожніми значеннями

# 3. Видалення дублікатів [cite: 30]
# У Spotify датасеті один трек може бути в різних плейлистах/жанрах.
# Краще видаляти дублікати за унікальним ідентифікатором треку.
if 'track_id' in df.columns:
    df = df.drop_duplicates(subset=['track_id'])
else:
    df = df.drop_duplicates()
print(f"Розмір після видалення дублікатів: {df.shape}")

# 4. Фільтрація аномалій: тривалість треку
# У датасеті тривалість зазвичай у мілісекундах (duration_ms).
# 30 секунд = 30,000 мс | 15 хвилин = 900,000 мс
if 'duration_ms' in df.columns:
    df = df[(df['duration_ms'] >= 30000) & (df['duration_ms'] <= 900000)]
    print(f"Розмір після фільтрації за тривалістю: {df.shape}")

# 5. Обробка popularity = 0 [cite: 32]
# Часто це означає, що трек недоступний у регіоні.
# Давай їх відфільтруємо, щоб вони не псували нам майбутню модель.
if 'popularity' in df.columns:
    df = df[df['popularity'] > 0]
    print(f"Фінальний розмір після очищення (без popularity=0): {df.shape}")

# 6. Збереження очищеного датасету для наступних кроків [cite: 47]
df.to_csv('../data/processed.csv', index=False)
print("\nДані успішно очищено та збережено у data/processed.csv!")