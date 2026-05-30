import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Input, Dense, BatchNormalization, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Фіксуємо random seed для відтворюваності [cite: 114]
tf.random.set_seed(42)
np.random.seed(42)

# 1. Завантаження та скейлинг даних [cite: 113]
df = pd.read_csv('../data/processed.csv')
features = ['danceability', 'energy', 'loudness', 'speechiness',
            'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms']
X = df[features].values
y = df['popularity'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_full_scaled = scaler.transform(X) # Для генерації ембедингів усіх треків

os.makedirs('../models/neural_net', exist_ok=True)

print("=== ЗАВДАННЯ А: MLP-РЕГРЕСОР ===")
# Архітектура MLP (мінімум 3 dense-шари) [cite: 93]
mlp_model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    BatchNormalization(), # [cite: 94]
    Dropout(0.3),         # [cite: 94]
    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1, activation='linear')
])

mlp_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
mlp_model.summary() # [cite: 96]

# EarlyStopping [cite: 95]
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Тренування [cite: 97]
history = mlp_model.fit(
    X_train_scaled, y_train,
    validation_data=(X_test_scaled, y_test),
    epochs=100, batch_size=256,
    callbacks=[early_stop], verbose=1
)

# Графік Loss
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Train Loss (MSE)')
plt.plot(history.history['val_loss'], label='Val Loss (MSE)')
plt.title("MLP Regressor: Loss Curve")
plt.legend()
plt.show() # [cite: 97]

mlp_model.save('../models/neural_net/mlp_regressor.keras') # [cite: 116]


print("\n=== ЗАВДАННЯ Б: AUTOENCODER ДЛЯ EMBEDDINGS ===")
# Архітектура: 10 -> 32 -> 16 -> 8 -> 16 -> 32 -> 10 [cite: 100]
input_layer = Input(shape=(10,))
encoded = Dense(32, activation='relu')(input_layer)
encoded = Dense(16, activation='relu')(encoded)
bottleneck = Dense(8, activation='relu', name='embedding')(encoded) # Наш embedding [cite: 100]

decoded = Dense(16, activation='relu')(bottleneck)
decoded = Dense(32, activation='relu')(decoded)
output_layer = Dense(10, activation='linear')(decoded)

autoencoder = Model(inputs=input_layer, outputs=output_layer)
autoencoder.compile(optimizer='adam', loss='mse') # Loss MSE [cite: 101]

# Тренування автоенкодера
early_stop_ae = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
autoencoder.fit(
    X_train_scaled, X_train_scaled, # Вхід і вихід - ті самі дані [cite: 101]
    validation_data=(X_test_scaled, X_test_scaled),
    epochs=50, batch_size=256,
    callbacks=[early_stop_ae], verbose=1
)

# Збереження окремого енкодера [cite: 102]
encoder = Model(inputs=autoencoder.input, outputs=autoencoder.get_layer('embedding').output)
encoder.save('../models/neural_net/encoder.keras')

# Генерація embeddings для всіх треків [cite: 103]
embeddings = encoder.predict(X_full_scaled)
np.save('../data/audio_embeddings.npy', embeddings)
print("\nEmbeddings успішно згенеровано та збережено у 'data/audio_embeddings.npy'!")