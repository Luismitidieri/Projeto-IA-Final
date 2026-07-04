"""
=======================================================
 MODELO 1 - CNN DO ZERO (BASELINE)
 Projeto: Classificação de E-Waste com CNNs
 ODS 12 - Consumo e Produção Responsáveis
=======================================================
 Como rodar:
   pip install tensorflow scikit-learn matplotlib seaborn
   python modelo1_cnn_baseline.py
=======================================================
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ============================================================
#  ALTERE AQUI: caminho para a pasta "data" do dataset
#  Exemplo Mac: '/Users/SeuNome/Downloads/data'
#  Exemplo Windows: r'C:\Users\SeuNome\Downloads\data'
# ============================================================
DATA_PATH = '/Users/luisfelipesalgadomitidieri/Downloads/data'   # <-- altere aqui

TRAIN_PATH = os.path.join(DATA_PATH, 'train')
VAL_PATH   = os.path.join(DATA_PATH, 'val')
TEST_PATH  = os.path.join(DATA_PATH, 'test')

IMG_SIZE      = (224, 224)
BATCH_SIZE    = 32
EPOCHS        = 20
LEARNING_RATE = 0.001
NUM_CLASSES   = 18
SEED          = 42

CLASS_NAMES = sorted(os.listdir(TRAIN_PATH))
print(f"Classes encontradas ({len(CLASS_NAMES)}): {CLASS_NAMES}")

# -----------------------------------------------------------
# 1. PRÉ-PROCESSAMENTO
# -----------------------------------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.15
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    seed=SEED
)

val_gen = val_datagen.flow_from_directory(
    VAL_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_gen = val_datagen.flow_from_directory(
    TEST_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print(f"\nTreino:    {train_gen.samples} imagens")
print(f"Validação: {val_gen.samples} imagens")
print(f"Teste:     {test_gen.samples} imagens")

# -----------------------------------------------------------
# 2. ARQUITETURA DA CNN
# -----------------------------------------------------------
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', padding='same',
                  input_shape=(*IMG_SIZE, 3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(256, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.GlobalAveragePooling2D(),

    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(NUM_CLASSES, activation='softmax')
], name='CNN_Baseline')

model.summary()

# -----------------------------------------------------------
# 3. COMPILAÇÃO E TREINO
# -----------------------------------------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=5,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                      patience=3, verbose=1)
]

print("\nIniciando treinamento da CNN Baseline...")
inicio = time.time()

history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=callbacks,
    verbose=1
)

tempo_total = time.time() - inicio
print(f"\nTempo de treinamento: {tempo_total:.1f}s ({tempo_total/60:.1f} min)")

# -----------------------------------------------------------
# 4. AVALIAÇÃO NO CONJUNTO DE TESTE
# -----------------------------------------------------------
test_gen.reset()
preds  = model.predict(test_gen, verbose=0)
y_pred = np.argmax(preds, axis=1)
y_true = test_gen.classes
acc    = np.mean(y_pred == y_true)

print(f"\nAcurácia no TESTE: {acc*100:.2f}%")
print("\nRelatório por classe:")
print(classification_report(y_true, y_pred,
      target_names=list(train_gen.class_indices.keys()), zero_division=0))

# -----------------------------------------------------------
# 5. GRÁFICOS
# -----------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
ax1.plot(history.history['accuracy'],     label='Treino')
ax1.plot(history.history['val_accuracy'], label='Validação')
ax1.set_title('CNN Baseline – Acurácia')
ax1.set_xlabel('Época'); ax1.set_ylabel('Acurácia')
ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(history.history['loss'],     label='Treino')
ax2.plot(history.history['val_loss'], label='Validação')
ax2.set_title('CNN Baseline – Loss')
ax2.set_xlabel('Época'); ax2.set_ylabel('Loss')
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('cnn_baseline_curvas.png', dpi=150, bbox_inches='tight')
plt.show()

cm = confusion_matrix(y_true, y_pred)
class_labels = list(train_gen.class_indices.keys())
fig, ax = plt.subplots(figsize=(16, 13))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels, yticklabels=class_labels,
            linewidths=0.5, ax=ax)
ax.set_title('Matriz de Confusão – CNN Baseline', fontweight='bold')
ax.set_ylabel('Classe Real'); ax.set_xlabel('Classe Predita')
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig('cnn_baseline_confusao.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n✅ Arquivos gerados: cnn_baseline_curvas.png | cnn_baseline_confusao.png")
print(f"RESULTADO FINAL – CNN Baseline: {acc*100:.2f}% | {tempo_total/60:.1f} min | {len(history.history['accuracy'])} épocas")
