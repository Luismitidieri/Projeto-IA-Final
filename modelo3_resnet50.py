"""
=======================================================
 MODELO 3 - TRANSFER LEARNING COM ResNet50 (BÔNUS)
 Projeto: Classificação de E-Waste com CNNs
 ODS 12 - Consumo e Produção Responsáveis
=======================================================
 Como rodar:
   pip install tensorflow scikit-learn matplotlib seaborn
   python modelo3_resnet50.py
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
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ============================================================
#  ALTERE AQUI: caminho para a pasta "data" do dataset
# ============================================================
DATA_PATH = '/Users/luisfelipesalgadomitidieri/Downloads/data'
LEARNING_RATE = 0.0001   # era 0.001, reduzi para o ResNet convergir # <-- altere aqui

TRAIN_PATH = os.path.join(DATA_PATH, 'train')
VAL_PATH   = os.path.join(DATA_PATH, 'val')
TEST_PATH  = os.path.join(DATA_PATH, 'test')

IMG_SIZE      = (224, 224)
BATCH_SIZE    = 32
EPOCHS        = 20
NUM_CLASSES   = 18
SEED          = 42

# -----------------------------------------------------------
# 1. PRÉ-PROCESSAMENTO
# -----------------------------------------------------------
print("Carregando dataset...")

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
    TRAIN_PATH, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', seed=SEED
)
val_gen = val_datagen.flow_from_directory(
    VAL_PATH, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=False
)
test_gen = val_datagen.flow_from_directory(
    TEST_PATH, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=False
)

print(f"Treino: {train_gen.samples} | Validação: {val_gen.samples} | Teste: {test_gen.samples}")

# -----------------------------------------------------------
# 2. ARQUITETURA - ResNet50
# -----------------------------------------------------------
print("\nCarregando pesos pré-treinados (ImageNet)...")

base = ResNet50(weights='imagenet', include_top=False,
                input_shape=(*IMG_SIZE, 3))
base.trainable = False

model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(NUM_CLASSES, activation='softmax')
], name='ResNet50_TL')

model.summary()

# -----------------------------------------------------------
# 3. TREINO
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

print("\nIniciando treinamento ResNet50...")
inicio = time.time()
history = model.fit(train_gen, epochs=EPOCHS,
                    validation_data=val_gen,
                    callbacks=callbacks, verbose=1)
tempo_total = time.time() - inicio
print(f"\nTempo: {tempo_total:.1f}s ({tempo_total/60:.1f} min)")

# -----------------------------------------------------------
# 4. AVALIAÇÃO NO TESTE
# -----------------------------------------------------------
test_gen.reset()
preds  = model.predict(test_gen, verbose=0)
y_pred = np.argmax(preds, axis=1)
y_true = test_gen.classes
acc    = np.mean(y_pred == y_true)
class_labels = list(train_gen.class_indices.keys())

print(f"\nAcurácia no TESTE: {acc*100:.2f}%")
print(classification_report(y_true, y_pred,
      target_names=class_labels, zero_division=0))

# -----------------------------------------------------------
# 5. GRÁFICOS
# -----------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
ax1.plot(history.history['accuracy'],     label='Treino')
ax1.plot(history.history['val_accuracy'], label='Validação')
ax1.set_title('ResNet50 – Acurácia')
ax1.set_xlabel('Época'); ax1.set_ylabel('Acurácia')
ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(history.history['loss'],     label='Treino')
ax2.plot(history.history['val_loss'], label='Validação')
ax2.set_title('ResNet50 – Loss')
ax2.set_xlabel('Época'); ax2.set_ylabel('Loss')
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('resnet50_curvas.png', dpi=150, bbox_inches='tight')
plt.show()

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(16, 13))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
            xticklabels=class_labels, yticklabels=class_labels,
            linewidths=0.5, ax=ax)
ax.set_title('Matriz de Confusão – ResNet50', fontweight='bold')
ax.set_ylabel('Classe Real'); ax.set_xlabel('Classe Predita')
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig('resnet50_confusao.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n✅ Arquivos gerados: resnet50_curvas.png | resnet50_confusao.png")
print(f"RESULTADO FINAL – ResNet50: {acc*100:.2f}% | {tempo_total/60:.1f} min | {len(history.history['accuracy'])} épocas")
