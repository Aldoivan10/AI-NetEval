from util import aitest
from util import aiutil
from util import aistats
from config.settings import config
import numpy as np

import json
import keras
import tensorflow as tf

# Obtenemos un dataset de entrenamiento.
train_ds, validation_ds = keras.preprocessing.image_dataset_from_directory(
    config.TRAIN_PATH,
    seed=config.SEED,
    subset="both",
    validation_split=0.2,
    color_mode="grayscale",
)
# Indicamos su tipo  (No es obligatorio)
train_ds: tf.data.Dataset
validation_ds: tf.data.Dataset

# Mostramos una imagen para validar el dataset (Solo para pruebas)
img = aiutil.get_first_img(train_ds)
# aitest.to_img(img).show()
# Obtenemos los nombres de las clasificaciones
class_names = train_ds.class_names
# Optimizamos la lectura y preparación de los datos
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
validation_ds = validation_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
# Obtenemos una imagen de muestra del dataset de entrenamiento
img = aiutil.get_first_img(train_ds)
# Creamos el modelo
model = keras.Sequential(
    [keras.layers.Input(shape=img.shape)]  # Entrada en escala de grises (1 canal)
    + (
        [
            # Aumento de datos
            keras.layers.RandomTranslation(
                0.15, 0.15, fill_mode="constant", fill_value=255
            ),
            keras.layers.RandomRotation(0.15, fill_mode="constant", fill_value=255),
            keras.layers.RandomZoom(0.15, fill_mode="constant", fill_value=255),
            keras.layers.RandomBrightness(0.15),
            keras.layers.RandomContrast(0.15),
            # Normalizacion
            keras.layers.Rescaling(1.0 / 255),
        ]
        if config.DATA_AUGMENTED
        else [keras.layers.Rescaling(1.0 / 255)]
    )
    + [
        # Invertir los colores
        keras.layers.Rescaling(scale=-1.0, offset=1.0),
        # Bloque 1: 256x256 -> 128x128 (Detecta bordes del alveolo y trazos básicos)
        keras.layers.Conv2D(16, 3, use_bias=False, padding="same"),
        keras.layers.BatchNormalization(),
        keras.layers.Activation(config.ACTIVATION_FUNCTION),
        keras.layers.MaxPool2D(),
        # Bloque 2: 128x128 -> 64x64 (Detecta curvaturas y rellenos parciales)
        keras.layers.Conv2D(32, 3, use_bias=False, padding="same"),
        keras.layers.BatchNormalization(),
        keras.layers.Activation(config.ACTIVATION_FUNCTION),
        keras.layers.MaxPool2D(),
        # Bloque 3: 64x64 -> 32x32 (Detecta patrones de tachado vs relleno sólido)
        keras.layers.Conv2D(64, 3, use_bias=False, padding="same"),
        keras.layers.BatchNormalization(),
        keras.layers.Activation(config.ACTIVATION_FUNCTION),
        keras.layers.MaxPool2D(),
        # Bloque 4: 32x32 -> 16x16 (Representación global de la marca)
        keras.layers.Conv2D(128, 3, use_bias=False, padding="same"),
        keras.layers.BatchNormalization(),
        keras.layers.Activation(config.ACTIVATION_FUNCTION),
        keras.layers.MaxPool2D(),
        # Bloque 5: 16x16 -> 8x8 (Reduce el tamaño antes del Flatten)
        keras.layers.Conv2D(64, (3, 3), use_bias=False, padding="same"),
        keras.layers.BatchNormalization(),
        keras.layers.Activation(config.ACTIVATION_FUNCTION),
        keras.layers.MaxPooling2D(),
        # Porque la posición importa (Si es clasificacion sencilla y no importan posiciones GlobalAveragePooling2D)
        keras.layers.Flatten(),
        # Clasificación para 5 clases (A, B, C, D, X)
        keras.layers.Dense(64, use_bias=False),
        keras.layers.BatchNormalization(),
        keras.layers.Activation(config.ACTIVATION_FUNCTION),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(len(class_names), activation="softmax"),
    ]
)
# Compilamos el modelo
model.compile(
    optimizer=config.BUILD_OPTIMIZER,
    loss="sparse_categorical_crossentropy",
    metrics=config.METRICS,
)
# Guardamos la estructura del modelo (Solo para revisiones)
aitest.save_summary(config.MODEL_PATH, model)
# Callback para guardar el mejor modelo
best = keras.callbacks.ModelCheckpoint(config.MODEL, save_best_only=True)
# Callback para detener el entrenamiento cuando el error de validación se reduzca
stopping = keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)
# Callback para guardar el log (Solo para revisiones, se puede omitir)
logger = keras.callbacks.CSVLogger(config.MODEL_PATH / "train.log")
# Callback para medir el tiempo que tarda cada época de entrenamiento
timing = aistats.TimingCallback()
# Entrenamos el modelo
meta = model.fit(
    train_ds,
    validation_data=validation_ds,
    epochs=config.EPOCHS,
    validation_batch_size=32,
    callbacks=[stopping, logger, best, timing],
)
# Guardamos el historial (Solo para revisiones)
with open(config.MODEL_PATH / "history.json", "w") as file:
    json.dump(meta.history, file)

# Se guarda los resultados del mejor modelo (Solo para revisiones)
with open(config.MODEL_PATH / "summary.txt", "a", encoding="utf-8") as file:
    best_idx = np.argmin(meta.history["val_loss"])

    file.write("=" * 88 + "\n")
    file.write(f" Total epochs:         {config.EPOCHS}\n")
    file.write(f" Train epochs:         {len(meta.history['loss'])}\n")
    file.write(f" Best epoch (model):   {best_idx}\n")
    file.write(f" Train time (s):       {timing.total_time()}\n")
    file.write(f" Epoch time avg (s):   {timing.epoch_time()}\n")
    file.write("=" * 88 + "\n")
    file.write(f" Accuracy:       {meta.history['accuracy'][best_idx]:.4f}\n")
    file.write(f" Loss:           {meta.history['loss'][best_idx]:.4f}\n")
    file.write(f" Val accuracy:   {meta.history['val_accuracy'][best_idx]:.4f}\n")
    file.write(f" Val loss:       {meta.history['val_loss'][best_idx]:.4f}\n")

# Se guardan los mapas de características de cada bloque (Solo para revisiones)
aitest.save_feature_maps(model, validation_ds, config.MODEL_PATH)
