from pathlib import Path
from PIL._typing import _Ink
from numpy.typing import NDArray
from cv2.typing import MatLike, Rect, Point
from typing import List, Tuple, AnyStr, Iterable

import math
import imutils
import contextlib
import numpy as np
import tensorflow as tf
from sklearn import metrics
import matplotlib.pyplot as plt
from PIL import ImageDraw, Image
from tf_keras_vis.scorecam import Scorecam
from tf_keras_vis.utils.scores import CategoricalScore
from config.settings import config
from util import aistats
from keras import Model, Sequential, activations
from keras.layers import Activation

plt.style.use("pacoty.mplstyle")


# Función para generar una sequencia
def infinite_sequence(start: int = 1):
    num = start
    while True:
        yield num
        num += 1


# Función para dibujar polígonos
def draw_poly(
    img: Image.Image,
    points: Tuple[Point] | List[Point],
    color: _Ink = (255, 0, 0),
    width: int = 1,
):
    draw = ImageDraw.Draw(img)
    draw.polygon(points, None, color, width)


# Función para dibujar texto
def draw_text(
    img: Image.Image,
    text: AnyStr,
    container: Rect | MatLike,
    font_size: int = 12,
    fill: _Ink = (255, 0, 0),
    width: int = 1,
) -> None:
    draw = ImageDraw.Draw(img)
    # Obtenemos [x, y, ancho, alto] del contenedor
    [cx, cy, cw, ch] = container
    # Obtenemos el ancho y alto del texto
    [_, _, tw, th] = draw.textbbox(
        (0, 0), text, stroke_width=width, font_size=font_size
    )
    # A las dimenciones obtenemos la mitad
    tw, th = tw // 2, th // 2
    # Obtenemos el centro del padre
    [px, py] = ((cx + cw / 2), (cy + ch / 2))
    # Calculamos el nuevo origen centrado
    orig = (px - tw, py - th)
    # Dibujamos un outline
    draw.text(orig, text, (255, 255, 255), stroke_width=width * 3, font_size=font_size)
    # Dibujamos el texto
    draw.text(orig, text, fill, stroke_width=width, font_size=font_size)


# Función para dibujar contornos
def draw_cnts(img: Image.Image, cnts: List[Tuple[MatLike, MatLike]]):
    # Iniciamos la secuencia (Solo para indicar el orden)
    seq = infinite_sequence()
    # Por cada contorno
    for poly, rect in cnts:
        # Dibujamos el polígono
        draw_poly(img, [tuple(row) for row in poly], width=5)
        # Dibujamos las dimensiones
        draw_text(
            img,
            f"{next(seq)}: {rect[2]} x {rect[3]}",
            rect,
            fill=(0, 0, 255),
            width=2,
            font_size=30,
        )


# Función para mostrar imágenes de un dataset
def to_img(image: tf.Tensor) -> Image.Image:
    img = imutils.opencv2matplotlib(image.numpy().astype("uint8"))
    return Image.fromarray(img)


# Función para mostrar el mínimo y máximo valor de una imagen
def print_min_max(dataset: Iterable, name="Dataset"):
    images, _ = next(iter(dataset))
    img = images[0]
    print(f"{name}: Min: {np.min(img)}, Max: {np.max(img)}")


# Función para guardar el modelo
def save_summary(path: Path, model: Sequential):
    summary = path / "summary.txt"
    if not summary.exists():
        with open(path / "summary.txt", "w") as f:
            with contextlib.redirect_stdout(f):
                model.summary()


# Función para graficar el historial del entrenamiento con el estilo del proyecto
def plot_history(path: Path, history: dict) -> None:
    # Épocas del mejor modelo: mínimo val_loss (como ModelCheckpoint) y máximo val_acc
    min_val_loss_epoch = int(np.argmin(history["val_loss"])) + 1
    max_val_acc_epoch = int(np.argmax(history["val_accuracy"])) + 1
    # Épocas en base 1 para el eje
    epochs = range(1, len(history["loss"]) + 1)
    # Se calcula el offset de la anotación según el rango de la pérdida
    loss_range = max(history["val_loss"]) - min(history["val_loss"]) or 1.0

    # Se inicializa la figura (una gráfica para la pérdida y una para la accuracy)
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(14, 5))

    # ==================  GRÁFICO DE PÉRDIDA  ==================
    loss_axis.plot(epochs, history["loss"], label="Entrenamiento", linewidth=2)
    loss_axis.plot(epochs, history["val_loss"], label="Validación", linewidth=2)
    # Línea punteada en el mínimo de val_loss (época del mejor modelo)
    loss_axis.axhline(
        y=min(history["val_loss"]),
        color="orange",
        linestyle="--",
        linewidth=1,
        label=f"Mín. val_loss = {min(history['val_loss']):.4f} (época {min_val_loss_epoch})",
    )
    # Anotación del valor final de val_loss
    loss_axis.annotate(
        f"{history['val_loss'][-1]:.4f}",
        xy=(len(history["val_loss"]), history["val_loss"][-1]),
        xytext=(
            len(history["val_loss"]) - 2.5,
            history["val_loss"][-1] + 0.15 * loss_range,
        ),
        arrowprops=dict(arrowstyle="->", color="orange", lw=2),
        fontsize=10,
        color="orange",
        fontweight="bold",
    )
    loss_axis.set_title("Evolución de la pérdida")
    loss_axis.set_xlabel("Épocas")
    loss_axis.set_ylabel("Pérdida (entropía cruzada categórica)")
    loss_axis.legend(loc="upper right")
    loss_axis.grid(True, linestyle=":", alpha=0.6)

    # ==================  GRÁFICO DE PRECISIÓN  ==================
    accuracy_axis.plot(epochs, history["accuracy"], label="Entrenamiento", linewidth=2)
    accuracy_axis.plot(epochs, history["val_accuracy"], label="Validación", linewidth=2)
    # Línea punteada en el valor máximo de la precisión de validación
    accuracy_axis.axhline(
        y=max(history["val_accuracy"]),
        color="green",
        linestyle="--",
        linewidth=1,
        label=f"Máx. val_acc = {max(history['val_accuracy']):.4f} (época {max_val_acc_epoch})",
    )
    # Anotación del valor final de val_accuracy
    accuracy_axis.annotate(
        f"{history['val_accuracy'][-1]:.4f}",
        xy=(len(history["val_accuracy"]), history["val_accuracy"][-1]),
        xytext=(len(history["val_accuracy"]) - 6, history["val_accuracy"][-1] - 0.15),
        arrowprops=dict(arrowstyle="->", color="green", lw=2),
        fontsize=10,
        color="green",
        fontweight="bold",
    )
    accuracy_axis.set_title("Evolución de la precisión")
    accuracy_axis.set_xlabel("Épocas")
    accuracy_axis.set_ylabel("Precisión")
    accuracy_axis.legend(loc="lower right")
    accuracy_axis.grid(True, linestyle=":", alpha=0.6)

    # Ajusta los espacios entre subgráficas
    figure.tight_layout()
    # Se guarda el historial del entrenamiento
    figure.savefig(path / "history.png", dpi=300, bbox_inches="tight")
    # Se limpia el layout
    plt.close(figure)


# Función para agregar los resultados del entrenamiento al summary.txt
def save_results(path: Path, history: dict, timing: aistats.TimingCallback) -> None:
    # Época con el mejor modelo: menor error de validación (como ModelCheckpoint)
    best = int(np.argmin(history["val_loss"])) + 1
    with open(path / "summary.txt", "a", encoding="utf-8") as file:
        file.write("=" * 40 + " Epochs " + "=" * 40 + "\n")
        file.write(f" Total epochs:         {config.EPOCHS}\n")
        file.write(f" Train epochs:         {len(history['loss'])}\n")
        file.write(f" Best epoch (model):   {best}\n")
        file.write(f" Train time (s):       {timing.total_time()}\n")
        file.write(f" Epoch time avg (s):   {timing.epoch_time()}\n")
        file.write("=" * 39 + " Results " + "=" * 40 + "\n")
        file.write(f" Accuracy:       {history['accuracy'][best - 1]:.4f}\n")
        file.write(f" Loss:           {history['loss'][best - 1]:.4f}\n")
        file.write(f" Val accuracy:   {history['val_accuracy'][best - 1]:.4f}\n")
        file.write(f" Val loss:       {history['val_loss'][best - 1]:.4f}\n")


# Funcion para evaluar el modelo
def evaluate_model(
    model: Sequential,
    y_pred: NDArray,
    y_test: NDArray,
    execution_time: int | float,
    class_names: NDArray,
    path: Path,
):
    # Se guardan las predicciones para la prueba de McNemar en el análisis estadístico
    np.savez(config.MODEL_PATH / config.PREDICTIONS_FILE, y_true=y_test, y_pred=y_pred)
    # Se fijan las clases del modelo (incluida "X") para que la matriz
    # sea constante aunque el modelo no prediga ninguna clase "X"
    labels = np.arange(len(class_names))

    # Se crea la matríz de confusión
    confussion_matrix = metrics.confusion_matrix(y_test, y_pred, labels=labels)
    # Se crea el reporte de evaluación
    report = metrics.classification_report(
        y_test, y_pred, labels=labels, zero_division=0
    )

    # Se grafica la matríz de confusión
    metrics.ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=labels, display_labels=class_names
    )
    # Se guarda la matríz de confución
    plt.savefig(path / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    # Se limpia el layout
    plt.close()

    # Se garda la estructura del modelo
    save_summary(path, model)
    # Se agregan las evaluaciones
    with open(path / "summary.txt", "a") as f:
        f.write("=" * 41 + " Time " + "=" * 41 + "\n")
        f.write(f" Inference time (s):               {round(execution_time, 3)}\n")
        f.write(
            f" Inference time per image (ms):    {round(execution_time / len(y_test) * 1000, 4)}\n"
        )
        f.write(
            f" Throughput per images (s):        {round(len(y_test) / execution_time, 3)}\n"
        )
        f.write("=" * 35 + " Confusion matrix " + "=" * 35 + "\n")
        f.write(f"{confussion_matrix}\n")
        f.write("=" * 39 + " Metrics " + "=" * 40 + "\n")
        f.write(f"{report}")


# Funcion para agregar las imágenes a un plot
def show_responses(batch: List[MatLike], predictions: NDArray, cols: int = 10):
    # Tamaño de la figura
    plt.figure(figsize=(10, 10))
    # Calcular numero de filas
    rows = math.ceil(len(batch) // cols) + 1
    # Iterar sobre las imágenes y sus predicciones
    for i in range(len(batch)):
        # Ajusta la cuadrícula de subgráficas
        plt.subplot(rows, cols, i + 1)
        # Muestra la imagen
        plt.imshow(batch[i], cmap="gray")
        # Muestra la predicción en el título
        plt.title(predictions[i])
        # Ocultar los ejes
        plt.axis("off")
    # Ajusta los espacios entre subgráficas
    plt.tight_layout()
    # Muestra la figura con las imágenes y sus predicciones
    plt.show()


# Función modifier que reemplaza la activación softmax de las capas por linear
# (equivale a tf_keras_vis.utils.model_modifiers.ReplaceToLinear,
# pero compatible con Keras 3)
def replace_to_linear(cloned_model):
    for layer in cloned_model.layers:
        if hasattr(layer, "activation") and layer.activation == activations.softmax:
            layer.activation = activations.linear


# Función para guardar todas las predicciones realizadas junto con sus mapas
# de atención Faster-ScoreCAM
def save_predictions(
    model: Sequential,
    dataset: tf.data.Dataset,
    predictions: NDArray,
    path: Path,
    max_N: int = 10,
):
    # Obtenemos las imágenes en un solo batch
    unbatched = dataset.unbatch()
    # Total de imágenes
    total = sum(1 for _ in unbatched)
    # Se calcula el total de columnas
    cols = math.ceil(math.sqrt(total))
    # Se calcula el total de filas
    rows = math.ceil(total / cols)
    # Indice de la imagen actual
    index = 1

    # Se crea el objeto Scorecam (Faster-ScoreCAM cuando max_N > 0)
    # (clone=True evita reemplazar el softmax del modelo original)
    scorecam = Scorecam(model, model_modifier=replace_to_linear, clone=True)

    # La capa de atención es la activación del último bloque convolucional
    # (salida post ReLU, como la de block5_conv3 del ejemplo de VGG16)
    penultimate_layer = max(
        i
        for i, layer in enumerate(model.layers)
        if isinstance(layer, Activation) and len(layer.output.shape) == 4
    )

    # Se inicializa la figura de predicciones y la de mapas de atención
    figure = plt.figure(figsize=(3 * cols, 3 * rows))
    figure_cam = plt.figure(figsize=(3 * cols, 3 * rows))

    # Por cada batch del dataset
    for batch, _ in dataset:
        # Indices de las clases predichas del batch
        indices = np.argmax(model(batch), axis=1).tolist()
        # Se generan los heatmaps Faster-ScoreCAM del batch
        cam = scorecam(
            CategoricalScore(indices),
            batch.numpy(),
            penultimate_layer,
            seek_penultimate_conv_layer=False,
            max_N=max_N,
        )
        # Por cada imagen y su mapa de atención
        for img, heatmap in zip(batch, cam):
            # Ajusta la cuadrícula de subgráficas
            ax = figure.add_subplot(rows, cols, index)
            # Se muestra la imágen
            ax.imshow(img.numpy().squeeze(), cmap="gray")
            # Se muestra su predicción
            ax.set_title(predictions[index - 1], fontsize=30)
            # Ocultar los ejes
            ax.axis("off")

            # Ajusta la cuadrícula de subgráficas
            ax = figure_cam.add_subplot(rows, cols, index)
            # Se muestra la imágen
            ax.imshow(img.numpy().squeeze(), cmap="gray")
            # Se superpone el mapa de atención
            ax.imshow(heatmap.squeeze(), cmap="jet", alpha=0.5)
            # Se muestra su predicción
            ax.set_title(predictions[index - 1], fontsize=30)
            # Ocultar los ejes
            ax.axis("off")
            # Se aumenta el índice
            index = index + 1

    # Ajusta los espacios entre subgráficas
    figure.tight_layout()
    figure_cam.tight_layout()
    # Se guarda las predicciones
    figure.savefig(path / "predictions.png", dpi=300, bbox_inches="tight")
    # Se guarda los mapas de atención
    figure_cam.savefig(path / "faster_scorecam.png", dpi=300, bbox_inches="tight")
    # Se limpia el layout
    plt.close(figure)
    plt.close(figure_cam)


# Función para guardar los mapas de características de cada bloque convolucional
def save_feature_maps(
    model: Sequential, dataset: tf.data.Dataset, path: Path, cols: int = 8
):
    # Obtenemos la activación de cada bloque convolucional (post ReLU)
    layers = [
        layer
        for layer in model.layers
        if isinstance(layer, Activation) and len(layer.output.shape) == 4
    ]
    # Creamos un modelo que devuelve la salida de todos los bloques
    feature_model = Model(model.inputs, [layer.output for layer in layers])
    # Obtenemos una imagen de muestra del dataset
    img = next(iter(dataset.unbatch().map(lambda x, _: x).take(1)))
    # Se calculan los mapas de características de cada bloque
    maps = feature_model(tf.expand_dims(img, 0), training=False)

    # Se inicializa la figura (una fila por bloque, una columna por canal)
    figure, axs = plt.subplots(len(maps), cols, figsize=(3 * cols, 3 * len(maps)))

    # Por cada fila de subgráficas y su bloque
    for row, (block, ax_row) in enumerate(zip(maps, axs)):
        # Por cada canal del bloque
        for col, ax in enumerate(ax_row):
            # Se muestra el mapa del canal (imshow lo normaliza min-max)
            ax.imshow(block[0, ..., col].numpy(), cmap="viridis")
            # Se titula el primer canal con el nombre del bloque
            if col == 0:
                ax.set_title(
                    f"Bloque {row + 1}: {block.shape[1]}x{block.shape[2]}x{block.shape[3]}",
                    fontsize=16,
                )
            # Ocultar los ejes
            ax.axis("off")

    # Ajusta los espacios entre subgráficas
    figure.tight_layout()
    # Se guardan los mapas de características
    figure.savefig(path / "feature_maps.png", dpi=300, bbox_inches="tight")
    # Se limpia el layout
    plt.close(figure)
