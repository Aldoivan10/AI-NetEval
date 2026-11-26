from pathlib import Path
from numpy.typing import NDArray

import datetime
import json
import re
import time
import numpy as np
import tensorflow as tf
from scipy import stats as sps
from keras import Sequential, callbacks, layers
from config.settings import Settings, config


# Nivel de significancia estándar utilizado en todas las pruebas
ALPHA = 0.05


# Callback para medir el tiempo que tarda cada época durante el entrenamiento
class TimingCallback(callbacks.Callback):
    # Duración (en segundos) de cada época entrenada
    epoch_times: list[float]
    # Tiempo total de entrenamiento (en segundos)
    total: float

    def __init__(self):
        super().__init__()
        self._start: float | None = None
        self.epoch_times = []
        self.total = 0.0

    def on_train_begin(self, _logs=None):
        self.epoch_times = []
        self.total = 0.0

    def on_epoch_begin(self, _epoch, _logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, _epoch, _logs=None):
        elapsed = time.perf_counter() - (self._start or time.perf_counter())
        self.epoch_times.append(elapsed)
        self.total += elapsed


# Función para obtener la información del hardware donde corre TensorFlow
def get_hardware() -> dict:
    # Por cada GPU se intenta obtener el nombre comercial del dispositivo
    gpus = []
    for gpu in tf.config.list_physical_devices("GPU"):
        details = tf.config.experimental.get_device_details(gpu)
        gpus.append(details.get("device_name", gpu.name))
    return {"gpu": gpus if gpus else None, "tensorflow": tf.__version__}


# Función para interpretar la configuración a partir del nombre de la carpeta del modelo
# (estructura: {seed}_{función de activación}_{augmented}?_{optimizador})
def parse_folder_config(folder: str) -> dict:
    parts = folder.split("_")
    # La semilla puede no ser numérica en carpetas con nombres personalizados
    try:
        seed = int(parts[0])
    except ValueError:
        seed = 0
    # El aumento de datos se indica con la etiqueta "augmented"
    augmented = "augmented" in parts
    if augmented:
        index = parts.index("augmented")
        activation = "_".join(parts[1:index])
        optimizer = "_".join(parts[index + 1 :])
    else:
        activation = "_".join(parts[1:-1])
        optimizer = parts[-1]
    return {
        "seed": seed,
        "activation": activation,
        "optimizer": optimizer,
        "data_augmented": augmented,
    }


# Función para generar la clave de agrupación de una configuración (sin la semilla)
def config_key(config: dict) -> str:
    return (
        f"{config['activation']}"
        f"{'_augmented' if config['data_augmented'] else ''}"
        f"_{config['optimizer']}"
    )


# Función para extraer los bloques "MÉTRICAS DEL MEJOR MODELO" de un summary.txt
def parse_summary_txt(path: Path) -> list[dict]:
    runs: list[dict] = []
    if not path.exists():
        return runs
    header = re.compile(r"MÉTRICAS DEL MEJOR MODELO\s*\(Época (\d+)/(\d+)\)")
    metric = re.compile(r"(Accuracy|Loss|Val Accuracy|Val Loss):\s*([0-9.]+)")
    # Las líneas formadas solo por "=" son los separadores del bloque y se ignoran
    separator = re.compile(r"^=+\s*$")
    with open(path, encoding="utf-8") as file:
        lines = file.readlines()
    index = 0
    while index < len(lines):
        match = header.search(lines[index])
        if not match:
            index += 1
            continue
        # Datos de la época con el mejor modelo
        run: dict = {
            "epoch": int(match.group(1)),
            "total_epochs": int(match.group(2)),
        }
        # Las métricas aparecen en las líneas inmediatas después del encabezado
        # (se omiten los separadores "=" y se detiene al empezar otro contenido)
        for line in lines[index + 1 :]:
            stripped = line.strip()
            if not stripped:
                break
            if separator.match(stripped):
                continue
            found = metric.match(stripped)
            if not found:
                break
            key = found.group(1).strip().lower().replace(" ", "_")
            run[key] = float(found.group(2))
        runs.append(run)
        index += 1
    return runs


# Función para calcular estadísticas descriptivas de una muestra de valores
def descriptive_stats(values: list[float] | NDArray) -> dict:
    values = np.asarray(values, dtype=float)
    n = values.size
    mean = float(np.mean(values))
    # Con más de una muestra se obtiene la desviación estándar muestral (n-1) y el IC
    std = float(np.std(values, ddof=1)) if n > 1 else None
    confidence = None
    # Un intervalo de confianza solo tiene sentido si hay variabilidad (sem > 0)
    if std is not None and std > 0:
        interval = sps.t.interval(0.95, n - 1, loc=mean, scale=sps.sem(values))
        confidence = tuple(float(limit) for limit in interval)
    return {
        "n": int(n),
        "media": mean,
        "desviacion_estandar": std,
        "mediana": float(np.median(values)),
        "minimo": float(np.min(values)),
        "maximo": float(np.max(values)),
        "intervalo_confianza_95": confidence,
    }


# Función para calcular la significancia de un modelo frente al azar (1 de n clases)
def binomial_vs_chance(n_correct: int, n_total: int, n_classes: int) -> float:
    # Prueba binomial exacta de una cola: acertar más de lo esperado por azar
    return float(
        sps.binomtest(n_correct, n_total, 1 / n_classes, alternative="greater").pvalue
    )


# Función para comparar dos modelos entrenados sobre el MISMO conjunto de prueba
# mediante la prueba de McNemar (diseño pareado, el test estándar en ML)
def mcnemar_test(y_true_a, y_pred_a, y_true_b, y_pred_b) -> dict:
    # Aciertos de cada modelo por imagen
    correct_a = np.asarray(y_pred_a) == np.asarray(y_true_a)
    correct_b = np.asarray(y_pred_b) == np.asarray(y_true_b)
    # Casos discordantes: donde los modelos difieren entre sí
    b = int(np.sum(correct_a & ~correct_b))  # A acierta y B falla
    c = int(np.sum(~correct_a & correct_b))  # A falla y B acierta
    # Estadístico chi cuadrado con corrección por continuidad (McNemar clásico)
    statistic = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) > 0 else 0.0
    # Prueba binomial exacta de dos colas (recomendada para tablas pequeñas)
    p_exact = (
        float(sps.binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    )
    p_chi2 = float(sps.chi2.sf(statistic, df=1)) if (b + c) > 0 else 1.0
    return {
        "b_acierta_a_falla_b": b,
        "c_falla_a_acierta_b": c,
        "discordantes": b + c,
        "estadistico": statistic,
        "p_valor_exacto": p_exact,
        "p_valor_chi2": p_chi2,
        "significativo": p_exact < ALPHA,
    }


# Función para comparar la precisión de dos configuraciones con varias corridas cada una
def compare_runs(runs_a: list[float], runs_b: list[float]) -> dict:
    a = np.asarray(runs_a, dtype=float)
    b = np.asarray(runs_b, dtype=float)
    n_a, n_b = a.size, b.size
    diff = float(np.mean(a) - np.mean(b))
    # Test de normalidad de Shapiro-Wilk (fiable solo con 3 muestras o más)
    normal = False
    if min(n_a, n_b) >= 3:
        normal = sps.shapiro(a).pvalue > ALPHA and sps.shapiro(b).pvalue > ALPHA
    if normal and min(n_a, n_b) >= 5:
        # t de Welch (no asume varianzas iguales) para muestras normales
        test = sps.ttest_ind(a, b, equal_var=False)
        # Tamaño del efecto: d de Cohen con desviación agrupada
        var_a, var_b = np.var(a, ddof=1), np.var(b, ddof=1)
        pooled = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
        effect = diff / pooled
        # IC 95% de la diferencia de medias con grados de libertad de Welch
        sem = np.sqrt(var_a / n_a + var_b / n_b)
        df = (var_a / n_a + var_b / n_b) ** 2 / (
            (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
        )
        crit = sps.t.ppf(1 - ALPHA, df)
        confidence = (diff - crit * sem, diff + crit * sem)
        return {
            "prueba": "t de Welch",
            "estadistico": float(test.statistic),
            "p_valor": float(test.pvalue),
            "diferencia_medias": diff,
            "intervalo_confianza_dif_95": (
                float(confidence[0]),
                float(confidence[1]),
            ),
            "tamano_efecto": float(effect),
            "significativo": bool(test.pvalue < ALPHA),
        }
    # Mann-Whitney U cuando las muestras son pocas o no siguen una normal
    test = sps.mannwhitneyu(a, b, alternative="two-sided")
    # Tamaño del efecto: r biserial por rangos (convención de Wendt:
    # positivo cuando la muestra A tiende a tener valores mayores)
    effect = 2 * float(test.statistic) / (n_a * n_b) - 1
    return {
        "prueba": "Mann-Whitney U",
        "estadistico": float(test.statistic),
        "p_valor": float(test.pvalue),
        "diferencia_medias": diff,
        "tamano_efecto": float(effect),
        "significativo": bool(test.pvalue < ALPHA),
    }


# Función para calcular el costo computacional de una inferencia analíticamente
# (MACs y FLOPs; una multiplicación-acumulación equivale a 2 operaciones flotantes)
def estimate_flops(model: Sequential) -> dict:
    macs = 0.0
    # Se requiere un modelo construido (con capa Input definida)
    if not model.inputs:
        raise ValueError(
            "El modelo debe estar construido con una capa Input para estimar FLOPs"
        )
    # Se recorren las capas calculando su forma de salida analíticamente,
    # sin necesidad de ejecutarlas (Keras 3: compute_output_shape)
    shape = model.inputs[0].shape
    for layer in model.layers:
        out_shape = layer.compute_output_shape(shape)
        out = out_shape[1:] if isinstance(out_shape, tuple) else None
        in_ch = shape[-1] if shape[-1] is not None else None
        if out and in_ch is not None and all(dim is not None for dim in out):
            elements = int(np.prod(out))
            if isinstance(layer, layers.Conv2D):
                kernel = layer.kernel_size
                # MACs = alto * ancho * canales_salida * kernel² * canales_entrada
                macs += elements * kernel[0] * kernel[1] * in_ch
            elif isinstance(layer, layers.Dense):
                # MACs = unidades * entradas
                macs += layer.units * in_ch
            elif isinstance(layer, (layers.MaxPool2D, layers.AveragePooling2D)):
                # ~1 operación por elemento de salida (costo despreciable)
                macs += elements
            elif isinstance(layer, layers.BatchNormalization):
                # Escala y desplazamiento por elemento (costo despreciable)
                macs += elements * 2
            elif isinstance(layer, (layers.ReLU, layers.Activation)):
                # Una operación por elemento (costo despreciable)
                macs += elements
        # La forma de salida de esta capa es la entrada de la siguiente
        shape = out_shape
    return {"macs_per_image": int(macs), "flops_per_image": int(2 * macs)}


# Función interna para agregar un registro a metrics.json de una carpeta de modelo
def _append_record(path: Path, record: dict) -> None:
    records: list = []
    if path.exists():
        with open(path, encoding="utf-8") as file:
            records = json.load(file)
    records.append(record)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)


# Función para guardar las métricas de una corrida de entrenamiento en el archivo
# de métricas (también registra tiempos, parámetros, FLOPs y hardware, con lo que
# el análisis posterior no depende del .keras)
def save_run_metrics(config: Settings, history, timing: TimingCallback, params: int, model: Sequential | None = None) -> dict:
    hist = history.history
    best_idx = int(np.argmin(hist["val_loss"]))
    model_size = config.MODEL.stat().st_size / (1024 * 1024) if config.MODEL.exists() else None
    # Costo de la arquitectura de inferencia calculado con el modelo construido
    inference_cost: dict | None = None
    if model is not None:
        try:
            inference_cost = estimate_flops(model)
        except ValueError:
            inference_cost = None
    record: dict = {
        "type": "train",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": {
            "seed": config.SEED,
            "activation": config.ACTIVATION_FUNCTION,
            "optimizer": config.OPTIMIZER,
            "data_augmented": config.DATA_AUGMENTED,
        },
        "metrics": {
            "epoch": best_idx,
            "total_epochs": len(hist["loss"]),
            "accuracy": float(hist["accuracy"][best_idx]),
            "loss": float(hist["loss"][best_idx]),
            "val_accuracy": float(hist["val_accuracy"][best_idx]),
            "val_loss": float(hist["val_loss"][best_idx]),
        },
        "epochs_trained": len(hist["loss"]),
        "total_time_s": round(timing.total, 3),
        "epoch_times_s": [round(value, 3) for value in timing.epoch_times],
        "params": int(params),
        "model_size_mb": round(model_size, 3) if model_size else None,
        "macs_per_image": inference_cost["macs_per_image"] if inference_cost else None,
        "flops_per_image": inference_cost["flops_per_image"] if inference_cost else None,
        "hardware": get_hardware(),
    }
    _append_record(config.MODEL_PATH / config.METRICS_FILE, record)
    return record


# Función para guardar las métricas de una evaluación en prueba en metrics.json
def record_test_metrics(config: Settings, n_images: int, test_accuracy: float, n_classes: int, inference_time_s: float) -> dict:
    record: dict = {
        "type": "test",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": {
            "seed": config.SEED,
            "activation": config.ACTIVATION_FUNCTION,
            "optimizer": config.OPTIMIZER,
            "data_augmented": config.DATA_AUGMENTED,
        },
        "n_images": n_images,
        "n_classes": n_classes,
        "test_accuracy": float(test_accuracy),
        "inference_time_s": round(inference_time_s, 3),
        "inference_ms_per_image": round(inference_time_s / n_images * 1000, 4),
        "throughput_images_per_s": round(n_images / inference_time_s, 2),
        "hardware": get_hardware(),
    }
    _append_record(config.MODEL_PATH / config.METRICS_FILE, record)
    return record


# Función para cargar todos los registros de una carpeta de modelo
def load_records(model_dir: Path) -> dict:
    records: dict = {"train": [], "test": []}
    metrics_file = model_dir / config.METRICS_FILE
    if metrics_file.exists():
        with open(metrics_file, encoding="utf-8") as file:
            for record in json.load(file):
                records.setdefault(record.get("type", "train"), []).append(record)
    else:
        # Corridas antiguas: se extraen los bloques del summary.txt
        folder_config = parse_folder_config(model_dir.name)
        for run in parse_summary_txt(model_dir / "summary.txt"):
            records["train"].append(
                {"config": folder_config, "metrics": run, "legacy": True}
            )
    return records
