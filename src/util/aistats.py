from pathlib import Path
from numpy.typing import NDArray

import re
import time
import numpy as np
from scipy import stats as sps
from keras import callbacks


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

    def total_time(self):
        return round(self.total, 3)

    def epoch_time(self):
        return np.round(np.average(self.epoch_times), 3)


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
    p_exact = float(sps.binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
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
