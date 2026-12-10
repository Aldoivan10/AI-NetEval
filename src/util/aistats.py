from pathlib import Path

import itertools
import json
import re
import time
from typing import cast

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats as sps
from sklearn import metrics
from keras import callbacks

from config.settings import config


# Nivel de significancia de los test (configurable desde el .env)
SIGNIFICANCE = config.SIGNIFICANCE_LEVEL

# Expresión que reconoce el nombre de carpeta de una corrida de experimento
# (las funciones de activación pueden contener "_"; los optimizadores son las
# alternativas de settings.BUILD_OPTIMIZER)
RUN_PATTERN = re.compile(
    r"^(?P<seed>\d+)_(?P<activation>[a-z_]+?)(?P<augmented>_augmented)?_"
    r"(?P<optimizer>adam|adamw|sgd)$"
)

# Claves de costo computacional del summary.txt (clave en el archivo -> columna)
COST_KEYS = {
    "Train time (s)": "train_time",
    "Epoch time avg (s)": "epoch_time",
    "Inference time (s)": "inference_time",
    "Inference time per image (ms)": "inference_ms",
    "Throughput per images (s)": "throughput",
}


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


# Función para extraer las claves de costo computacional de un summary.txt
def parse_summary(path: Path) -> dict:
    costs: dict = {}
    if not path.exists():
        return costs
    # Las claves de costo tienen la forma " Nombre (unidad): valor"
    pattern = re.compile(r"^(?P<key>[A-Za-z ]+\([\w/]+\)):\s+(?P<value>-?[\d.]+)$")
    with open(path, encoding="utf-8") as file:
        for line in file:
            match = pattern.match(line.strip())
            if not match:
                continue
            key = COST_KEYS.get(match.group("key").strip())
            if key:
                costs[key] = float(match.group("value"))
    # Total de parámetros del modelo (constante para la misma arquitectura)
    with open(path, encoding="utf-8") as file:
        found = re.search(r" Total params:\s*([\d,]+)", file.read())
    if found:
        costs["total_params"] = int(found.group(1).replace(",", ""))
    return costs


# Función para calcular las métricas reales de una corrida sobre el conjunto pruebas
def test_metrics(path: Path) -> dict:
    with np.load(path) as data:
        y_true, y_pred = np.asarray(data["y_true"]), np.asarray(data["y_pred"])
    precision, recall, f1, _ = metrics.precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "test_accuracy": float(metrics.accuracy_score(y_true, y_pred)),
        "test_precision": float(precision),
        "test_recall": float(recall),
        "test_f1": float(f1),
    }


# Función para cargar todas las corridas de experimentos disponibles
def load_runs(model_root: Path) -> pd.DataFrame:
    runs: list[dict] = []
    for folder in sorted(model_root.iterdir()):
        match = RUN_PATTERN.match(folder.name)
        if not match or not folder.is_dir():
            continue
        history_path = folder / "history.json"
        if not history_path.exists():
            continue
        with open(history_path, encoding="utf-8") as file:
            history = json.load(file)
        # Época con el mejor modelo: menor error de validación (como ModelCheckpoint)
        best = int(np.argmin(history["val_loss"]))
        predictions_path = folder / config.PREDICTIONS_FILE
        row = {
            "seed": int(match.group("seed")),
            "activation": match.group("activation"),
            "optimizer": match.group("optimizer"),
            "augmented": match.group("augmented") is not None,
            "total_epochs": len(history["loss"]),
            "best_epoch": best + 1,
            # Todas las métricas entrenadas (val_* y sus equivalentes de train)
            # en la época del mejor modelo: se adapta a las METRICS del .env
            **{key: values[best] for key, values in history.items()},
            **parse_summary(folder / "summary.txt"),
            # Métricas reales sobre el conjunto de pruebas (accuracy, f1, etc.)
            **(test_metrics(predictions_path) if predictions_path.exists() else {}),
            "predictions_path": (
                str(predictions_path) if predictions_path.exists() else None
            ),
        }
        runs.append(row)
    return pd.DataFrame(runs)


# Función para saber si una métrica Keras es "mayor es mejor"
def higher_better(metric: str) -> bool:
    return not metric.endswith(("loss", "mse", "mae", "rmse"))


# Función para calcular la media, desviación, máx, mín e IC de una muestra
def describe(values: pd.Series, significance: float) -> dict:
    sample = np.asarray(values, dtype=float)
    n = sample.size
    std = float(np.std(sample, ddof=1)) if n > 1 else np.nan
    interval = (np.nan, np.nan)
    if n > 1 and std > 0:
        found = sps.t.interval(
            1 - significance, n - 1, loc=float(np.mean(sample)), scale=sps.sem(sample)
        )
        interval = tuple(float(limit) for limit in found)
    return {
        "media": float(np.mean(sample)),
        "desviacion": std,
        "minimo": float(np.min(sample)),
        "maximo": float(np.max(sample)),
        "ic95": f"[{interval[0]:.4f}, {interval[1]:.4f}]" if n > 1 else "n/a",
    }


# Función para generar el reporte descriptivo por configuración
def descriptive_report(runs: pd.DataFrame, significance: float) -> pd.DataFrame:
    metrics = [column for column in runs.columns if column.startswith("val_")]
    costs = [
        column
        for column in ("train_time", "epoch_time", "inference_ms", "throughput")
        if column in runs.columns
    ]
    rows = []
    for keys, group in runs.groupby(
        ["activation", "optimizer", "augmented"], sort=True
    ):
        activation, optimizer, augmented = cast("tuple[str, str, bool]", keys)
        for column in metrics + costs:
            stats = describe(group[column].dropna(), significance)
            rows.append(
                {
                    "activation": activation,
                    "optimizer": optimizer,
                    "augmented": augmented,
                    "metrica": column,
                    "n": len(group),
                    **stats,
                }
            )
    return pd.DataFrame(rows)


# Función para generar el ranking compuesto de los mejores modelos (método Borda)
def top_models(runs: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    framed = runs.dropna(
        subset=("test_accuracy", "test_f1", "val_accuracy", "val_loss")
    )
    if framed.empty:
        return framed
    # Por cada métrica se asigna un rango (1° = mejor valor) y el score es el
    # promedio de rangos: menor score = mejor modelo global. Las métricas de
    # tipo loss cuentan al revés (menor valor = rango 1°) gracias a higher_better
    ranks = pd.DataFrame(index=framed.index)
    for metric in ["test_accuracy", "test_f1", "val_accuracy", "val_loss"]:
        ranks[metric] = framed[metric].rank(ascending=not higher_better(metric))
    framed = framed.assign(score=ranks.mean(axis=1).round(3))
    framed = framed.sort_values(["score", "val_loss"], ascending=True).head(top)
    framed.insert(0, "rank", [f"{position}°" for position in range(1, len(framed) + 1)])
    return framed.round(4)[
        [
            "rank",
            "seed",
            "activation",
            "optimizer",
            "augmented",
            "score",
            "test_accuracy",
            "test_f1",
            "test_precision",
            "test_recall",
            "val_accuracy",
            "val_loss",
        ]
    ]


# Función para comparar las funciones de activación mediante corridas
# pareadas por semilla (Wilcoxon/Welch para 2 y Friedman para 3 o más)
def test_activation_by_runs(runs: pd.DataFrame, significance: float) -> pd.DataFrame:
    rows = []
    metrics = [column for column in runs.columns if column.startswith("val_")]
    for keys, group in runs.groupby(["optimizer", "augmented"], sort=True):
        optimizer, augmented = cast("tuple[str, bool]", keys)
        # relu como baseline (A), el resto en orden alfabético (B, C, ...)
        activations = sorted(
            group["activation"].unique(),
            key=lambda activation: (activation != "relu", activation),
        )
        if len(activations) < 2:
            continue
        for metric in metrics:
            better = higher_better(metric)
            table = group.pivot_table(index="seed", columns="activation", values=metric)
            table = table.dropna().reindex(columns=activations)
            if len(activations) == 2:
                rows.extend(
                    compare_two(
                        metric, better, table, optimizer, augmented, significance
                    )
                )
            else:
                rows.extend(
                    compare_many(
                        metric, better, table, optimizer, augmented, significance
                    )
                )
    return pd.DataFrame(rows)


# Función para comparar exactamente dos activaciones sobre las mismas semillas
def compare_two(
    metric: str,
    better: bool,
    table: pd.DataFrame,
    optimizer: str,
    augmented: bool,
    significance: float,
) -> list[dict]:
    a, b = table.columns[0], table.columns[1]
    values_a, values_b = table[a].to_numpy(), table[b].to_numpy()
    delta = float(np.mean(values_a) - np.mean(values_b))
    base = {
        "metrica": metric,
        "activation_a": a,
        "activation_b": b,
        "optimizer": optimizer,
        "augmented": augmented,
        "delta": delta,
    }
    if np.array_equal(values_a, values_b):
        # Resultados idénticos en todas las semillas: no hay nada que comparar
        return [
            {
                **base,
                "test": "Idénticas",
                "estadistico": np.nan,
                "p_valor": 1.0,
                "ganador": "",
                "observaciones": (
                    f"{a} y {b} obtuvieron valores idénticos en todas las semillas: "
                    "sin diferencia medible a este nivel"
                ),
            }
        ]
    # La normalidad de las diferencias decide entre t pareada y Wilcoxon
    differences = values_a - values_b
    if sps.shapiro(differences).pvalue > significance and len(differences) >= 5:
        test = pg.ttest(values_a, values_b, paired=True, alternative="two-sided")
        test_name, statistic = "t de Student pareada", float(test["T"].iloc[0])
        p_value, detail = (
            float(test["p_val"].iloc[0]),
            f"cohen_d={test['cohen_d'].iloc[0]:.3f}",
        )
    else:
        test = pg.wilcoxon(values_a, values_b, alternative="two-sided")
        test_name, statistic = "Wilcoxon pareada", float(test["W_val"].iloc[0])
        p_value, detail = (
            float(test["p_val"].iloc[0]),
            f"r_biserial={test['RBC'].iloc[0]:.3f}",
        )
    note = interpret_comparison(a, b, delta, p_value, significance, better)
    note += f" ({detail})"
    note += " · potencia limitada con pocas semillas" if len(table) < 10 else ""
    return [
        {
            **base,
            "test": test_name,
            "estadistico": statistic,
            "p_valor": p_value,
            "ganador": winner_name(a, b, delta, better)
            if p_value < significance
            else "",
            "observaciones": note,
        }
    ]


# Función para comparar tres o más activaciones sobre las mismas semillas
def compare_many(
    metric: str,
    better: bool,
    table: pd.DataFrame,
    optimizer: str,
    augmented: bool,
    significance: float,
) -> list[dict]:
    activations = list(table.columns)
    # Test global pareado por semilla (Friedman) y ranking de rangos medios
    friedman = sps.friedmanchisquare(*[table[a].to_numpy() for a in activations])
    ranks = table.rank(axis=1, ascending=better).mean()
    base = {"metrica": metric, "optimizer": optimizer, "augmented": augmented}
    rows = [
        {
            **base,
            "activation_a": "Friedman (global)",
            "activation_b": "-",
            "test": f"Friedman ({len(activations)} grupos)",
            "estadistico": float(friedman.statistic),
            "p_valor": float(friedman.pvalue),
            "delta": np.nan,
            "ganador": ranks.idxmin(),
            "observaciones": (
                interpret_global(float(friedman.pvalue), significance)
                + f" Ranking: {' > '.join(ranks.sort_values().index)} (1° mejor)"
            ),
        }
    ]
    # Comparaciones por pares (Wilcoxon) con corrección de Bonferroni
    pairs = list(itertools.combinations(activations, 2))
    pvalues = []
    for pair_a, pair_b in pairs:
        values_a, values_b = table[pair_a].to_numpy(), table[pair_b].to_numpy()
        if np.array_equal(values_a, values_b):
            pvalues.append(1.0)
            continue
        pvalues.append(
            float(
                pg.wilcoxon(values_a, values_b, alternative="two-sided")["p_val"].iloc[
                    0
                ]
            )
        )
    reject, corrected = pg.multicomp(pvalues, alpha=significance, method="bonferroni")
    for (pair_a, pair_b), pvalue, p_corrected, rejected in zip(
        pairs, pvalues, corrected, reject
    ):
        delta = float(np.mean(table[pair_a]) - np.mean(table[pair_b]))
        rows.append(
            {
                **base,
                "activation_a": pair_a,
                "activation_b": pair_b,
                "test": f"Wilcoxon (+ Bonferroni α={significance:.2f})",
                "estadistico": np.nan,
                "p_valor": float(p_corrected),
                "delta": delta,
                "ganador": winner_name(pair_a, pair_b, delta, better)
                if rejected
                else "",
                "observaciones": interpret_comparison(
                    pair_a, pair_b, delta, float(p_corrected), significance, better
                ),
            }
        )
    return rows


# Función para comparar las funciones de activación imagen a imagen
# del mismo conjunto de prueba (McNemar para 2, Cochran para 3 o más)
def test_activation_by_image(runs: pd.DataFrame, significance: float) -> pd.DataFrame:
    rows = []
    for keys, group in runs.groupby(["optimizer", "augmented"], sort=True):
        optimizer, augmented = cast("tuple[str, bool]", keys)
        rows.extend(compare_by_image(optimizer, augmented, group, significance))
    return pd.DataFrame(rows)


# Función para generar las comparaciones por imagen de un grupo de corridas
def compare_by_image(
    optimizer: str, augmented: bool, group: pd.DataFrame, significance: float
) -> list[dict]:
    available = group[group["predictions_path"].notna()]
    activations = sorted(
        available["activation"].unique(),
        key=lambda activation: (activation != "relu", activation),
    )
    if len(activations) < 2:
        return []
    # Vector de aciertos (1) y fallos (0) por imagen para cada activación
    corrects: dict[str, np.ndarray] = {}
    for row in available.itertuples():
        with np.load(row.predictions_path) as data:
            corrects[row.activation] = np.asarray(data["y_pred"]) == np.asarray(
                data["y_true"]
            )
    n_images = len(next(iter(corrects.values())))
    rows = []
    # Test global para tres o más activaciones (McNemar generalizado)
    if len(activations) >= 3:
        long_table = (
            pd.DataFrame(corrects)
            .rename_axis("imagen")
            .reset_index()
            .melt(id_vars="imagen", var_name="activation", value_name="correct")
        )
        cochran = pg.cochran(
            data=long_table, dv="correct", within="activation", subject="imagen"
        )
        rows.append(
            {
                "metrica": "aciertos por imagen",
                "activation_a": "Cochran (global)",
                "activation_b": "-",
                "optimizer": optimizer,
                "augmented": augmented,
                "test": f"Cochran Q ({len(activations)} grupos, {n_images} imágenes)",
                "estadistico": float(cochran["Q"].iloc[0]),
                "p_valor": float(cochran["p_unc"].iloc[0]),
                "ganador": "",
                "observaciones": interpret_global(
                    float(cochran["p_unc"].iloc[0]), significance
                ),
            }
        )
    # Comparaciones por pares (McNemar exacta) con corrección de Bonferroni
    pairs = list(itertools.combinations(activations, 2))
    pvalues, counts = [], []
    for pair_a, pair_b in pairs:
        correct_a, correct_b = (
            corrects[pair_a].astype(bool),
            corrects[pair_b].astype(bool),
        )
        count_a = int(np.sum(correct_a & ~correct_b))  # A acierta y B falla
        count_b = int(np.sum(~correct_a & correct_b))  # A falla y B acierta
        counts.append((count_a, count_b))
        pvalues.append(
            float(sps.binomtest(min(count_a, count_b), count_a + count_b, 0.5).pvalue)
            if count_a + count_b > 0
            else 1.0
        )
    reject, corrected = pg.multicomp(pvalues, alpha=significance, method="bonferroni")
    for (pair_a, pair_b), (count_a, count_b), p_corrected, rejected in zip(
        pairs, counts, corrected, reject
    ):
        exact_test = f"McNemar exacta ({n_images} imágenes)"
        if len(pairs) > 1:
            exact_test += f" (+ Bonferroni α={significance:.2f})"
        same = count_a + count_b == 0
        rows.append(
            {
                "metrica": "aciertos por imagen",
                "activation_a": pair_a,
                "activation_b": pair_b,
                "optimizer": optimizer,
                "augmented": augmented,
                "test": exact_test,
                "estadistico": count_a - count_b,
                "p_valor": float(p_corrected),
                "ganador": (pair_a if count_a > count_b else pair_b)
                if rejected and not same
                else "",
                "observaciones": (
                    f"{pair_a} y {pair_b} acertaron en las mismas {n_images} imágenes"
                    if same
                    else interpret_mcnemar(
                        pair_a,
                        pair_b,
                        count_a,
                        count_b,
                        float(p_corrected),
                        significance,
                    )
                ),
            }
        )
    return rows


# Función para saber qué activación gana según el signo de la diferencia
def winner_name(a: str, b: str, delta: float, better: bool) -> str:
    if delta == 0:
        return ""
    return a if ((delta > 0) == better) else b


# Función para explicar en una línea una comparación entre dos activaciones
def interpret_comparison(
    a: str, b: str, delta: float, p: float, significance: float, better: bool
) -> str:
    if p >= significance:
        return (
            f"Sin evidencia de diferencia entre {a} y {b} (p={p:.4f} >= α={significance}): "
            "no se puede afirmar superioridad ni empate, la muestra no alcanza a distinguirlos"
        )
    winner, loser = (a, b) if (delta > 0) == better else (b, a)
    direction = "mayor es mejor" if better else "menor es mejor"
    return (
        f"Significativo (p={p:.4f} < α={significance}): {winner} supera a {loser} "
        f"(Δ={delta:+.4f}; {direction})"
    )


# Función para explicar en una línea la prueba global (Friedman / Cochran)
def interpret_global(p: float, significance: float) -> str:
    if p >= significance:
        return (
            f"Sin evidencia de que alguno de los grupos se comporte distinto "
            f"(p={p:.4f} >= α={significance}): se tratan como equivalentes"
        )
    return (
        f"Al menos uno de los grupos se comporta de forma distinta (p={p:.4f} < α={significance}): "
        "revisar las comparaciones por pares para saber cuál"
    )


# Función para explicar en una línea un test de McNemar por imagen
def interpret_mcnemar(
    a: str, b: str, count_a: int, count_b: int, p: float, significance: float
) -> str:
    detail = (
        f"{count_a} {'imagen' if count_a == 1 else 'imágenes'} donde {a} acierta "
        f"y {b} falla, {count_b} al revés"
    )
    if p >= significance:
        return f"Sin evidencia de diferencia entre {a} y {b} (p={p:.4f} >= α={significance}): {detail}"
    winner, loser = (a, b) if count_a > count_b else (b, a)
    return f"Significativo (p={p:.4f} < α={significance}): {winner} supera a {loser} — {detail}"


# Función para generar la observación técnica de una corrida individual
def interpret_run(row: pd.Series) -> str:
    notes = []
    loss, val_loss = row.get("loss", np.nan), row.get("val_loss", np.nan)
    if loss and val_loss / loss >= 5:
        notes.append(
            f"sobreajuste: val_loss {val_loss / loss:.1f}x mayor que train_loss"
        )
    if row["best_epoch"] <= 5:
        notes.append(
            f"convergió muy rápido (época {row['best_epoch']} de {row['total_epochs']})"
        )
    elif row["best_epoch"] == row["total_epochs"]:
        notes.append(
            f"cortado por máximo de épocas / EarlyStopping ({row['total_epochs']})"
        )
    val_accuracy = row.get("val_accuracy", np.nan)
    if val_accuracy >= 0.999:
        notes.append("val_accuracy saturada (diferencias finas no visibles aquí)")
    return " · ".join(notes) if notes else "convergencia normal"


# Función para dar formato legible y ancho fijo a una tabla del reporte
def framed_report(table: pd.DataFrame) -> str:
    framed = table.copy()
    if "augmented" in framed.columns:
        framed["augmented"] = framed["augmented"].map({True: "aug", False: "base"})
    text = framed.to_string(index=False, max_colwidth=90)
    return "\n".join("  " + line for line in text.splitlines())


# Función para escribir el CSV de corridas y el reporte legible
def write_stats(
    runs: pd.DataFrame,
    descriptives: pd.DataFrame,
    by_runs: pd.DataFrame,
    by_image: pd.DataFrame,
    top: pd.DataFrame,
    output: Path,
) -> None:
    # CSV: una fila por corrida con su observación técnica
    framed = runs.copy()
    framed["observaciones"] = framed.apply(interpret_run, axis=1)
    for _, group in framed.groupby(["activation", "optimizer", "augmented"]):
        best = group["val_loss"].idxmin()
        framed.loc[best, "observaciones"] += " · mejor corrida de su grupo"
    framed.to_csv(output / "stats.csv", index=False)

    # TXT: reporte legible con observaciones por fila
    lines = [
        "=" * 88,
        f" ANÁLISIS ESTADÍSTICO — {len(runs)} corridas (α = {SIGNIFICANCE})",
        "=" * 88,
        "",
        "--- Media / desviación / mín / máx por configuración -------------------------",
        framed_report(descriptives),
        "",
        "--- Comparación por corridas (pareado por semilla) ---------------------------",
        framed_report(by_runs),
        "",
        "--- Comparación por imagen del test (McNemar / Cochran) ----------------------",
        framed_report(by_image),
        "",
        "--- Top 3 modelos (ranking compuesto) ----------------------------------------",
        framed_report(top),
        "  Observación: score = promedio de los rangos (1° mejor) sobre test_accuracy,",
        "   test_f1, val_accuracy y val_loss (invertida, menor es mejor); un score menor",
        f"   indica el mejor modelo global entre las {len(runs)} corridas.",
        "--- Notas --------------------------------------------------------------------",
        " - Las semillas definen la división train/validación: las configuraciones con la",
        "   misma semilla comparten el mismo split y por eso las pruebas son pareadas.",
        " - Con pocas semillas (n=5) la potencia estadística es limitada: interpreta la",
        "   significancia junto al tamaño de efecto y los intervalos de confianza.",
        " - p >= α no demuestra que dos configuraciones sean iguales, solo que no hay",
        "   evidencia suficiente para afirmar que difieren con esta muestra.",
        "",
    ]
    with open(output / "stats.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


# Función para ejecutar el análisis estadístico completo de los experimentos
def run_analysis(
    model_root: Path = config.MODEL_ROOT_PATH,
    output: Path = config.MODEL_ROOT_PATH,
    significance: float = SIGNIFICANCE,
) -> None:
    runs = load_runs(model_root)
    if runs.empty:
        print(f"No se encontraron corridas completas en {model_root}")
        return
    descriptives = descriptive_report(runs, significance)
    by_runs = test_activation_by_runs(runs, significance)
    by_image = test_activation_by_image(runs, significance)
    top = top_models(runs)
    write_stats(runs, descriptives, by_runs, by_image, top, output)
