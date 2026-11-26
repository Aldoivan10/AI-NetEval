from config.settings import config
from util import aistats

from pathlib import Path

import csv
import keras.models
import numpy as np
import sys

# Evita que caracteres especiales rompan la salida cuando stdout no es UTF-8
# (por ejemplo al redirigir la salida en terminales de Windows con cp1252)
reconfigure = getattr(sys.stdout, "reconfigure", None)
if reconfigure is not None:
    try:
        reconfigure(errors="replace")
    except ValueError:
        pass

# Carpeta raíz donde se encuentran los modelos entrenados
root = config.MODEL_ROOT_PATH

# Líneas acumuladas para guardar el reporte en stats.txt
report: list[str] = []


# Función para imprimir una línea y acumularla en el reporte
def out(text: str = "") -> None:
    print(text)
    report.append(text)


# Función para dar formato a las estadísticas descriptivas
def fmt_stats(st: dict) -> str:
    mean = f"{st['media']:.4f}"
    std = f"± {st['desviacion_estandar']:.4f}" if st["desviacion_estandar"] else "± s/d"
    confidence = (
        f"IC95% [{st['intervalo_confianza_95'][0]:.4f}, {st['intervalo_confianza_95'][1]:.4f}]"
        if st["intervalo_confianza_95"]
        else "IC95% s/d"
    )
    return f"{mean} {std} [min {st['minimo']:.4f} | max {st['maximo']:.4f}] {confidence}"


# Función para agrupar las corridas de todas las carpetas por configuración
def collect_groups() -> dict[str, dict]:
    groups: dict[str, dict] = {}
    for folder in sorted(d for d in root.iterdir() if d.is_dir()):
        records = aistats.load_records(folder)
        # Se omiten las carpetas sin corridas registradas
        if not records["train"]:
            print(f"[Aviso] {folder.name}: sin corridas registradas, se omite")
            continue
        group_config = records["train"][0]["config"]
        key = aistats.config_key(group_config)
        group = groups.setdefault(key, {"runs": [], "tests": [], "folders": [], "config": group_config})
        group["runs"].extend(records["train"])
        group["tests"].extend(records["test"])
        group["folders"].append(folder)
    return groups


# Caché para no cargar dos veces el mismo modelo al calcular su costo
cost_cache: dict[str, dict | None] = {}


# Función para cargar el costo de un modelo guardado (FLOPs, parámetros y tamaño)
def load_cost(folder: Path) -> dict | None:
    if str(folder) in cost_cache:
        return cost_cache[str(folder)]
    model_file = folder / config.MODEL_NAME
    if model_file.exists():
        model = keras.models.load_model(model_file)
        cost = aistats.estimate_flops(model)
        cost["model_size_mb"] = round(model_file.stat().st_size / (1024 * 1024), 3)
        cost["params"] = int(model.count_params())
        cost_cache[str(folder)] = cost
        return cost
    # Sin .keras (borrado manual u omitido): se reconstruye el costo desde la
    # última corrida registrada, que guarda el costo de la arquitectura completa
    runs = [
        run
        for run in aistats.load_records(folder)["train"]
        if run.get("params") is not None
        and run.get("model_size_mb") is not None
        and run.get("macs_per_image") is not None
        and run.get("flops_per_image") is not None
    ]
    if not runs:
        cost_cache[str(folder)] = None
        return None
    run = runs[-1]
    cost = {
        "params": int(run["params"]),
        "model_size_mb": float(run["model_size_mb"]),
        "macs_per_image": int(run["macs_per_image"]),
        "flops_per_image": int(run["flops_per_image"]),
    }
    cost_cache[str(folder)] = cost
    return cost


# Función para extraer una métrica de todas las corridas de un grupo
def group_metric(group: dict, key: str) -> list[float]:
    return [run["metrics"][key] for run in group["runs"] if key in run["metrics"]]


# Función para promediar un campo numérico de una lista de registros
def mean_field(records: list[dict], key: str) -> float | None:
    values = [record[key] for record in records if record.get(key) is not None]
    return float(np.mean(values)) if values else None


# Función para imprimir el resumen estadístico por configuración
def print_summary(groups: dict[str, dict]) -> None:
    out("\n1) RESUMEN POR CONFIGURACIÓN (agrupa corridas entre semillas)")
    out("-" * 72)
    for key, group in groups.items():
        seeds = sorted({run["config"]["seed"] for run in group["runs"]})
        val_acc = aistats.descriptive_stats(group_metric(group, "val_accuracy"))
        out(
            f"\nConfiguración: {key}  "
            f"(n = {val_acc['n']} corridas en {len(group['folders'])} carpeta(s))"
        )
        out(f"  Semillas: {seeds}")
        out(f"  Val Accuracy: {fmt_stats(val_acc)}")
        if val_loss := group_metric(group, "val_loss"):
            out(f"  Val Loss:     {fmt_stats(aistats.descriptive_stats(val_loss))}")
        # La precisión de prueba solo se reporta si hay registros de evaluación
        if group["tests"]:
            test_accs = [record["test_accuracy"] for record in group["tests"]]
            out(
                f"  Precisión de prueba ({len(test_accs)} evaluacion(es)): "
                f"{fmt_stats(aistats.descriptive_stats(test_accs))}"
            )
            # Significancia del mejor registro frente al azar (1 entre n clases)
            test = group["tests"][-1]
            n_correct = round(test["test_accuracy"] * test["n_images"])
            p_value = aistats.binomial_vs_chance(
                n_correct, test["n_images"], test["n_classes"]
            )
            label = "significativa" if p_value < aistats.ALPHA else "no significativa"
            out(f"  Significancia frente al azar (binomial): p = {p_value:.2e} ({label})")


# Función para imprimir el detalle de corridas y el costo computacional por carpeta
def print_costs(groups: dict[str, dict]) -> None:
    out("\n2) COSTO COMPUTACIONAL (por carpeta de modelo)")
    out("-" * 72)
    for key, group in groups.items():
        out(f"\nConfiguración: {key}")
        for folder in group["folders"]:
            cost = load_cost(folder)
            if cost:
                out(
                    f"  {folder.name}: {cost['params']:,} parámetros | {cost['model_size_mb']:.2f} MB | "
                    f"{cost['macs_per_image']:,} MACs/imagen | {cost['flops_per_image']:,} FLOPs/imagen"
                )
            else:
                out(f"  {folder.name}: modelo no encontrado")
        out("  Corridas de entrenamiento:")
        for run in group["runs"]:
            metrics = run["metrics"]
            if run.get("legacy"):
                time_text = "tiempo s/d (corrida previa sin registro de tiempos)"
            else:
                epoch_avg = np.mean(run["epoch_times_s"]) if run["epoch_times_s"] else 0.0
                time_text = (
                    f"{run['total_time_s']:.1f} s total, {run['epochs_trained']} épocas, "
                    f"{epoch_avg:.2f} s/época"
                )
            out(
                f"    seed {run['config']['seed']} (época {metrics.get('epoch', 's/d')}"
                f"/{metrics.get('total_epochs', 's/d')}): "
                f"val_acc {metrics.get('val_accuracy', float('nan')):.4f} | "
                f"val_loss {metrics.get('val_loss', float('nan')):.4f} | {time_text}"
            )
        # Mediciones de costo de inferencia si existen evaluaciones en prueba
        for test in group["tests"]:
            hardware = test["hardware"].get("gpu") or "CPU"
            out(
                f"    test del {test.get('timestamp', 's/d')}: acc {test['test_accuracy']:.4f} | "
                f"{test['inference_ms_per_image']} ms/imagen ({test['throughput_images_per_s']} img/s) | "
                f"{test['n_images']} imágenes | {hardware}"
            )


# Función para guardar el reporte en stats.txt y el resumen en stats.csv
def save_report(groups: dict[str, dict]) -> None:
    with open(root / "stats.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(report) + "\n")
    with open(root / "stats.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "configuracion",
                "n_corridas",
                "val_accuracy_media",
                "val_accuracy_desv_est",
                "val_accuracy_min",
                "val_accuracy_max",
                "val_accuracy_ic95_inf",
                "val_accuracy_ic95_sup",
                "val_loss_media",
                "val_loss_desv_est",
                "precision_prueba_media",
                "parametros",
                "modelo_mb",
                "macs_por_imagen",
                "flops_por_imagen",
                "entrenamiento_total_s_media",
                "epocas_media",
                "inferencia_ms_imagen_media",
            ]
        )
        for key, group in groups.items():
            val_acc = aistats.descriptive_stats(group_metric(group, "val_accuracy"))
            val_loss = aistats.descriptive_stats(group_metric(group, "val_loss"))
            test_accs = [record["test_accuracy"] for record in group["tests"]]
            # El costo de la arquitectura es el mismo para todas las semillas:
            # se toma la primera carpeta que tenga el modelo guardado
            cost = next(
                (cost for cost in (load_cost(folder) for folder in group["folders"]) if cost),
                None,
            )
            # Se promedian una sola vez para redondearlas solo si existen
            train_time = mean_field(group["runs"], "total_time_s")
            epochs = mean_field(group["runs"], "epochs_trained")
            inference = mean_field(group["tests"], "inference_ms_per_image")
            writer.writerow(
                [
                    key,
                    val_acc["n"],
                    round(val_acc["media"], 4),
                    round(val_acc["desviacion_estandar"], 4) if val_acc["desviacion_estandar"] else "",
                    round(val_acc["minimo"], 4),
                    round(val_acc["maximo"], 4),
                    round(val_acc["intervalo_confianza_95"][0], 4) if val_acc["intervalo_confianza_95"] else "",
                    round(val_acc["intervalo_confianza_95"][1], 4) if val_acc["intervalo_confianza_95"] else "",
                    round(val_loss["media"], 4),
                    round(val_loss["desviacion_estandar"], 4) if val_loss["desviacion_estandar"] else "",
                    round(float(np.mean(test_accs)), 4) if test_accs else "",
                    cost["params"] if cost else "",
                    cost["model_size_mb"] if cost else "",
                    cost["macs_per_image"] if cost else "",
                    cost["flops_per_image"] if cost else "",
                    round(train_time, 2) if train_time is not None else "",
                    round(epochs, 1) if epochs is not None else "",
                    round(inference, 4) if inference is not None else "",
                ]
            )


# Función para comparar estadísticamente dos configuraciones
def compare(folder_a: Path, folder_b: Path) -> None:
    records_a = aistats.load_records(folder_a)
    records_b = aistats.load_records(folder_b)
    if not records_a["train"] or not records_b["train"]:
        out("Una de las carpetas no tiene corridas registradas")
        out()
        return

    out("=" * 72)
    out(f"COMPARACIÓN: {folder_a.name}  vs  {folder_b.name}")
    out("=" * 72)

    # Precisión de validación de cada corrida de cada configuración
    vals_a = [run["metrics"]["val_accuracy"] for run in records_a["train"] if "val_accuracy" in run["metrics"]]
    vals_b = [run["metrics"]["val_accuracy"] for run in records_b["train"] if "val_accuracy" in run["metrics"]]

    out("\nEstadísticas descriptivas (Val Accuracy)")
    out(f"  A ({folder_a.name}): {fmt_stats(aistats.descriptive_stats(vals_a))}")
    out(f"  B ({folder_b.name}): {fmt_stats(aistats.descriptive_stats(vals_b))}")

    if len(vals_a) >= 2 and len(vals_b) >= 2:
        # Varias corridas por configuración: t de Welch o Mann-Whitney U
        result = aistats.compare_runs(vals_a, vals_b)
        out(f"\nPrueba aplicada: {result['prueba']} (corridas independientes)")
        out(f"  Diferencia de medias (A - B): {result['diferencia_medias']:+.4f}")
        if "intervalo_confianza_dif_95" in result:
            interval = result["intervalo_confianza_dif_95"]
            out(f"  IC 95% de la diferencia: [{interval[0]:+.4f}, {interval[1]:+.4f}]")
        out(f"  Estadístico: {result['estadistico']:.4f} | p-valor: {result['p_valor']:.4g}")
        out(f"  Tamaño del efecto: {result['tamano_efecto']:+.4f}")
        if result["significativo"]:
            better = "A" if result["diferencia_medias"] > 0 else "B"
            out(f"-> Diferencia estadísticamente significativa (p < {aistats.ALPHA}): {better} obtiene mejor Val Accuracy")
        else:
            out(f"-> Sin diferencia significativa (p >= {aistats.ALPHA}): no se puede afirmar que una configuración sea mejor")
    elif (folder_a / config.PREDICTIONS_FILE).exists() and (folder_b / config.PREDICTIONS_FILE).exists():
        # Una corrida por configuración: McNemar sobre el mismo conjunto de prueba
        npz_a = np.load(folder_a / config.PREDICTIONS_FILE)
        npz_b = np.load(folder_b / config.PREDICTIONS_FILE)
        if not np.array_equal(npz_a["y_true"], npz_b["y_true"]):
            out("\n[Advertencia] Los modelos no evaluaron el mismo conjunto de prueba")
        result = aistats.mcnemar_test(
            npz_a["y_true"], npz_a["y_pred"], npz_b["y_true"], npz_b["y_pred"]
        )
        acc_a = float(np.mean(npz_a["y_true"] == npz_a["y_pred"]))
        acc_b = float(np.mean(npz_b["y_true"] == npz_b["y_pred"]))
        out(f"\nPrueba aplicada: McNemar ({len(npz_a['y_true'])} imágenes compartidas)")
        out(f"  Precisión de prueba: A {acc_a:.4f} vs B {acc_b:.4f}")
        out(
            f"  Casos discordantes: A acierta/B falla = {result['b_acierta_a_falla_b']} | "
            f"A falla/B acierta = {result['c_falla_a_acierta_b']}"
        )
        out(
            f"  Estadístico chi2 (corregido): {result['estadistico']:.4f} | "
            f"p-valor exacto: {result['p_valor_exacto']:.4g} | p-valor chi2: {result['p_valor_chi2']:.4g}"
        )
        if result["significativo"]:
            better = "A" if acc_a > acc_b else "B"
            out(f"-> Diferencia estadísticamente significativa (p < {aistats.ALPHA}): {better} es el mejor modelo")
        else:
            out(f"-> Sin diferencia significativa (p >= {aistats.ALPHA}): no se puede afirmar que un modelo sea mejor")
    else:
        out("\nNo hay datos suficientes para comparar las dos carpetas:")
        out("- Con 1 corrida por configuración: ejecuta train.py y luego test.py en ambas")
        out("  para generar predictions.npz y poder aplicar McNemar.")
        out("- Para comparar distribuciones se requieren al menos 2 corridas por carpeta.")
    out()


# Función para ejecutar el análisis (solo al correr el script directamente)
def main() -> None:
    if not root.exists():
        print(f"No se encontró la carpeta de modelos: {root.resolve()}")
        sys.exit(0)

    if len(sys.argv) >= 3:
        # Comparación entre dos carpetas de modelos
        compare(root / sys.argv[1], root / sys.argv[2])
    else:
        # Análisis agregado de todas las configuraciones
        groups = collect_groups()
        if not groups:
            print(f"No se encontraron modelos con corridas en {root.resolve()}")
            sys.exit(0)
        print_summary(groups)
        print_costs(groups)
        save_report(groups)
        print()
        print(f"Reporte guardado en: {(root / 'stats.txt').resolve()} y {(root / 'stats.csv').resolve()}")


# ===============  Ejecución del script  ===============

if __name__ == "__main__":
    main()
