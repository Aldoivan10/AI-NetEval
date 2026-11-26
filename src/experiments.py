from config.settings import Settings, config
from stats import collect_groups, fmt_stats
from util import aistats

from pathlib import Path
from typing import Any

import json
import os
import subprocess
import sys
import time

# Evita que caracteres especiales rompan la salida cuando stdout no es UTF-8
# (por ejemplo al redirigir la salida en terminales de Windows con cp1252)
reconfigure = getattr(sys.stdout, "reconfigure", None)
if reconfigure is not None:
    try:
        reconfigure(errors="replace")
    except ValueError:
        pass

# Carpeta raíz del proyecto (donde viven .env.local y los scripts)
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# ===== Definición del lote de experimentos (edítala aquí o pásala con --plan) =====
# Cada experimento es una configuración y cada seed genera una corrida independiente
# con su propia carpeta {SEED}_{activation}{_augmented}_{optimizer}. Se recomiendan
# al menos 5 semillas por configuración para el respaldo estadístico.
SEEDS = [1, 2, 3, 4, 5]
EXPERIMENTS = [
    {"activation": "relu", "optimizer": "adam", "data_augmented": False},
    {"activation": "relu", "optimizer": "adamw", "data_augmented": False},
    {"activation": "relu", "optimizer": "sgd", "data_augmented": False},
    {"activation": "relu", "optimizer": "adam", "data_augmented": True},
    {"activation": "relu", "optimizer": "adamw", "data_augmented": True},
    {"activation": "relu", "optimizer": "sgd", "data_augmented": True},
    {"activation": "mish", "optimizer": "adam", "data_augmented": False},
    {"activation": "mish", "optimizer": "adamw", "data_augmented": False},
    {"activation": "mish", "optimizer": "sgd", "data_augmented": False},
    {"activation": "mish", "optimizer": "adam", "data_augmented": True},
    {"activation": "mish", "optimizer": "adamw", "data_augmented": True},
    {"activation": "mish", "optimizer": "sgd", "data_augmented": True},
]


# Función para construir las variables de entorno de una corrida
# (pydantic-settings da prioridad a las variables sobre el archivo .env.local,
# por lo que no es necesario modificar el archivo entre corridas)
def build_env(experiment: dict, seed: int) -> dict[str, str]:
    return dict(
        os.environ,
        SEED=str(seed),
        ACTIVATION_FUNCTION=experiment["activation"],
        OPTIMIZER=experiment["optimizer"],
        DATA_AUGMENTED=str(experiment["data_augmented"]).lower(),
    )


# Función para obtener la carpeta y el estado de una corrida (reanudación)
def run_state(experiment: dict, seed: int) -> dict:
    settings = Settings(
        SEED=seed,
        ACTIVATION_FUNCTION=experiment["activation"],
        OPTIMIZER=experiment["optimizer"],
        DATA_AUGMENTED=experiment["data_augmented"],
    )
    # Se usa el nombre de la carpeta sin crearla (Settings.MODEL_PATH la crearía;
    # así una corrida pendiente no deja un folder vacío)
    folder = settings.MODEL_ROOT_PATH / settings.MODEL_FOLDER_NAME
    records = aistats.load_records(folder)
    return {
        "folder": folder,
        "trained": bool(records["train"]),
        "tested": bool(records["test"]),
    }


# Función para ejecutar train.py o test.py como subproceso de una corrida
def run_step(script: str, experiment: dict, seed: int) -> int:
    return subprocess.run(
        [sys.executable, str(SRC / script)],
        env=build_env(experiment, seed),
        cwd=ROOT,
    ).returncode


# Función para calcular el ranking de configuraciones y el mejor modelo individual
def report_best() -> list[str]:
    lines: list[str] = []

    def out(text: str = "") -> None:
        print(text)
        lines.append(text)

    groups = collect_groups()
    if not groups:
        out("No hay corridas registradas para el veredicto")
        return lines

    # Ranking por precisión de prueba (o Val Accuracy si el grupo todavía no
    # tiene evaluaciones en prueba). Las medias deciden el ranking.
    ranking: list[dict] = []
    candidates: list[dict] = []
    for key, group in groups.items():
        test_accs = [test["test_accuracy"] for test in group["tests"]]
        val_accs = [
            run["metrics"]["val_accuracy"]
            for run in group["runs"]
            if "val_accuracy" in run["metrics"]
        ]
        if test_accs:
            values, metric = test_accs, "Precisión de prueba"
        elif val_accs:
            values, metric = val_accs, "Val Accuracy"
        else:
            continue
        ranking.append(
            {
                "key": key,
                "config": group["config"],
                "metric": metric,
                "values": values,
                "st": aistats.descriptive_stats(values),
            }
        )
        # Candidatos a mejor modelo individual dentro de las carpetas del grupo
        for folder in group["folders"]:
            records = aistats.load_records(folder)
            for test in records["test"]:
                # Los registros de prueba antiguos no guardan la configuración:
                # la semilla se recupera desde el nombre de la carpeta
                seed = test.get("config", {}).get("seed")
                if seed is None:
                    seed = aistats.parse_folder_config(folder.name)["seed"]
                candidates.append(
                    {
                        "folder": folder.name,
                        "seed": seed,
                        "metric": "Precisión de prueba",
                        "value": test["test_accuracy"],
                    }
                )
            for run in records["train"]:
                if "val_accuracy" in run["metrics"]:
                    candidates.append(
                        {
                            "folder": folder.name,
                            "seed": run["config"]["seed"],
                            "metric": "Val Accuracy",
                            "value": run["metrics"]["val_accuracy"],
                        }
                    )

    if not ranking:
        out("No hay corridas registradas para el veredicto")
        return lines

    ranking.sort(key=lambda row: row["st"]["media"], reverse=True)

    out("=" * 72)
    out("VEREDICTO DEL EXPERIMENTO")
    out("=" * 72)
    out("\nRANKING DE CONFIGURACIONES")
    for index, row in enumerate(ranking):
        out(f"  {index + 1}. {row['key']} ({row['metric']})")
        out(f"     {fmt_stats(row['st'])}")

    # Respaldo estadístico: ¿el ganador supera significativamente al segundo lugar?
    if len(ranking) >= 2 and ranking[0]["st"]["n"] >= 2 and ranking[1]["st"]["n"] >= 2:
        result = aistats.compare_runs(ranking[0]["values"], ranking[1]["values"])
        out(f"\nSIGNIFICANCIA DEL GANADOR FRENTE AL SEGUNDO LUGAR ({result['prueba']})")
        out(
            f"  Diferencia de medias: {result['diferencia_medias']:+.4f} | "
            f"p-valor: {result['p_valor']:.4g} | efecto: {result['tamano_efecto']:+.4f}"
        )
        if result["significativo"]:
            out(
                f"-> {ranking[0]['key']} es significativamente mejor (p < {aistats.ALPHA})"
            )
        else:
            out(
                f"-> Empate estadístico (p >= {aistats.ALPHA}) entre {ranking[0]['key']} y {ranking[1]['key']}"
            )
    elif len(ranking) >= 2:
        out(
            "\nCon menos de 2 corridas en alguna de las dos primeras configuraciones "
            "no se puede evaluar la significancia de la ventaja"
        )

    # Mejor modelo individual (la mejor media no siempre viene del mejor modelo suelto)
    test_candidates = [
        candidate
        for candidate in candidates
        if candidate["metric"] == "Precisión de prueba"
    ]
    winner = (
        max(test_candidates or candidates, key=lambda c: c["value"])
        if candidates
        else None
    )
    if winner:
        out("\nMEJOR MODELO INDIVIDUAL")
        out(
            f"  {winner['folder']} (seed {winner['seed']}) | {winner['metric']}: {winner['value']:.4f}"
        )
        out(
            f"  El modelo entrenado se conserva en esa carpeta ({config.MODEL_NAME}) para usarlo con main.py"
        )

    # Receta para reproducir (o volver a entrenar) la configuración ganadora
    best = ranking[0]["config"]
    out("\nCONFIGURACIÓN GANADORA (.env.local)")
    out(f"  ACTIVATION_FUNCTION={best['activation']}")
    out(f"  OPTIMIZER={best['optimizer']}")
    out(f"  DATA_AUGMENTED={'true' if best['data_augmented'] else 'false'}")
    if winner:
        out(f"  SEED={winner['seed']}")
    return lines


# Función para ejecutar el lote completo de experimentos y el análisis final
def main() -> int:
    argv = sys.argv[1:]
    dry_run = "--dry" in argv
    # La bandera --plan toma la ruta del JSON como argumento siguiente
    plan_file = None
    if "--plan" in argv:
        position = argv.index("--plan")
        if position + 1 >= len(argv):
            print("--plan requiere la ruta de un archivo JSON")
            return 1
        plan_file = argv[position + 1]
    elif argv:
        # Compatibilidad: una ruta pasada sin bandera se interpreta como plan
        plan_file = argv[0]
    if plan_file:
        with open(plan_file, encoding="utf-8") as file:
            plan: dict[str, Any] = json.load(file)
        seeds = [int(seed) for seed in plan["seeds"]]
        experiments_plan = [
            {
                "activation": exp["activation"],
                "optimizer": exp["optimizer"],
                "data_augmented": bool(exp["data_augmented"]),
            }
            for exp in plan["experiments"]
        ]
    else:
        seeds, experiments_plan = SEEDS, EXPERIMENTS

    total = len(experiments_plan) * len(seeds)
    print(
        f"Lote de experimentos: {len(experiments_plan)} configuración(es) × {len(seeds)} semilla(s) "
        f"= {total} corrida(s)" + (" [dry]" if dry_run else "")
    )

    index = 0
    completed = skipped = 0
    failures: list[str] = []
    start = time.perf_counter()
    for experiment in experiments_plan:
        for seed in seeds:
            index += 1
            state = run_state(experiment, seed)
            label = f"{state['folder'].name} (seed {seed})"
            if state["trained"] and state["tested"]:
                # Reanudación: la corrida ya tiene sus datos registrados
                print(
                    f"[Corrida {index}/{total}] {label}: completa, se omite (reanudación)"
                )
                skipped += 1
                continue
            if dry_run:
                pending = (
                    "solo test (falta evaluar en prueba)"
                    if state["trained"]
                    else "entrenamiento + test"
                )
                print(f"[Corrida {index}/{total}] {label}: pendiente -> {pending}")
                continue
            try:
                if not state["trained"]:
                    print(f"[Corrida {index}/{total}] {label}: entrenando...")
                    if run_step("train.py", experiment, seed) != 0:
                        raise RuntimeError("train.py terminó con error")
                print(f"[Corrida {index}/{total}] {label}: evaluando en prueba...")
                if run_step("test.py", experiment, seed) != 0:
                    raise RuntimeError("test.py terminó con error")
                completed += 1
            except (RuntimeError, OSError) as error:
                print(f"[Error] {label}: {error}")
                failures.append(label)
    elapsed = time.perf_counter() - start
    print(
        f"\nLote finalizado: {completed} corrida(s) ejecutada(s), {skipped} omitida(s) por reanudación, "
        f"{len(failures)} con error. Tiempo total: {elapsed / 60:.1f} min"
    )

    if dry_run:
        # En modo --dry solo se muestra el plan, sin entrenar ni analizar
        return 0
    if failures:
        print(
            f"Corridas con error: {', '.join(failures)} — corrige el problema y vuelve a "
            "ejecutar el lote (las corridas completas se reanudan/saltan)"
        )
        return 1

    # Análisis final: reporte completo de stats.py + veredicto
    print("\n=== ANÁLISIS FINAL ===")
    subprocess.run([sys.executable, str(SRC / "stats.py")], cwd=ROOT)
    lines = report_best()
    report_file = config.MODEL_ROOT_PATH / "best_model.txt"
    with open(report_file, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print(f"\nVeredicto guardado en: {report_file.resolve()}")
    return 0


# ===============  Ejecución del script  ===============

if __name__ == "__main__":
    sys.exit(main())
