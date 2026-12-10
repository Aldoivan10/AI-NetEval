from config.settings import config
from util import aistats

import argparse
import os
import subprocess
import sys


# ===== Definición del lote de experimentos =====
# Se recomiendan al menos 5 semillas por configuración para el respaldo estadístico.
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
def build_env(experiment: dict, seed: int) -> dict[str, str]:
    return dict(
        os.environ,
        SEED=str(seed),
        ACTIVATION_FUNCTION=experiment["activation"],
        OPTIMIZER=experiment["optimizer"],
        DATA_AUGMENTED=str(experiment["data_augmented"]).lower(),
    )


# Función para ejecutar train.py o test.py como subproceso de una corrida
def run_step(script: str, env: dict[str, str]) -> int:
    return subprocess.run(
        [sys.executable, f"./src/{script}.py"],
        cwd=config.MODEL_ROOT_PATH.parent,
        env=env,
    ).returncode


# Función para ejecutar el lote completo de experimentos y el análisis final
def main():
    # "all": entrena y evalúa todas las corridas y luego analiza;
    # "stats": solo ejecuta el análisis estadístico sobre las corridas ya existentes
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="all", choices=["all", "stats"])
    arguments = parser.parse_args()

    if arguments.mode == "stats":
        aistats.run_analysis(config.MODEL_ROOT_PATH)
        return 0

    for seed in SEEDS:
        for experiment in EXPERIMENTS:
            env = build_env(experiment, seed)
            print(
                "=" * 88
                + f"\n{seed} - {experiment['activation']} - {experiment['optimizer']}{' - Augmented' if experiment['data_augmented'] else ''}\n"
                + "=" * 88
            )
            run_step("train", env)
            run_step("test", env)

    # Análisis estadístico al finalizar las corridas
    aistats.run_analysis(config.MODEL_ROOT_PATH)


# ===============  Ejecución del script  ===============
if __name__ == "__main__":
    sys.exit(main())
