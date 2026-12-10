from typing import Annotated
from pathlib import Path
from pydantic_settings import BaseSettings, NoDecode
from functools import cached_property
from pydantic import computed_field, BeforeValidator
from keras.optimizers import Adam, AdamW, SGD, Optimizer


def parse_comma_list(v: str | tuple):
    if isinstance(v, str):
        return [item.strip() for item in v.split(",") if item.strip()]
    return v


CommaSeparatedList = Annotated[list[str], NoDecode, BeforeValidator(parse_comma_list)]


class Settings(BaseSettings):
    ACTIVATION_FUNCTION: str = "relu"
    DATA_AUGMENTED: bool = False
    MODEL_ROOT_PATH: Path = Path("model")
    MODEL_NAME: str = "best_model.keras"
    JUST_TEST_DATASET: bool = True
    # Archivo JSON donde se registran las métricas de cada corrida en formato legible por máquina
    METRICS_FILE: str = "metrics.json"
    # Archivo donde se guardan las predicciones por imagen (y_true/y_pred) para la prueba de McNemar
    PREDICTIONS_FILE: str = "predictions.npz"
    SRC_PATH: Path = Path("images")
    # Ancho x Alto para normalizar los exámenes escaneados
    IMG_SIZE: tuple[int, int] = (1128, 1226)
    # Tamaño mínimo de los recuadros de las respuestas
    IMG_CONTOUR_TARGET_SIZE: int = 600
    # Semilla aleatoria para controlar la mezcla de los datos y la división entre conjuntos
    SEED: int = 123
    # Nivel de significancia de los test estadísticos (0.05 = 5% de riesgo de falso positivo)
    SIGNIFICANCE_LEVEL: float = 0.05
    OPTIMIZER: str = "adam"
    METRICS: CommaSeparatedList = ["accuracy"]
    # Número máximo de épocas del entrenamiento (EarlyStopping puede cortar antes)
    EPOCHS: int = 50

    @computed_field
    @cached_property
    def TRAIN_PATH(self) -> Path:
        return self.SRC_PATH / "Train"

    @computed_field
    @cached_property
    def TEST_PATH(self) -> Path:
        return self.SRC_PATH / "Test"

    @computed_field
    @cached_property
    def MODEL_FOLDER_NAME(self) -> str:
        return f"{self.SEED}_{self.ACTIVATION_FUNCTION}{'_augmented' if self.DATA_AUGMENTED else ''}_{self.OPTIMIZER}"

    @computed_field
    @cached_property
    def MODEL_PATH(self) -> Path:
        path = self.MODEL_ROOT_PATH / self.MODEL_FOLDER_NAME
        path.mkdir(parents=True, exist_ok=True)
        return path.resolve()

    @computed_field
    @cached_property
    def MODEL(self) -> Path:
        return self.MODEL_PATH / self.MODEL_NAME

    @computed_field
    @cached_property
    def BUILD_OPTIMIZER(self) -> Optimizer:
        match self.OPTIMIZER:
            case "adam":
                """  Ajusta tasas de aprendizaje de forma adaptativa por parámetro combinando momentos, siendo una opción general frecuente para convergencia """
                return Adam()
            case "adamw":
                """  Ideal si la CNN tiende a memorizar los datos de entrenamiento y necesitas mejor generalización """
                return AdamW()
            case "sgd":
                """  Actualiza los parámetros paso a paso en dirección opuesta al gradiente; puede apoyarse en momentum para acelerar y suavizar el avance. """
                # La inercia (0.9) le permite cruzar zonas planas y escapar de mínimos locales pobres.
                # "Mira hacia adelante" antes de dar el paso, frenando a tiempo para no pasarse del mínimo óptimo.
                return SGD(momentum=0.9, nesterov=True)
            case _:
                return Adam()

    model_config = {"env_file": ".env.local"}


config = Settings()
