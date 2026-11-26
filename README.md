# AI-NetEval

Desarrollo de una red neuronal convolucional para obtener las respuestas de un examen y poder calificarlo. El archivo `Identificación de Respuestas.pdf` contiene toda la explicación, si les ha gustado el proyecto, dar estrellita :D.

## Instalación

### **UV**

El proyecto esta creado con el gestor de dependencias `uv`, si lo usas solo requieres ejecutar el comando:

```bash
uv sync
```

### **Vanilla**

Las dependencias también se encuentra en el archivo `requirements.txt` si es que no usas ningún gestor de dependencias. Para instalarlas, ejecuta el siguiente comando:

```bash
pip install -r requirements.txt
```

## Estructura

**_Carpeta images:_** La carpeta images contiene las imágenes de entrenamiento y prueba. Cada carpeta tiene un conjunto de imágenes organizadas en subcarpetas, con el nombre de la clase a la que pertenecen.

**_Carpeta model:_** La carpeta model contiene los modelos entrenados. Cada modelo se guarda en una carpeta nombrada en camelcase con la siguiente estructura: _semilla_, _nombre de la función de activación_, _aumento de datos_ (si es true se pone _"augmented"_) y _optimizador_ (`{seed}_{function}_{augmented}?_{optimizer}`),. Además, cada carpeta tiene un archivo summary.txt con la estructura del modelo y un archivo history.json con el historial de entrenamiento.

**_Carpeta util:_** La carpeta util contiene las funciones que se utilizan en el proyecto:

- `aitest.py:` contiene funciones que sirven únicamente para mostrar imágenes y resultados mientras se entrena el modelo. No son funciones críticas para el desarrollo, pero sí para poder ir analizando los resultados obtenidos.

- `aiutil.py:` contiene funciones para cargar imágenes, transformarlas, etc. Todo lo relacionado con lo necesario para el desarrollo del proyecto.

- `aistats.py:` contiene funciones para el análisis estadístico de resultados y el costo computacional: estadísticas descriptivas (media, desviación estándar, mínimo, máximo e intervalo de confianza), pruebas de significancia (binomial frente al azar, McNemar, t de Welch, Mann-Whitney U), cálculo de FLOPs por inferencia, registro de métricas en formato JSON (`metrics.json`) y medición de tiempos de entrenamiento e inferencia.

## Uso

- `.env.local` es el archivo donde se asignan las configuraciones iniciales:

```
ACTIVATION_FUNCTION # Función de activación que usará el modelo en el entrenamiento
DATA_AUGMENTED # Indicar si se usará el aumento de datos
MODEL_ROOT_PATH # Ruta donde se guardará el modelo y sus datos
SRC_PATH # Ruta donde se encuentran las imágenes tanto de entrenamiento como de prueba
MODEL_NAME # Nombre que tendrá el modelo
IMG_SIZE # Medida estandar para los exámenes escaneados (si no se cumple se redimencionan)
IMG_CONTOUR_TARGET_SIZE # Alto mínimo que tiene un recuadro con respuestas en el exámen escaneado
EPOCHS # Número máximo de épocas del entrenamiento (EarlyStopping puede terminarlo antes si deja de mejorar)
SEED # Semilla aleatoria para controlar la mezcla de los datos y la división entre conjuntos
OPTIMIZER # Optimizador utilizado para compilar la red neuronal, se recomienda adam para efectos practicos, y usar sgd/adamw para tratar de mejorar la red
METRICS # Métricas de evaluación de la red, [accuracy] si las clases tienen una cantidad similar de imágenes, [Precision, Recall y AU] Si tienes clases desbalanceadas (por ejemplo, 95% de imágenes sanas y 5% con anomalías)
METRICS_FILE # Archivo JSON donde src/train.py y src/test.py registran las métricas de cada corrida en formato legible por máquina (lo consume src/stats.py para el análisis estadístico)
PREDICTIONS_FILE # Archivo NPZ donde src/test.py guarda las predicciones por imagen (y_true/y_pred), necesarias para la prueba de McNemar en src/stats.py
```

- `dataset.py` es el archivo para crear un dataset a partir de la imagen de un examen contestado por una persona.

- `train.py` es el archivo para entrenar un modelo. Este archivo se encarga de cargar los datos, crear el modelo, compilarlo, entrenarlo y guardarlo.

- `main.py` es el archivo para utilizar un modelo ya entrenado. Este archivo se encarga de cargar el modelo, crear un dataset de prueba y hacer predicciones.

- `experiments.py` es el archivo para ejecutar en lote el protocolo de entrenamientos (semillas × configuraciones) y obtener el análisis con el veredicto del mejor modelo al finalizar. Su uso se explica en la sección **Lote de experimentos**.

- `history.py` es el archivo para visualizar el historial de entrenamiento de un modelo. Su función es analizar el comportamiento del modelo durante el entrenamiento. Para ejecutar el código, es necesario pasar como argumento el nombre del modelo que se desea visualizar (que esté dentro de la carpeta model). Si no se le agrega ningún parámetro, usará el modelo definido en .env. Ejemplo:

```bash
uv run src/history.py # por defecto usaría el modelo definido en .env

o

python src/history.py # por defecto usaría el modelo definido en .env
```

```bash
uv run src/history.py mish

o

python src/history.py mish
```

### **Análisis estadístico y costo computacional**

- `src/stats.py` analiza las corridas registradas por `src/train.py` y `src/test.py`. Sin argumentos, agrupa todas las carpetas de `model/` por configuración (uniendo corridas entre semillas) y reporta la media, la desviación estándar, el mínimo, el máximo y un intervalo de confianza del 95 % de cada métrica, más el costo computacional (parámetros, tamaño del modelo, MACs/FLOPs por imagen, tiempos de entrenamiento y de inferencia). El reporte se guarda en `model/stats.txt` y `model/stats.csv`:

```bash
uv run src/stats.py # por defecto analiza todas las carpetas de model

o

python src/stats.py # por defecto analiza todas las carpetas de model
```

- Con dos argumentos compara estadísticamente dos configuraciones: si cada carpeta tiene varias corridas (se recomiendan al menos 5 semillas por configuración) aplica la t de Welch o Mann-Whitney U según su normalidad; si cada carpeta tiene una sola corrida y sus predicciones por imagen (`predictions.npz`, generadas por `src/test.py`), aplica la prueba de McNemar. El resultado indica el p-valor y si la diferencia es significativa (p < 0.05):

```bash
uv run src/stats.py 123_relu_adam 456_relu_adam

o

python src/stats.py 123_relu_adam 456_relu_adam
```

- Cada entrenamiento registra una entrada en `model/<modelo>/metrics.json` con las métricas del mejor modelo, el tiempo por época y total, el número de parámetros, el costo de la arquitectura (MACs/FLOPs, que no dependen del `.keras`) y el hardware utilizado. Cada evaluación en prueba agrega la precisión, el tiempo de inferencia (ms/imagen y throughput) y guarda `model/<modelo>/predictions.npz` con las predicciones por imagen, necesarias para la prueba de McNemar entre modelos. Las corridas antiguas que solo tengan `summary.txt` también se pueden analizar: se extraen sus bloques de métricas directamente del texto.

### **Lote de experimentos**

- `src/experiments.py` ejecuta el protocolo completo de entrenamientos de forma automática: recorre las configuraciones (`EXPERIMENTS`) y semillas (`SEEDS`) definidas al inicio del archivo y, por cada corrida, lanza `src/train.py` y `src/test.py` sobrescribiendo las variables de configuración en el entorno (sin modificar `.env.local`). Al terminar, ejecuta el análisis de `src/stats.py` y genera `model/best_model.txt` con el ranking de configuraciones por precisión (respaldado con la prueba de significancia entre el ganador y el segundo lugar) y el mejor modelo individual.

```bash
uv run src/experiments.py # ejecuta el plan definido en el archivo (SEEDS y EXPERIMENTS)

o

python src/experiments.py

# Con un plan alternativo: {"seeds": [...], "experiments": [...]}
uv run src/experiments.py --plan mi_plan.json
```

- Con la bandera `--dry` muestra lo que haría sin entrenar nada. Es reanudable: al volver a ejecutarlo, las corridas con registro completo de entrenamiento y prueba se omiten (si una corrida solo tiene entrenamiento, únicamente se ejecuta el test en prueba). Los archivos `.keras` no se tocan y quedan en la carpeta de cada modelo, para eliminarlos manualmente cuando ya no se ocupen.

## Créditos

Este proyecto utiliza la biblioteca [imutils](https://github.com/PyImageSearch/imutils), que está bajo la licencia MIT.
