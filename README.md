# Drone 6-DoF Pose Estimation

Estimación monocular de la pose 6-DoF de la cámara de un dron Parrot Bebop 2 a partir de una sola imagen, utilizando aprendizaje profundo (PyTorch) y etiquetas de pose obtenidas mediante reconstrucciones Structure-from-Motion (SfM) con COLMAP.

| Información | Detalle |
|---|---|
| **Institución** | Instituto Nacional de Astrofísica, Óptica y Electrónica (INAOE) |
| **Periodo de prácticas** | 1 de septiembre – 27 de noviembre de 2026 |
| **Autor** | Ricardo Ramos Morales |
| **Asesor** | Dr. José Martínez Carranza |
| **Plataforma** | Parrot Bebop 2 |
| **Última actualización** | 28 de noviembre de 2026 |

> Este README funciona como punto de entrada al proyecto: describe su objetivo, pipeline, estructura y principales instrucciones de uso. La documentación detallada se encuentra en [`docs/reports/`](docs/reports/).

---

## 1. Objetivo del proyecto

Desarrollar un sistema capaz de estimar la pose tridimensional de la cámara frontal de un dron Parrot Bebop 2 utilizando una sola imagen RGB capturada en un entorno interior.

El sistema estima seis grados de libertad (6-DoF):

- **Posición:** coordenadas X, Y y Z.
- **Orientación:** representada mediante un cuaternión.

La salida del modelo tiene la siguiente estructura:

```text
[x, y, z, qx, qy, qz, qw]
```

La posición se expresa en metros y utiliza el sistema de coordenadas físico **FLU (Forward–Left–Up)**.

Durante la inferencia, el modelo recibe únicamente una imagen. No depende de GPS, odometría ni sensores externos de posicionamiento.

> **Alcance:** la pose estimada corresponde a la cámara del dron, no al centro del cuerpo del Bebop. Todavía no se aplica la transformación extrínseca cámara-cuerpo.

---

## 2. Pipeline general

```text
Videos capturados con Parrot Bebop 2
                 │
                 ▼
         Extracción de imágenes
                 │
                 ▼
       Reconstrucción 3D con COLMAP
                 │
                 ▼
       Estimación de poses de cámara
                 │
                 ▼
       Alineación con referencias físicas
              (Umeyama / SVD)
                 │
                 ▼
       Conversión al sistema físico FLU
                 │
                 ▼
       Validación y preparación del dataset
                 │
                 ▼
          Separación train / val
                 │
                 ▼
         Dataset y DataLoader PyTorch
                 │
                 ▼
          Entrenamiento del modelo
                 │
                 ▼
        Evaluación y análisis de resultados
```

Las etiquetas utilizadas para entrenar los modelos proceden de reconstrucciones COLMAP. Por tanto, no constituyen ground truth independiente y pueden contener errores derivados de la reconstrucción y alineación.

El proyecto ha pasado por distintas versiones del dataset y diferentes enfoques de estimación de pose. Para conocer los procedimientos de reconstrucción y preparación de la versión más reciente, consulta el documento de workflow de COLMAP y dataset.

---

## 3. Estado del proyecto

El proyecto contempla dos líneas principales de trabajo:

- **Preparación geométrica:** reconstrucción 3D, alineación física, validación de poses y generación de datasets.
- **Estimación mediante aprendizaje profundo:** implementación, entrenamiento, evaluación y comparación de arquitecturas de regresión de pose.

Durante el desarrollo se implementó inicialmente un baseline basado en ResNet-18 y posteriormente se realizaron experimentos con MapNet.

Los resultados de entrenamiento, configuraciones y comparaciones se documentan por separado para mantener un historial reproducible.

| Componente | Estado |
|---|---|
| Captura y extracción de imágenes | Implementadas |
| Reconstrucción 3D mediante COLMAP | Implementada |
| Alineación COLMAP → FLU | Implementada |
| Validación de poses | Implementada |
| Preparación de datasets | Implementada |
| Baseline ResNet-18 | Implementado y evaluado |
| Pipeline de entrenamiento MapNet | Implementado y evaluado |
| Análisis y comparación de experimentos | Implementados |
| Evaluación en test independiente | Pendiente |
| Transformación cámara → cuerpo del dron | Pendiente |
| Integración con ROS Noetic | Pendiente |

Para consultar los resultados concretos de cada versión del dataset y los experimentos, revisa los documentos correspondientes en `docs/reports/`.

---

## 4. Estructura del repositorio

```text
drone-6dof-pose-estimation/
│
├── dataset/                       # Datasets (fuera de Git)
│
├── results_colmap/                # Reconstrucciones y alineaciones (fuera de Git)
│
├── outputs_nn/                    # Checkpoints e historiales (fuera de Git)
│
├── analysis/                      # Reportes y figuras generadas
│
├── docs/
│   └── reports/
│       ├── COLMAP_AND_DATASET_V3_WORKFLOW.md
│       ├── Progress_Report.md
│       ├── Technical_Advances.md
│       └── Training_Experiments_Summary.md
│
├── src/
│   ├── pre_colmap/
│   ├── post_colmap/
│   ├── neuralNetwork/
│   └── analysis_nn/
│
├── requirements.txt
└── README.md
```

**Nota:** `dataset/`, `results_colmap/` y `outputs_nn/` contienen información que puede ocupar bastante espacio y se mantienen fuera de Git. Su disponibilidad depende de la configuración local del entorno de trabajo.

---

## 5. Entorno de ejecución

El proyecto utiliza Python y PyTorch para el desarrollo y entrenamiento de los modelos.

Las dependencias principales se encuentran en:

```text
requirements.txt
```

Para preparar un entorno virtual:

```bash
cd ~/drone-6dof-pose-estimation

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Para comprobar la instalación de PyTorch:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA disponible:', torch.cuda.is_available())"
```

La disponibilidad de CUDA depende del hardware, los controladores y la versión de PyTorch instalada.

---

## 6. Uso del repositorio

Los scripts principales se encuentran organizados en `src/`.

### 6.1 Extracción de imágenes

```bash
python src/pre_colmap/extract_frames.py --help
```

Permite consultar los argumentos disponibles para extraer frames de los videos originales.

### 6.2 Procesamiento de poses

Los scripts de `src/post_colmap/` permiten realizar las operaciones posteriores a la reconstrucción, como:

- Alineación de poses COLMAP al sistema físico FLU.
- Filtrado de reconstrucciones.
- Validación de poses.
- Separación de datos.

Consulta la ayuda de cada script antes de ejecutarlo.

### 6.3 Entrenamiento

Los modelos y scripts de entrenamiento se encuentran en:

```text
src/neuralNetwork/
```

Antes de iniciar un entrenamiento, consulta los argumentos disponibles:

```bash
python src/neuralNetwork/train.py --help
```

La configuración exacta depende de la arquitectura, versión del dataset y experimento que se quiera reproducir.

### 6.4 Análisis de experimentos

Las herramientas de análisis se encuentran en:

```text
src/analysis_nn/
```

Permiten generar reportes individuales y comparaciones de entrenamientos.

Consulta los argumentos disponibles mediante:

```bash
python -m src.analysis_nn.analyze_run --help
python -m src.analysis_nn.compare_runs --help
```

Los comandos anteriores corresponden a las herramientas del pipeline ResNet-18; el análisis de MapNet dispone de sus propias herramientas dentro de su repositorio.

---

## 7. Representación de pose y métricas

La pose se representa mediante tres coordenadas de posición y un cuaternión de orientación:

```text
[x, y, z, qx, qy, qz, qw]
```

Las métricas principales utilizadas durante la evaluación son:

| Métrica | Descripción |
|---|---|
| Error de posición | Distancia euclidiana entre posición estimada y referencia, en metros. |
| Error angular | Diferencia angular entre los cuaterniones estimado y de referencia, en grados. |
| Loss de entrenamiento | Función objetivo utilizada para optimizar el modelo. |
| Loss de validación | Pérdida calculada sobre imágenes no utilizadas durante el entrenamiento. |

La implementación específica de la función de pérdida y las configuraciones de entrenamiento dependen de la arquitectura utilizada.

---

## 8. Limitaciones conocidas

1. Las etiquetas de pose proceden de reconstrucciones COLMAP y no son mediciones independientes de ground truth.
2. La alineación física utiliza referencias medidas en el entorno; los residuos calculados sobre las mismas referencias empleadas para ajustar la transformación no representan una validación independiente.
3. La capacidad de generalización debe comprobarse mediante trayectorias y conjuntos de prueba independientes.
4. La pose estimada corresponde a la cámara y todavía no se ha aplicado la transformación extrínseca cámara-cuerpo.
5. Los resultados de distintas versiones del dataset y configuraciones experimentales no deben compararse directamente sin controlar las imágenes evaluadas, las etiquetas y las métricas.

---

## 9. Documentación

La documentación detallada del proyecto se encuentra en `docs/reports/`.

| Documento | Contenido |
|---|---|
| [COLMAP_AND_DATASET_V3_WORKFLOW.md](docs/reports/COLMAP_AND_DATASET_V3_WORKFLOW.md) | Procedimiento de reconstrucción con COLMAP 4.2.1 y preparación del dataset v3: instalación, reconstrucción, registro, generación de poses y validación. |
| [Progress_Report.md](docs/reports/Progress_Report.md) | Resumen del avance general del proyecto, actividades realizadas y resultados alcanzados durante las prácticas. |
| [Technical_Advances.md](docs/reports/Technical_Advances.md) | Desarrollo técnico del proyecto, implementaciones, decisiones, problemas encontrados y soluciones. |
| [Training_Experiments_Summary.md](docs/reports/Training_Experiments_Summary.md) | Historial de entrenamientos MapNet, configuraciones, métricas, checkpoints y comparaciones entre experimentos. |

---

## 10. Próximos pasos

- [ ] Evaluar los modelos sobre un conjunto de prueba independiente.
- [ ] Comparar sistemáticamente las arquitecturas y configuraciones candidatas.
- [ ] Analizar la generalización sobre nuevas trayectorias.
- [ ] Incorporar la transformación extrínseca entre cámara y cuerpo del dron.
- [ ] Medir latencia de inferencia y tamaño de los modelos.
- [ ] Explorar la integración del estimador con ROS Noetic.

---

## 11. Autor

**Ricardo Ramos Morales**  
Ingeniería en Robótica y Telecomunicaciones  
Universidad de las Américas Puebla (UDLAP)

Proyecto desarrollado durante las prácticas profesionales en el Instituto Nacional de Astrofísica, Óptica y Electrónica (INAOE), bajo la asesoría del Dr. José Martínez Carranza.