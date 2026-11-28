# Progress Report — Estimación visual de pose 6-DoF de un dron mediante aprendizaje profundo

| Campo | Detalle |
|---|---|
| **Practicante** | Ricardo Ramos Morales |
| **Asesor** | Dr. José Martínez Carranza |
| **Institución** | INAOE |
| **Periodo de prácticas** | 1 de septiembre – 27 de noviembre de 2026 |
| **Corte de este reporte** | 28 de noviembre de 2026 |

> Este documento resume las actividades y los logros alcanzados durante las prácticas. El historial técnico detallado, los experimentos y las decisiones de implementación se encuentran en `Technical_Advances.md`.

---

## 1. Resumen ejecutivo

El proyecto busca estimar la pose 6-DoF de la cámara de un dron Parrot Bebop 2 a partir de una sola imagen. La salida del sistema es una posición tridimensional y una orientación representada mediante un cuaternión:

`[x, y, z, qx, qy, qz, qw]`

La posición se expresa en metros y el marco de referencia físico utilizado es FLU (X adelante, Y izquierda, Z arriba). El objetivo de inferencia es utilizar únicamente la imagen, sin depender de GPS, odometría ni sensores externos.

Durante las prácticas se desarrollaron dos componentes principales:

1. Un pipeline de reconstrucción y preparación de datos, basado en COLMAP, para obtener etiquetas de pose a partir de imágenes y referencias físicas.
2. Un pipeline de aprendizaje profundo en PyTorch para entrenar y evaluar modelos de estimación de pose.

Los principales avances fueron:

- Se construyeron varias versiones del dataset del Bebop 2, desde `v2_0` hasta `v3_1`.
- Se implementó la alineación de las poses de COLMAP al marco físico FLU mediante una transformación de similitud estimada con Umeyama.
- Se desarrolló un pipeline de validación de poses y separación de datos por secuencia.
- Se implementó y evaluó un baseline ResNet-18 mediante 14 experimentos sobre `v2_0`.
- Debido al estancamiento observado con ResNet-18, se adaptó MapNet y se realizaron experimentos sobre `v2_0`, `v2_2` y `v2_3`.
- Se migró la reconstrucción a COLMAP 4.2.1 con soporte CUDA, reduciendo considerablemente el tiempo práctico de reconstrucción.
- Se completó la preparación del dataset `v3_1`, con 6,291 poses incluidas en los conjuntos de entrenamiento y validación.

Al cierre de las prácticas, el pipeline de datos y reconstrucción se encuentra desarrollado y el trabajo de aprendizaje profundo cuenta con resultados experimentales de ResNet-18 y MapNet. Sin embargo, todavía quedan tareas para considerar el sistema como una solución completamente validada, especialmente la evaluación con un test independiente, la transformación extrínseca cámara-cuerpo y la integración con ROS.

---

## 2. Avance frente al cronograma

| Periodo | Actividad planeada | Estado al cierre | Comentario |
|---|---|---|---|
| 1 – 25 sep | Estado del arte y herramientas | Completado | Revisión de estimación visual de pose y herramientas de reconstrucción 3D. |
| 21 sep – 13 oct | Captura, extracción de frames y COLMAP | Completado | Primera ronda `v1_0`; posteriormente descartada por falta de referencias físicas. |
| 7 – 20 oct | Entorno, pruebas de entrenamiento y pipeline PyTorch | Completado | Entorno y entrenamiento verificados en CPU y Colab con T4. |
| 20 oct – 4 nov | Nueva captura `v2_0`, referencias físicas y alineación métrica | Completado | Dataset de cinco secuencias y 15 referencias físicas. |
| 4 – 10 nov | Entrenamientos ResNet-18 y análisis | Completado | 14 experimentos y herramientas de comparación. |
| 10 – 20 nov | Investigación de alternativas y adaptación de MapNet | Completado | MapNet adaptado y evaluado sobre varias versiones del dataset. |
| Noviembre | Ampliación y mejora del pipeline COLMAP | Completado | COLMAP 4.2.1 con CUDA y preparación de `v3_1`. |
| 16 – 27 nov | Evaluación, métricas y visualizaciones | Parcialmente completado | Se realizaron evaluaciones de ResNet-18 y MapNet; queda pendiente un test independiente común. |
| 23 – 27 nov | Documentación, README y limpieza | Completado parcialmente | Se actualizaron los registros técnicos y la documentación de los pipelines. |
| Durante las prácticas | Inferencia e integración ROS/Bebop | Pendiente | No se completó una integración funcional con ROS Noetic. |

---

## 3. Actividades realizadas y logros

### 3.1 Captura de datos y reconstrucción inicial

**Actividades**
- Captura de recorridos con el Parrot Bebop 2.
- Extracción de imágenes de los videos aproximadamente a 2 FPS.
- Organización de las imágenes por secuencia.
- Registro de 15 fotografías de referencia con posiciones físicas conocidas.
- Reconstrucción conjunta mediante COLMAP.

**Logros**

La primera versión utilizada para los experimentos principales fue `v2_0`:

| Elemento | Resultado |
|---|---:|
| Secuencias | 5 |
| Imágenes extraídas de recorridos | 1,299 |
| Referencias físicas | 15 |
| Total de imágenes | 1,314 |
| Imágenes registradas por COLMAP | 1,189 |
| Porcentaje de registro | ≈ 90.5 % |
| Puntos 3D | 107,703 |
| Error medio de reproyección | 0.966 px |

Se separaron las secuencias completas para evitar que frames consecutivos de un mismo recorrido aparecieran simultáneamente en entrenamiento y validación.

La secuencia `bebop_001_val` se destinó a validación y las secuencias `bebop_002_train` a `bebop_005_train` a entrenamiento.

### 3.2 Alineación de COLMAP al marco físico FLU

**Actividades**
- Implementación de `align_colmap_to_flu.py`.
- Conversión de poses World-to-Camera de COLMAP a posiciones y orientaciones Camera-to-World.
- Estimación de escala, rotación y traslación mediante Umeyama y SVD.
- Conversión de las orientaciones de cámara al marco de cuerpo FLU.

**Resultados de `v2_0`**

| Métrica | Resultado |
|---|---:|
| Escala | 0.394834 m/unidad COLMAP |
| MAE 3D | 0.019696 m |
| RMSE 3D | 0.026765 m |
| Error relativo | 1.643 % |

Se generó `poses_drone_FLU.csv` con posiciones en metros y orientaciones mediante cuaterniones.

**Limitación:** los residuos se calcularon utilizando las mismas 15 referencias empleadas para estimar la transformación. Por tanto, no representan una validación independiente de la alineación.

También se confirmó que las posiciones representan el centro de cámara. No se aplicó una traslación extrínseca entre la cámara y el centro del cuerpo del dron.

### 3.3 Validación de poses y generación de conjuntos de datos

Se desarrollaron herramientas para comprobar la calidad de las poses y generar los archivos utilizados por los entrenamientos.

El pipeline incluye:
- `align_colmap_to_flu.py`: alineación y exportación de poses.
- `validate_poses.py`: detección de poses sospechosas mediante criterios geométricos y temporales.
- `split_dataset.py`: selección de imágenes y separación por secuencia.
- `manual_review.txt`: registro de decisiones de revisión manual.
- `poses_split.csv`: manifiesto final de imágenes y etiquetas para entrenamiento.

Durante la revisión también se verificaron las convenciones de los cuaterniones, el sentido de las transformaciones y el hecho de que los scripts de validación y split no invierten ni recalculan las poses.

### 3.4 Implementación y experimentación con ResNet-18

Se desarrolló un modelo `ResNetPoseRegressor` basado en ResNet-18 preentrenada con ImageNet, cuya última capa se sustituyó por una salida de siete valores.

La pérdida combina:
- Error cuadrático medio de posición normalizada.
- Error de orientación basado en el producto punto de cuaterniones, considerando la equivalencia entre `q` y `-q`.

Se ejecutaron 14 experimentos sobre `v2_0`, modificando batch size, learning rate, número de épocas, semilla, scheduler, early stopping y weight decay.

**Resultados principales**

| Indicador | Resultado | Experimento |
|---|---:|---|
| Mejor val_loss | 0.118176 | E08 y E10 |
| Menor error medio de posición registrado por run | 0.3724 m | E10 |
| Menor error medio angular registrado por run | 8.2238° | E11 |
| Menor mediana de posición | 35.08 cm | E08 |
| Menor mediana angular | 8.452° | E14 |

Los mejores errores de posición y orientación corresponden a épocas diferentes. No deben interpretarse como si fueran las métricas de un único checkpoint.

**Hallazgos**
- Batch 8 y learning rate 1e-4 fueron una configuración de referencia adecuada dentro de las pruebas realizadas.
- Aumentar el entrenamiento hasta 300 épocas no produjo una mejora consistente.
- Se observó que la pérdida de entrenamiento continuaba disminuyendo mientras la de validación empeoraba.
- El cambio de semilla modificó los resultados, mostrando variabilidad entre ejecuciones.
- Scheduler, early stopping y weight decay se implementaron y probaron, pero no produjeron una mejora concluyente frente al baseline.

El análisis de los 14 experimentos motivó el cambio de línea de trabajo hacia arquitecturas que incorporaran información adicional de las secuencias.

### 3.5 Adaptación y experimentación con MapNet

Después de los resultados de ResNet-18 se adaptó MapNet para trabajar con las imágenes y poses del Parrot Bebop 2.

A diferencia del enfoque de regresión de una sola imagen, MapNet incorpora restricciones sobre las poses relativas entre imágenes. Esto permite aprovechar la estructura temporal de las secuencias de video.

Los experimentos se realizaron en una estación Dell Precision 7780 con GPU NVIDIA RTX 3500 Ada de 12 GB de VRAM, utilizando el entorno Conda `mapnet-py311`.

**Experimentos sobre `v2_0`**

El cargador de MapNet organiza las imágenes en clips:

| Conjunto | Imágenes utilizadas por el cargador | Clips |
|---|---:|---:|
| Train | 856 | 776 |
| Validation | 304 | 284 |

En una evaluación común de 264 imágenes, la configuración con `weight_decay = 1e-4` obtuvo un error medio de posición de 0.6515 m. La configuración de 500 épocas obtuvo la menor mediana de posición, 0.5096 m.

También se evaluó el checkpoint `checkpoint_1880_flu` sobre 284 imágenes:

| Métrica | Resultado |
|---|---:|
| Error medio de posición | 0.607 m |
| Mediana de posición | 0.514 m |
| RMSE de posición | 0.779 m |
| Percentil 95 de posición | 1.565 m |
| Error angular medio | 14.33° |
| Mediana angular | 8.51° |

**Experimentos sobre `v2_2` y `v2_3`**

Se realizaron nuevas pruebas con distintas configuraciones de entrenamiento:

| Dataset | Configuración | Error medio de posición | Error angular medio |
|---|---|---:|---:|
| `v2_3` | Baseline | 0.35 m | 12.89° |
| `v2_3` | 500 épocas | 0.33 m | 10.93° |
| `v2_3` | LR = 5e-5 | 0.38 m | 12.73° |
| `v2_3` | Weight decay = 1e-4 | 0.37 m | 12.02° |
| `v2_2` | Baseline | 0.40 m | 10.96° |
| `v2_2` | Weight decay = 1e-4 | 0.40 m | 11.38° |
| `v2_2` | Weight decay = 1e-4, 2000 épocas | 0.35 m | 8.39° |

Estos resultados muestran que MapNet pudo adaptarse y entrenarse con los datos del Bebop 2. Sin embargo, las versiones `v2_2` y `v2_3` utilizan convenciones de pose diferentes, por lo que los resultados no deben interpretarse como una comparación experimental perfectamente controlada entre versiones.

También se desarrollaron herramientas para analizar entrenamientos, comparar métricas, consultar errores por imagen y evaluar checkpoints.

### 3.6 Migración a COLMAP 4.2.1 y mejora del proceso de reconstrucción

Se compiló COLMAP 4.2.1 desde código fuente para habilitar las funciones CUDA disponibles en la estación de trabajo.

La nueva configuración utiliza:
- GPU NVIDIA RTX 3500 Ada.
- CUDA Toolkit 12.0.140.
- Arquitectura CUDA 89.
- GCC/G++ 12.4.
- Compilación Release con CMake y Ninja.
- Caspar para las operaciones de bundle adjustment.

La nueva reconstrucción tomó aproximadamente 12 horas, frente a más de 40 horas de la primera reconstrucción realizada en la laptop, a pesar de que el nuevo conjunto contenía muchas más imágenes.

Esta comparación representa una mejora práctica del flujo de trabajo, aunque no es un benchmark controlado porque cambiaron el hardware, la configuración y el conjunto de datos.

### 3.7 Dataset `v3_0` y `v3_1`

La versión `v3_0` contiene cinco secuencias y 6,475 imágenes:

| Secuencia | Imágenes |
|---|---:|
| `bebop_001_val` | 1,621 |
| `bebop_002_train` | 821 |
| `bebop_003_train` | 1,106 |
| `bebop_004_train` | 1,336 |
| `bebop_005_train` | 1,591 |
| **Total** | **6,475** |

Posteriormente, en `v3_1`, se incorporaron 15 fotografías de referencia física a la reconstrucción existente mediante `image_registrator`.

El modelo final de `v3_1` obtuvo:

| Métrica | Resultado |
|---|---:|
| Imágenes registradas | 6,313 |
| Puntos 3D | 732,602 |
| Observaciones | 5,671,413 |
| Longitud media de track | 7.741465 |
| Observaciones medias por imagen | 898.370505 |
| Error medio de reproyección | 1.000006 px |
| Referencias registradas | 15/15 |

La alineación al marco FLU produjo:

| Métrica | Resultado |
|---|---:|
| Escala | 0.424743100 m/unidad COLMAP |
| MAE 3D | 0.0216 m |
| RMSE 3D | 0.0244 m |
| Mediana del error | 0.0182 m |
| Error máximo | 0.0484 m |

Al igual que en `v2_0`, estos residuos se calcularon sobre las mismas 15 referencias utilizadas en el ajuste y no representan validación independiente.

La validación automática inicial produjo 6,293 poses válidas, 20 sospechosas y 0 inválidas. Después de aplicar 41 decisiones de revisión manual, el resultado final fue de 6,291 válidas y 22 inválidas.

El split final quedó así:

| Conjunto | Imágenes |
|---|---:|
| Train | 4,718 |
| Validation | 1,573 |
| **Total** | **6,291** |

La secuencia `bebop_001_val` se asignó a validation y las secuencias `bebop_002_train` a `bebop_005_train`, junto con las referencias, a train.

El archivo final de etiquetas y asignación se encuentra en `dataset/v3_1/poses_split.csv`.

**Estado:** la reconstrucción, alineación, validación y preparación del split de `v3_1` están completadas. La evaluación de modelos entrenados con esta versión queda como trabajo posterior.

---

## 4. Problemas encontrados y cómo se abordaron

| Problema | Acción realizada / estado |
|---|---|
| Escala y marco arbitrarios de COLMAP | Alineación con referencias físicas mediante Umeyama. |
| Poses sospechosas en los primeros datasets | Implementación de validación automática y revisión manual. |
| Sobreajuste de ResNet-18 | Pruebas de scheduler, early stopping y weight decay; posteriormente se investigaron otras arquitecturas. |
| Estancamiento de ResNet-18 | Adaptación de MapNet y experimentación con restricciones de pose relativa. |
| Entrenamiento inicial limitado por CPU | Migración de los experimentos MapNet a una estación con GPU RTX 3500 Ada. |
| Tiempo elevado de reconstrucción | Migración a COLMAP 4.2.1 con soporte CUDA. |
| Convenciones de pose diferentes entre versiones | Revisión de los sentidos WTC/CTW y de las transformaciones de coordenadas. |
| Residuos de alineación no independientes | Se documentó que las 15 referencias se utilizaron tanto para el ajuste como para calcular los errores. |
| Ausencia de transformación cámara-cuerpo | Se identificó como una tarea pendiente para representar la posición física del dron. |
| Ausencia de test independiente común | Sigue pendiente definir un manifiesto y realizar una evaluación independiente. |

---

## 5. Limitaciones al cierre

A pesar de los avances, permanecen algunas limitaciones:

- Las etiquetas de pose proceden de reconstrucciones COLMAP y alineaciones con referencias físicas; no constituyen ground truth independiente para todas las imágenes.
- Los errores de alineación reportados utilizan las mismas referencias empleadas en el ajuste.
- La posición estimada corresponde al centro de cámara, no al centro físico del cuerpo del dron.
- Las evaluaciones de MapNet sobre `v2_0`, `v2_2` y `v2_3` no son directamente intercambiables, debido a las diferencias entre datasets y convenciones de pose.
- La nueva versión `v3_1` está preparada, pero todavía requiere entrenamientos y evaluaciones de modelos sobre ese conjunto.
- No se completó una evaluación final mediante un test independiente común a todas las arquitecturas.
- No se completó la integración funcional con ROS Noetic y el Bebop 2.
- Queda pendiente medir de manera sistemática la latencia de inferencia y el tamaño del modelo.

---

## 6. Trabajo futuro

Las siguientes actividades permitirían continuar el proyecto después del periodo de prácticas:

1. Entrenar y evaluar MapNet sobre `v3_1`, manteniendo la separación por secuencia.
2. Comparar los modelos utilizando exactamente las mismas imágenes de evaluación y las mismas métricas.
3. Reservar referencias físicas que no participen en el ajuste de Umeyama para obtener una validación independiente de la alineación.
4. Revisar la transformación extrínseca entre la cámara frontal y el cuerpo del Bebop 2.
5. Definir un conjunto de test independiente y documentar su manifiesto.
6. Evaluar la robustez del modelo ante cambios de iluminación y escenas.
7. Medir latencia de inferencia, consumo de memoria y tamaño del modelo.
8. Implementar inferencia offline y, posteriormente, explorar la integración con ROS Noetic y el Bebop 2.

---

## 7. Evidencias y organización del proyecto

| Evidencia | Ubicación |
|---|---|
| Historial técnico acumulativo | `Technical_Advances.md` |
| Documentación del repositorio | `README.md` |
| Poses alineadas a FLU | `results_colmap/<version>/alignment/poses_drone_FLU.csv` |
| Resultados de validación de poses | `results_colmap/<version>/alignment/pose_validation_all.csv` |
| Manifiesto train/validation | `dataset/<version>/poses_split.csv` |
| Modelos COLMAP | `results_colmap/<version>/sparse/` |
| Entrenamientos ResNet-18 | `outputs_nn/resnet18/` |
| Reportes de análisis ResNet-18 | `analysis/` y `outputs_nn/resnet18/analysis_compare/` |
| Repositorio MapNet/GeoMapNet | `/data/research/mapnet` |
| Experimentos MapNet | `experiments/Bebop/` |
| Evaluaciones MapNet | `eval_results/Bebop/` |
| Scripts de análisis MapNet | `src/analysis/` |

---

## 8. Conclusión

Durante el periodo de prácticas se desarrolló un flujo de trabajo que abarca desde la captura y reconstrucción de imágenes hasta la preparación de etiquetas y el entrenamiento de modelos de estimación de pose 6-DoF.

La primera etapa permitió construir un baseline con ResNet-18 y analizar sus limitaciones. Posteriormente, la adaptación de MapNet permitió explorar el uso de información relativa entre imágenes de secuencias de video.

En paralelo, la migración a COLMAP 4.2.1 y la preparación del dataset `v3_1` ampliaron la capacidad del pipeline de reconstrucción y aumentaron la cantidad de datos disponibles para futuros experimentos.

El resultado principal de las prácticas es una infraestructura experimental reproducible para continuar investigando la estimación monocular de pose del Parrot Bebop 2. Aunque todavía quedan tareas para alcanzar una solución completamente validada e integrada en el dron, se establecieron las bases de datos, reconstrucción, entrenamiento y evaluación necesarias para continuar el desarrollo.