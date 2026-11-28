# Informe de avances técnicos

## Estimación de pose 6-DoF de un dron mediante visión monocular y aprendizaje profundo

| Información | Detalle |
|---|---|
| **Proyecto** | `drone-6dof-pose-estimation` |
| **Institución** | Instituto Nacional de Astrofísica, Óptica y Electrónica (INAOE) |
| **Periodo de prácticas** | 1 de septiembre – 27 de noviembre de 2026 |
| **Responsable del proyecto** | Ricardo Ramos Morales |
| **Asesor** | Dr. José Martínez Carranza |
| **Última actualización** | 28 de noviembre de 2026 |

---

# 1. Objetivo general del proyecto

El objetivo del proyecto es desarrollar un sistema capaz de estimar la pose tridimensional de un dron Parrot Bebop 2 utilizando una sola imagen de su cámara frontal.

El sistema debe estimar seis grados de libertad (6-DoF):

- **Posición:** coordenadas X, Y y Z.
- **Orientación:** rotación respecto a los tres ejes, representada mediante un cuaternión.

La salida del modelo tiene la siguiente estructura:

`[x, y, z, qx, qy, qz, qw]`

La estimación debe expresarse en metros y utilizar un sistema de coordenadas físico consistente.

Una condición importante del proyecto es que, durante la inferencia final, el sistema no dependa de odometría, GPS ni sensores externos de posicionamiento. La información necesaria para estimar la pose debe obtenerse directamente de la imagen.

La odometría y las mediciones externas pueden utilizarse durante el desarrollo para realizar comparaciones y validar los resultados, pero no forman parte de la entrada del modelo final.

# 2. Preparación del dataset y reconstrucción 3D

## 2.1 Captura de imágenes

Se utilizó un dron Parrot Bebop 2 equipado con una cámara frontal fija.

Se realizaron diferentes recorridos dentro de un entorno interior, obteniendo un conjunto de imágenes que posteriormente se utilizó para construir una reconstrucción tridimensional mediante COLMAP.

Para la versión `v2_0` se recopilaron:

- 1,314 imágenes originales.
- 15 imágenes de referencia con posiciones físicas conocidas.
- Aproximadamente 800 imágenes adicionales reservadas para la evaluación final.

## 2.2 Reconstrucción mediante COLMAP

Se utilizó COLMAP para realizar la reconstrucción Structure from Motion (SfM), permitiendo obtener:

- Posiciones estimadas de las cámaras.
- Orientaciones de las cámaras.
- Puntos tridimensionales del entorno.
- Relaciones geométricas entre las imágenes.

La reconstrucción permitió registrar 1,189 de las 1,314 imágenes originales, equivalente aproximadamente al 90.5 % del conjunto.

La reconstrucción utilizada corresponde a `dataset/v2_0`.

## 2.3 Separación de datos

Se estableció una separación de los datos por secuencia de video, evitando distribuir aleatoriamente imágenes de una misma trayectoria entre entrenamiento y validación.

| Grupo | Imágenes | Uso |
|---|---:|---|
| `bebop_001_val` | 305 | Validación |
| `bebop_002_train` | 138 | Entrenamiento |
| `bebop_003_train` | 217 | Entrenamiento |
| `bebop_004_train` | 238 | Entrenamiento |
| `bebop_005_train` | 276 | Entrenamiento |
| Referencias | 15 | Alineación física |

**Nota de revisión:** las cantidades individuales de los cuatro grupos de entrenamiento suman 869 imágenes, mientras que el resumen general del pipeline registra 884 imágenes de entrenamiento. Esta diferencia debe verificarse contra `poses_split.csv` antes de cerrar la versión definitiva del informe.

La separación por videos constituye una decisión metodológica importante, ya que reduce el riesgo de obtener resultados artificialmente buenos debido a imágenes prácticamente idénticas presentes tanto en entrenamiento como en validación.

El conjunto de prueba permanece reservado y no se ha utilizado para seleccionar modelos.

**Limitación:** la validación representa una única trayectoria de vuelo. Por lo tanto, todavía no se puede afirmar que el modelo generalice correctamente a otras trayectorias, condiciones de iluminación o posiciones del dron.

# 3. Conversión de poses COLMAP al sistema físico FLU

## 3.1 Problema inicial

COLMAP proporciona las poses de las cámaras dentro de su propio sistema de coordenadas, cuya escala y orientación no necesariamente corresponden a las dimensiones físicas del entorno.

Por esta razón, no era posible utilizar directamente sus coordenadas como etiquetas de entrenamiento expresadas en metros.

Fue necesario establecer una transformación entre:

1. El sistema de coordenadas de COLMAP.
2. El sistema físico de referencia del entorno.

## 3.2 Referencias físicas

Se utilizaron 15 posiciones de referencia medidas físicamente y distribuidas dentro del entorno.

Estas referencias permitieron establecer correspondencias entre posiciones conocidas en el mundo físico y las posiciones correspondientes dentro de la reconstrucción de COLMAP.

## 3.3 Algoritmo de alineación

Se implementó el algoritmo de alineación de Umeyama, utilizando descomposición en valores singulares (SVD).

El algoritmo permitió estimar una transformación de similitud 3D que contempla:

- Escala.
- Rotación.
- Traslación.

La transformación se utilizó para llevar las posiciones obtenidas por COLMAP al sistema físico FLU.

La convención física utilizada es:

- X: Forward (adelante).
- Y: Left (izquierda).
- Z: Up (arriba).

También se consideró la transformación entre la convención de coordenadas de cámara de COLMAP y el sistema físico del dron.

## 3.4 Resultados de alineación

| Métrica | Resultado |
|---|---:|
| Escala | 0.394834 m/unidad COLMAP |
| MAE 3D | 0.0197 m |
| RMSE 3D | 0.0268 m |
| Error relativo | 1.64 % |

Los resultados muestran una buena correspondencia entre las referencias físicas y la reconstrucción.

Sin embargo, es importante aclarar que estas métricas corresponden a los residuos del ajuste utilizando las mismas 15 referencias para estimar y evaluar la transformación. Por tanto, no constituyen una validación independiente.

## 3.5 Resultado obtenido

Se desarrolló el script:

`src/post_colmap/align_colmap_to_flu.py`

El resultado principal es:

`results_colmap/v2_0/alignment/poses_drone_FLU.csv`

Este archivo contiene las poses transformadas al sistema físico y constituye la fuente de etiquetas para entrenar la red neuronal.

**Conclusión de esta etapa:** se logró establecer una relación métrica entre la reconstrucción visual de COLMAP y el entorno físico, permitiendo utilizar las poses como etiquetas supervisadas.

# 4. Desarrollo del pipeline de aprendizaje profundo

Una vez obtenidas las etiquetas, se desarrolló un pipeline de entrenamiento para realizar regresión de pose a partir de imágenes RGB.

## 4.1 Arquitectura inicial

La primera arquitectura seleccionada fue ResNet-18, implementada mediante PyTorch.

Se desarrolló el modelo `ResNetPoseRegressor`, que utiliza una ResNet-18 como extractor de características y una capa de regresión para producir siete valores.

La salida corresponde a:

- Tres valores para posición.
- Cuatro valores para orientación mediante cuaterniones.

## 4.2 Preparación de imágenes

Las imágenes se procesan antes de ingresar al modelo:

- Redimensionamiento a 224 × 224 píxeles.
- Normalización utilizando los parámetros de ImageNet.
- Conversión a tensores de PyTorch.

## 4.3 Normalización de etiquetas

Las coordenadas de posición se normalizan utilizando la media y desviación estándar calculadas sobre el conjunto de entrenamiento.

Para `v2_0`:

| Coordenada | Media | Desviación estándar |
|---|---:|---:|
| X | 1.47235 | 1.05284 |
| Y | -1.17480 | 0.93395 |
| Z | 0.85308 | 0.57002 |

Los cuaterniones se normalizan para mantener su representación válida como orientación.

## 4.4 Función de pérdida

Se implementó una función de pérdida compuesta por dos componentes.

**Pérdida de posición:**

Error cuadrático medio entre las coordenadas predichas y las coordenadas reales normalizadas.

**Pérdida de orientación:**

Se utiliza una función basada en el valor absoluto del producto punto entre los cuaterniones normalizados:

`1 - |q_pred · q_real|`

El valor absoluto permite considerar la equivalencia entre los cuaterniones q y -q, que representan la misma orientación.

La pérdida total combina ambos componentes:

`L_total = L_position + L_orientation`

## 4.5 Optimizador y entrenamiento

Se utilizó:

`torch.optim.Adam`

No se utilizó AdamW.

La configuración base más competitiva fue:

| Parámetro | Valor |
|---|---|
| Optimizador | Adam |
| Learning rate | 0.0001 |
| Batch size | 8 |
| Seed | 42 |
| Weight decay | 0 |
| Arquitectura | ResNet-18 |
| Dataset | v2_0 |

Posteriormente se incorporaron mecanismos adicionales de control:

- ReduceLROnPlateau.
- Early Stopping.
- Weight Decay.

En el experimento E14 se utilizó `weight_decay = 1e-4` dentro de Adam. Esto debe describirse como regularización mediante weight decay en Adam, no como weight decay desacoplado de AdamW.

## 4.6 Hardware utilizado

Los entrenamientos documentados en esta etapa se realizaron localmente en CPU.

| Componente | Especificación |
|---|---|
| Procesador | AMD Ryzen 5 3500U |
| Memoria RAM | 24 GB |
| GPU | Radeon Vega 8 integrada |
| Sistema operativo | Ubuntu 24.04 |
| PyTorch | 2.14.1+cu130 |
| Dispositivo de entrenamiento | CPU |

Esta limitación de hardware tuvo un impacto considerable en los tiempos de entrenamiento, especialmente en los experimentos de 300 épocas.

# 5. Experimentación con ResNet-18

Se realizaron 14 ejecuciones experimentales para estudiar el comportamiento de la arquitectura y encontrar una configuración que permitiera obtener estimaciones de posición y orientación suficientemente precisas.

Los experimentos se organizaron progresivamente:

1. Comprobar el funcionamiento del pipeline.
2. Explorar diferentes tamaños de batch.
3. Comparar tasas de aprendizaje.
4. Incrementar el número de épocas.
5. Analizar la variabilidad entre semillas.
6. Incorporar mecanismos de regularización y control del entrenamiento.

## 5.1 Historial de experimentos

| Run | Batch | LR | Seed | Épocas | Modificación principal |
|---|---:|---:|---:|---:|---|
| E01 | 2 | 1e-4 | 42 | 2 | Primera prueba del pipeline |
| E02 | 1 | 1e-4 | 42 | 4 | Exploración de batch pequeño |
| E03 | 4 | 1e-4 | 42 | 80 | Entrenamiento prolongado |
| E04 | 8 | 1e-4 | 42 | 10 | Exploración de batch 8 |
| E05 | 4 | 1e-4 | 42 | 10 | Referencia de configuración |
| E06 | 4 | 5e-5 | 42 | 10 | Reducción del learning rate |
| E07 | 4 | 2e-4 | 42 | 10 | Incremento del learning rate |
| E08 | 8 | 1e-4 | 42 | 80 | Configuración base competitiva |
| E09 | 8 | 5e-5 | 42 | 80 | Comparación de learning rate |
| E10 | 8 | 1e-4 | 42 | 300 | Entrenamiento prolongado |
| E11 | 8 | 1e-4 | 123 | 300 | Comparación entre semillas |
| E12 | 8 | 1e-4 | 42 | 2 | Smoke test de nuevas funciones |
| E13 | 8 | 1e-4 | 42 | 120 | Scheduler y Early Stopping |
| E14 | 8 | 1e-4 | 42 | 120 | Scheduler, Early Stopping y WD |

Todos los experimentos utilizaron Adam.

## 5.2 Comparación de resultados históricos

Las siguientes métricas corresponden a los mejores valores registrados durante cada entrenamiento. El mejor valor de posición y el mejor valor de orientación no necesariamente corresponden a la misma época.

| Run | Mejor val_loss | Error medio de posición | Error medio angular | Tiempo |
|---|---:|---:|---:|---:|
| E01 | 0.43314 | 0.8442 m | 24.99° | 5 min 52 s |
| E02 | 3.08903 | 2.2641 m | 80.27° | 17 min 08 s |
| E03 | 0.13575 | 0.3858 m | 9.66° | 3 h 22 min |
| E04 | 0.16001 | 0.4861 m | 10.88° | 23 min 18 s |
| E05 | 0.17057 | 0.4748 m | 12.45° | 24 min 59 s |
| E06 | 0.15670 | 0.4532 m | 14.91° | 25 min 49 s |
| E07 | 0.20869 | 0.5431 m | 12.52° | 25 min 28 s |
| E08 | **0.11818** | **0.3771 m** | 8.81° | 3 h 07 min |
| E09 | 0.12999 | 0.4230 m | 9.33° | 3 h 08 min |
| E10 | **0.11818** | **0.3724 m** | 8.81° | 11 h 42 min |
| E11 | 0.12067 | 0.3857 m | **8.22°** | 11 h 40 min |
| E12 | 0.24566 | 0.6124 m | 16.45° | 4 min |
| E13 | 0.13842 | 0.4056 m | 9.18° | 2 h 58 min |
| E14 | 0.13643 | 0.4017 m | 8.78° | 4 h 29 min |

**Nota metodológica:** los errores de posición y orientación corresponden a sus respectivos mejores valores durante cada entrenamiento. No deben interpretarse como métricas de un único checkpoint.

## 5.3 Análisis de los experimentos

### E01 y E02: primeras pruebas

Se comprobó el funcionamiento general del pipeline.

E01 permitió verificar la comunicación entre el dataset, el modelo y el ciclo de entrenamiento.

E02 exploró un batch size de 1, pero presentó resultados muy inestables, con errores de posición superiores a 2 metros.

Una posible explicación es el comportamiento de Batch Normalization con lotes extremadamente pequeños, aunque el experimento no permitió aislar esa causa.

### E03: primer resultado competitivo

Se incrementó el entrenamiento a 80 épocas y se utilizó batch size 4.

Se obtuvo:

- Error medio de posición: 38.58 cm.
- Error medio angular: 9.66°.
- Mejor val_loss: 0.13575.

Fue el primer resultado que mostró un comportamiento competitivo para el problema.

### E04–E07: exploración de hiperparámetros

Se estudiaron diferentes tamaños de batch y learning rates.

Los resultados mostraron que:

- Batch size 8 ofrecía un comportamiento prometedor.
- Learning rate 1e-4 presentó mejores resultados que 2e-4.
- Reducir el learning rate a 5e-5 no produjo una mejora consistente.

Esta etapa permitió identificar una configuración base más conveniente.

### E08: mejor configuración de referencia

Se utilizaron:

- Batch size 8.
- Learning rate 1e-4.
- 80 épocas.
- Seed 42.

Resultados:

- Mejor val_loss: 0.118176.
- Error medio de posición: 37.71 cm.
- Error medio angular: 8.81°.

Este entrenamiento se convirtió en el checkpoint de referencia debido a su equilibrio entre las métricas y su menor tiempo de ejecución frente a los entrenamientos prolongados.

### E09: reducción del learning rate

Se mantuvieron las condiciones de E08, pero se redujo el learning rate a 5e-5.

El resultado fue inferior al de E08, con un mejor val_loss de 0.129987.

No se encontró evidencia de que reducir el learning rate mejorara el comportamiento general de esta configuración.

### E10: incremento a 300 épocas

Se mantuvo la configuración de E08 y se incrementó el entrenamiento a 300 épocas.

Se obtuvo:

- Mejor val_loss: 0.118176.
- Mejor error medio de posición: 37.24 cm.
- Mejor error medio angular: 8.81°.

Aunque se consiguió el menor error medio de posición de los experimentos en la comparación histórica, la diferencia respecto a E08 fue de aproximadamente 4.7 mm.

El entrenamiento mostró un deterioro de la validación mientras la pérdida de entrenamiento continuaba disminuyendo, indicando sobreajuste.

Por tanto, el incremento de épocas no representó una mejora general consistente.

### E11: cambio de semilla

Se repitió el entrenamiento de 300 épocas utilizando seed 123.

Resultados:

- Mejor val_loss: 0.120669.
- Error medio de posición: 38.57 cm.
- Mejor error medio angular: 8.22°.

Este experimento permitió observar que la semilla influye en los resultados.

Aunque presentó el menor error angular registrado en la comparación histórica, también mostró evidencia de sobreajuste.

### E12: smoke test

Se realizó una prueba de dos épocas para comprobar la integración de nuevas funcionalidades:

- Scheduler.
- Early Stopping.
- Weight Decay.

Se denominó smoke test porque su finalidad principal era verificar que los componentes nuevos funcionaran correctamente, no obtener un modelo competitivo.

### E13: Scheduler y Early Stopping

Se incorporó ReduceLROnPlateau para disminuir automáticamente el learning rate cuando la validación dejara de mejorar.

También se implementó Early Stopping para detener el entrenamiento cuando no existiera una mejora suficiente durante un periodo determinado.

El entrenamiento se detuvo en la época 76.

Resultados:

- Mejor val_loss: 0.138419.
- Error medio de posición: 40.56 cm.
- Error medio angular: 9.18°.

Aunque las funcionalidades trabajaron correctamente, el resultado no superó a E08.

### E14: incorporación de Weight Decay

Se mantuvieron los mecanismos de E13 y se agregó:

`weight_decay = 1e-4`

dentro del optimizador Adam.

Resultados:

- Mejor val_loss: 0.136431.
- Error medio de posición: 40.17 cm.
- Mejor error medio angular: 8.78°.

Se obtuvieron mejores resultados angulares en algunas métricas, pero no se consiguió eliminar el sobreajuste ni superar consistentemente el checkpoint de referencia.

## 5.4 Comparación estadística de errores entre entrenamientos

Además de revisar los mejores valores alcanzados durante cada entrenamiento, se realizó una comparación estadística utilizando:

`python -m src.analysis_nn.compare_runs outputs_nn/resnet18 --exclude E02`

El análisis incluyó 13 experimentos: E01 y E03–E14. Se excluyó E02 mediante el argumento `--exclude E02`.

A diferencia de la tabla histórica de la sección 5.2, esta comparación presenta estadísticas agregadas de los errores de posición y orientación asociados a cada experimento.

Se calcularon las siguientes métricas:

- **Pos. Mean:** error medio de posición, en metros.
- **Pos. Median:** mediana del error de posición, en metros.
- **Pos. Std:** desviación estándar del error de posición, en metros.
- **Ori. Mean:** error angular medio, en grados.
- **Ori. Median:** mediana del error angular, en grados.
- **Ori. Std:** desviación estándar del error angular, en grados.

Los resultados obtenidos fueron:

| Experimento | Pos. Mean (m) | Pos. Median (m) | Pos. Std (m) | Ori. Mean (°) | Ori. Median (°) | Ori. Std (°) |
|---|---:|---:|---:|---:|---:|---:|
| E01 | 0.8727 | 0.8727 | 0.0285 | 27.1847 | 27.1847 | 2.1930 |
| E03 | 0.4960 | 0.4814 | 0.0619 | 14.4174 | 13.9749 | 3.3635 |
| E04 | 0.5516 | 0.5442 | 0.0515 | 14.3406 | 14.5832 | 3.2115 |
| E05 | 0.5887 | 0.5649 | 0.0762 | 17.1386 | 15.2136 | 3.8575 |
| E06 | 0.6035 | 0.5752 | 0.1118 | 19.9453 | 19.2401 | 3.6022 |
| E07 | 0.6417 | 0.6154 | 0.1078 | 17.0308 | 16.3984 | 3.3332 |
| E08 | 0.4670 | 0.4646 | 0.0529 | 12.5000 | 11.7591 | 2.5643 |
| E09 | 0.4764 | 0.4648 | 0.0433 | 12.0379 | 11.1818 | 2.9305 |
| E10 | 0.4503 | 0.4424 | 0.0393 | 11.4951 | 10.7265 | 2.4166 |
| E11 | 0.4647 | 0.4452 | 0.0579 | 13.2101 | 10.5759 | 5.4605 |
| E12 | 0.6289 | 0.6289 | 0.0165 | 19.1843 | 19.1843 | 2.7312 |
| E13 | 0.4560 | 0.4347 | 0.0505 | 11.4976 | 10.7343 | 2.3127 |
| E14 | 0.4573 | 0.4368 | 0.0644 | 10.8668 | 9.7482 | 2.9111 |

### Interpretación de los resultados

**Error de posición**

- E10 presentó el menor error medio de posición, con 0.4503 m.
- E13 obtuvo la menor mediana de posición, con 0.4347 m.
- E10 presentó una desviación estándar de 0.0393 m, lo que indica una dispersión relativamente reducida de sus errores.
- E06 y E07 mostraron las mayores desviaciones estándar de posición, con 0.1118 m y 0.1078 m, respectivamente.

**Error de orientación**

- E14 presentó el menor error angular medio, con 10.8668°.
- E14 también obtuvo la menor mediana angular, con 9.7482°.
- E01 presentó la menor desviación estándar angular, con 2.1930°, pero sus errores medios fueron considerablemente mayores.
- E13 obtuvo una desviación estándar angular de 2.3127°, acompañada de errores medios y medianos considerablemente menores que los de E01.
- E11 presentó la mayor dispersión angular, con una desviación estándar de 5.4605°.

### Consideraciones sobre la desviación estándar

La desviación estándar permite conocer cuánto se dispersan los errores respecto a su media.

Una desviación estándar reducida indica que los errores tienden a estar más agrupados. Sin embargo, esto no significa necesariamente que las predicciones sean precisas.

Por ejemplo, E12 presenta la menor desviación estándar de posición, con 0.0165 m, pero su error medio es de 0.6289 m. Esto significa que sus errores son relativamente consistentes, pero permanecen alejados de las posiciones reales.

De manera similar, E01 presenta una desviación estándar angular de 2.1930°, pero su error angular medio es de 27.1847°.

Por esta razón, la desviación estándar debe analizarse junto con la media y la mediana, no como un indicador aislado de rendimiento.

### Comparación entre E10, E13 y E14

Estos tres experimentos son especialmente relevantes porque representan distintas estrategias de entrenamiento.

| Métrica | E10 | E13 | E14 |
|---|---:|---:|---:|
| Error medio de posición | 0.4503 m | 0.4560 m | 0.4573 m |
| Mediana de posición | 0.4424 m | 0.4347 m | 0.4368 m |
| Desv. estándar de posición | 0.0393 m | 0.0505 m | 0.0644 m |
| Error angular medio | 11.4951° | 11.4976° | 10.8668° |
| Mediana angular | 10.7265° | 10.7343° | 9.7482° |
| Desv. estándar angular | 2.4166° | 2.3127° | 2.9111° |

A partir de esta comparación:

- E10 conserva el menor error medio de posición y una dispersión de posición reducida.
- E13 obtiene la menor mediana de posición y la menor desviación estándar angular entre estos tres experimentos.
- E14 obtiene los mejores valores de error angular medio y mediano.

No existe un único experimento que sea superior en todas las métricas. La elección depende de si se prioriza la precisión de posición, la orientación o la dispersión de los errores.

**Nota metodológica importante:** las estadísticas de esta sección proceden de la salida de `compare_runs.py` y deben mantenerse diferenciadas de los mejores valores históricos de la sección 5.2. Por ejemplo, E08 aparece con un error medio de posición de 0.4670 m en esta comparación, mientras que en el registro histórico se reportó un mejor valor de 0.3771 m. De igual manera, E10 aparece con 0.4503 m frente al mejor valor histórico de 0.3724 m.

Estas diferencias indican que no se deben tratar ambas tablas como si describieran necesariamente el mismo checkpoint, selección de época o procedimiento de evaluación. Para realizar una comparación definitiva entre checkpoints, será necesario verificar que todos se evalúen sobre exactamente las mismas imágenes y bajo el mismo procedimiento.

# 6. Análisis del sobreajuste

Uno de los principales problemas identificados durante los entrenamientos fue la diferencia entre el comportamiento de entrenamiento y el de validación.

En distintos experimentos se observó que la pérdida de entrenamiento continuaba disminuyendo, mientras que la pérdida de validación dejaba de mejorar o comenzaba a incrementarse.

Esto indica que el modelo conseguía ajustar progresivamente los datos de entrenamiento, pero no mejoraba proporcionalmente su capacidad para estimar poses en imágenes no utilizadas durante el entrenamiento.

Se implementó un sistema de análisis que considera:

- Diferencia entre `train_loss` y `val_loss`.
- Incremento de `val_loss` después de alcanzar su mínimo.
- Evolución de las curvas de aprendizaje.
- Pendiente de las métricas en las últimas épocas.
- Coeficiente de variación para estudiar convergencia.

Se establecieron los siguientes umbrales heurísticos:

| Parámetro | Valor |
|---|---:|
| OVERFIT_GAP_THRESHOLD | 0.05 |
| OVERFIT_RISE_PCT | 5 % |
| UNDERFIT_MIN_LOSS | 0.2 |
| UNDERFIT_DROP_PCT | 10 % |
| CONVERGED_SLOPE_EPS | 0.001 |
| CONVERGED_CV_EPS | 0.02 |

Estos umbrales permiten estandarizar el diagnóstico, pero no constituyen pruebas matemáticas definitivas de sobreajuste o convergencia.

Los experimentos E10, E11 y E14 presentaron evidencia clara de sobreajuste en sus curvas.

E03, E08 y E09 también mostraron señales que justifican revisar sus curvas completas.

La incorporación de ReduceLROnPlateau y Early Stopping permitió automatizar parte del control del entrenamiento. Sin embargo, los resultados de E13 y E14 muestran que estos mecanismos no fueron suficientes para eliminar el problema de generalización.

# 7. Análisis de los mejores resultados

Los resultados obtenidos deben interpretarse desde dos perspectivas diferentes: los mejores valores históricos alcanzados durante cada entrenamiento y las estadísticas agregadas de la comparación entre experimentos.

## 7.1 Mejores resultados históricos por indicador

De acuerdo con el registro de los entrenamientos:

| Indicador | Resultado | Experimento |
|---|---:|---|
| Menor val_loss | 0.118176 | E08 y E10 |
| Menor error medio de posición | 0.3724 m | E10 |
| Menor error medio angular | 8.2238° | E11 |
| Menor mediana de posición | 35.08 cm | E08 |
| Menor mediana angular | 8.452° | E14 |

Estos valores corresponden al historial de resultados individuales y no necesariamente a un mismo checkpoint.

## 7.2 Mejores resultados de la comparación estadística

Considerando la salida de `compare_runs.py`, los mejores resultados por indicador fueron:

| Indicador | Resultado | Experimento |
|---|---:|---|
| Menor error medio de posición | 0.4503 m | E10 |
| Menor mediana de posición | 0.4347 m | E13 |
| Menor desviación estándar de posición | 0.0165 m | E12 |
| Menor error angular medio | 10.8668° | E14 |
| Menor mediana angular | 9.7482° | E14 |
| Menor desviación estándar angular | 2.1930° | E01 |

Es importante interpretar estos resultados en conjunto. E01 y E12 presentan las menores desviaciones estándar en algunas métricas, pero también errores medios elevados. Por tanto, no deben considerarse los mejores modelos únicamente por tener una dispersión reducida.

## 7.3 Selección del checkpoint de referencia

**E08 se mantiene como checkpoint histórico de referencia**, debido a su menor val_loss, buen equilibrio entre posición y orientación y menor coste computacional frente a los entrenamientos prolongados.

E10 y E11 presentan resultados interesantes en métricas individuales, mientras que E13 y E14 permiten estudiar el efecto de incorporar mecanismos de control y regularización.

Sin embargo, las diferencias entre los resultados históricos y la comparación estadística hacen necesario verificar los checkpoints y el procedimiento de evaluación antes de establecer un ranking definitivo.

Por el momento, ninguno debe declararse ganador absoluto para todas las métricas.

# 8. Herramientas de análisis y documentación

Además del entrenamiento, se desarrollaron herramientas para analizar y comparar sistemáticamente los experimentos.

## 8.1 Análisis individual de entrenamientos

Se utilizó:

`python -m src.analysis_nn.analyze_run`

Para generar reportes individuales de cada entrenamiento.

Los resultados incluyen:

| Archivo | Contenido |
|---|---|
| `01_loss.png` | Curvas de train_loss y val_loss |
| `02_position_error.png` | Error de posición |
| `03_orientation_error.png` | Error angular |
| `04_learning_rate.png` | Evolución del learning rate |
| `05_generalization_gap.png` | Diferencia entre entrenamiento y validación |
| `06_summary.png` | Dashboard general |
| `report.md` | Reporte individual |

## 8.2 Comparación global de entrenamientos

También se desarrollaron herramientas de comparación global para analizar:

- `analysis/all_reports.md`.
- `analysis/summaries/`.
- Comparación de val_loss entre entrenamientos.
- Rankings por error de posición y orientación.
- Comparaciones de sobreajuste.
- Análisis de tiempos de ejecución.
- Comparaciones de hiperparámetros.

## 8.3 Comparación estadística de errores

Se utilizó el script:

`python -m src.analysis_nn.compare_runs outputs_nn/resnet18 --exclude E02`

Esta herramienta permite comparar las estadísticas de los errores de posición y orientación entre diferentes experimentos.

La ejecución genera los siguientes archivos:

| Archivo | Contenido |
|---|---|
| `15_mean_median_std_comparison.png` | Comparación de medias, medianas y desviaciones estándar |
| `16_position_error_vs_epoch.png` | Evolución del error de posición por época |
| `17_orientation_error_vs_epoch.png` | Evolución del error de orientación por época |
| `18_pose_errors_vs_epoch.png` | Comparación conjunta de errores de pose por época |

Además de generar las gráficas, el script imprime en la terminal una tabla con las estadísticas de cada entrenamiento:

- Media del error de posición.
- Mediana del error de posición.
- Desviación estándar del error de posición.
- Media del error angular.
- Mediana del error angular.
- Desviación estándar del error angular.

Esto permite consultar los resultados numéricos directamente desde la terminal y no depender exclusivamente de la interpretación visual de las gráficas.

## 8.4 Importancia de las herramientas desarrolladas

Estas herramientas permitieron pasar de evaluar entrenamientos individualmente a contar con un historial experimental reproducible y comparable.

También facilitaron la identificación de diferencias entre los resultados de cada ejecución, el análisis de la variabilidad de los errores y la detección de comportamientos asociados al sobreajuste.

# 9. Limitaciones identificadas

A partir de los experimentos realizados, se identificaron las siguientes limitaciones:

## 9.1 Capacidad de generalización

Los resultados de validación corresponden a una sola secuencia de video. Todavía no se ha comprobado el comportamiento del modelo sobre el conjunto de prueba independiente.

## 9.2 Sobreajuste

Incrementar el número de épocas permitió reducir las pérdidas de entrenamiento, pero no produjo mejoras equivalentes en validación.

La incorporación de scheduler, early stopping y weight decay tampoco consiguió eliminar completamente este comportamiento.

## 9.3 Limitaciones de la arquitectura

ResNet-18 fue utilizada como arquitectura inicial para estudiar la viabilidad de la regresión de pose monocular.

Sin embargo, después de múltiples experimentos y ajustes de hiperparámetros, no se consiguió una mejora consistente que justificara continuar optimizando esta misma arquitectura.

Esto no demuestra que ResNet-18 sea incapaz de resolver el problema, pero sí indica que la estrategia actual alcanzó resultados que no mejoraron significativamente con los cambios probados.

## 9.4 Recursos computacionales

Los entrenamientos se realizaron en CPU, lo que incrementó considerablemente el tiempo necesario para experimentar.

Esta limitación dificultó explorar más configuraciones y realizar múltiples repeticiones controladas.

## 9.5 Validación física pendiente

Aunque las etiquetas se encuentran alineadas al sistema físico, todavía falta comprobar el desempeño del modelo mediante una evaluación independiente y, posteriormente, una integración experimental con el dron.

## 9.6 Comparabilidad de las evaluaciones

Los resultados históricos de cada entrenamiento y las estadísticas de `compare_runs.py` presentan algunas diferencias.

Antes de establecer una comparación definitiva entre checkpoints, es necesario confirmar que las métricas correspondan al mismo conjunto de imágenes, procedimiento de evaluación y criterio de selección del checkpoint.

# 10. Conclusiones de la etapa ResNet-18

Durante esta primera etapa se consiguió:

1. Construir un dataset de imágenes con poses asociadas.
2. Realizar una reconstrucción tridimensional mediante COLMAP.
3. Obtener posiciones y orientaciones de las cámaras.
4. Implementar una alineación métrica entre COLMAP y el sistema físico FLU mediante Umeyama.
5. Generar etiquetas de pose en metros.
6. Implementar un pipeline de entrenamiento y validación en PyTorch.
7. Desarrollar una arquitectura de regresión de pose basada en ResNet-18.
8. Ejecutar y documentar 14 experimentos.
9. Analizar diferentes tamaños de batch, learning rates, semillas y mecanismos de regularización.
10. Desarrollar herramientas para estudiar convergencia, sobreajuste y generalización.
11. Implementar herramientas para comparar estadísticamente los errores de posición y orientación.
12. Incorporar el cálculo de desviaciones estándar para estudiar la dispersión de los errores entre entrenamientos.

El resultado histórico más competitivo fue E08, con un error medio de posición de aproximadamente 37.71 cm y un error angular medio de 8.81°.

En la comparación estadística más reciente, E10 presentó el menor error medio de posición, mientras que E14 obtuvo el menor error angular medio. E13 presentó la menor mediana de posición.

Sin embargo, los experimentos posteriores no consiguieron mejorar consistentemente el comportamiento general del modelo en todas las métricas.

Por esta razón, se decidió no continuar realizando ajustes sobre ResNet-18 y comenzar a investigar otras arquitecturas especializadas en estimación de pose.

El principal resultado de esta etapa no es únicamente haber conseguido errores inferiores a 40 cm y 9° de orientación en los mejores registros históricos, sino haber desarrollado un pipeline experimental que permite analizar, comparar y controlar sistemáticamente el aprendizaje.

# 11. Nueva dirección de investigación: PoseNet y sus evoluciones

Durante la reunión del 10 de noviembre de 2026 con los asesores del proyecto se presentaron los resultados obtenidos con ResNet-18 y los diferentes experimentos realizados.

A partir de esta revisión, se recomendó dejar de invertir tiempo en nuevas variaciones de hiperparámetros de ResNet-18 e investigar PoseNet o alguna de sus evoluciones.

La intención es identificar una arquitectura que resulte más apropiada para el problema de estimación de pose de cámara a partir de una imagen monocular.

Las actividades propuestas para esta nueva etapa son:

1. Investigar el artículo original de PoseNet.
2. Revisar los trabajos posteriores que lo citan.
3. Identificar las principales evoluciones y modificaciones de su arquitectura.
4. Comparar sus funciones de pérdida y estrategias de entrenamiento.
5. Identificar implementaciones disponibles en PyTorch.
6. Evaluar cuáles pueden adaptarse a la estimación de pose del Parrot Bebop 2.
7. Implementar la arquitectura seleccionada utilizando el dataset disponible.
8. Comparar sus resultados contra el checkpoint de referencia E08.

Es importante que la nueva arquitectura conserve la compatibilidad con el problema planteado: estimación de posición y orientación 6-DoF de una cámara a partir de una única imagen.

No se busca simplemente sustituir ResNet-18 por otra red neuronal, sino investigar si las modificaciones arquitectónicas y metodológicas desarrolladas para la regresión de pose pueden ofrecer mejores resultados.

# 12. Estado general del proyecto al 28 de noviembre de 2026

| Componente | Estado |
|---|---|
| Captura de imágenes | Completado |
| Dataset v2_0 | Completado |
| Reconstrucción COLMAP | Completada |
| Alineación COLMAP → FLU | Implementada |
| Generación de etiquetas 6-DoF | Completada |
| Separación train/validation | Implementada |
| Pipeline PyTorch | Implementado |
| ResNet-18 | Evaluada experimentalmente |
| Análisis individual de entrenamientos | Implementado |
| Comparación estadística de entrenamientos | Implementada |
| Análisis de desviación estándar de errores | Implementado |
| Selección definitiva de arquitectura | Pendiente |
| Investigación e implementación de arquitecturas derivadas de PoseNet | En desarrollo |
| Evaluación sobre conjunto de test | Pendiente |
| Comparación física con el dron | Pendiente |
| Integración ROS Noetic | Pendiente |

**Estado actual:**

Se ha completado una primera etapa de desarrollo y experimentación con ResNet-18. El proyecto cuenta con un dataset reconstruido, etiquetas métricas de pose, un pipeline de aprendizaje profundo y un historial de 14 entrenamientos documentados.

También se cuenta con herramientas de análisis individual y comparación global que permiten estudiar las pérdidas, los errores de posición y orientación, la dispersión de los resultados y el comportamiento de los entrenamientos.

La experimentación permitió identificar las limitaciones de la configuración inicial, particularmente en términos de generalización y sobreajuste. Aunque se obtuvieron resultados competitivos, los ajustes realizados no produjeron mejoras suficientemente consistentes para justificar continuar optimizando ResNet-18.

La siguiente etapa se centrará en investigar e implementar arquitecturas especializadas en estimación de pose, comenzando por PoseNet y sus evoluciones, con el objetivo de mejorar la estimación monocular de pose 6-DoF del Parrot Bebop 2.

## 13. Actualización del pipeline de reconstrucción: COLMAP 4.2.1 y dataset v3

### 13.1. Motivación y adaptación de la infraestructura

Una de las principales limitaciones identificadas durante las primeras etapas del proyecto fue el tiempo necesario para generar las reconstrucciones 3D mediante COLMAP. La primera reconstrucción se realizó en una laptop personal, donde el procesamiento tomó más de 40 horas. Esta limitación estaba relacionada con los recursos computacionales disponibles y con la configuración de COLMAP utilizada en aquella etapa.

Posteriormente, el procesamiento se trasladó a una estación de trabajo Dell Precision 7780, equipada con una GPU NVIDIA RTX 3500 Ada de 12 GB de VRAM. Además, se compiló e instaló **COLMAP 4.2.1 desde el código fuente**, habilitando soporte CUDA y Caspar para aprovechar la aceleración por GPU y utilizar Caspar como backend de bundle adjustment.

La nueva instalación se realizó en:

```text
/opt/colmap-4.2.1/bin/colmap
```

La compilación utilizó GCC/G++ 12, CUDA Toolkit 12.0.140, arquitectura CUDA 89 y configuración Release. ONNX se deshabilitó debido a un problema durante la descarga de ONNX Runtime; esto no impidió habilitar CUDA ni Caspar.

Esta adaptación permitió mejorar considerablemente la capacidad de procesamiento del pipeline. Como resultado, fue posible completar la nueva reconstrucción `v3_0`, que contiene 6,475 imágenes de entrada, en aproximadamente **12 horas**. Este tiempo es notablemente menor que las más de 40 horas requeridas por el primer procesamiento en la laptop, a pesar de que la nueva reconstrucción involucró un conjunto de imágenes considerablemente mayor.

Aunque esta comparación no constituye un benchmark controlado —ya que se utilizaron diferentes equipos, configuraciones y conjuntos de datos—, representa una mejora práctica importante para el desarrollo del proyecto. La nueva infraestructura hizo viable trabajar con datasets más grandes y repetir etapas de reconstrucción y procesamiento con un costo temporal menor.

### 13.2. Nueva reconstrucción COLMAP: v3_0

Con la nueva configuración se generó una reconstrucción inicial a partir de cinco secuencias del Parrot Bebop 2:

| Secuencia | Número de imágenes |
|---|---:|
| `bebop_001_val` | 1,621 |
| `bebop_002_train` | 821 |
| `bebop_003_train` | 1,106 |
| `bebop_004_train` | 1,336 |
| `bebop_005_train` | 1,591 |
| **Total** | **6,475** |

Todas las imágenes tienen una resolución de 856 × 480 píxeles. Se utilizó una cámara compartida con el modelo `SIMPLE_RADIAL`.

El procedimiento de reconstrucción se organizó en tres etapas:

1. **Extracción de características:** extracción de características SIFT mediante GPU, con un máximo de 8,192 características por imagen.
2. **Matching exhaustivo:** búsqueda de correspondencias entre imágenes utilizando `SIFT_BRUTEFORCE` y GPU. Se seleccionó esta estrategia para establecer correspondencias incluso entre diferentes secuencias que comparten regiones del entorno.
3. **Reconstrucción incremental:** ejecución de `mapper` con Caspar como backend de bundle adjustment local y global.

La reconstrucción generó un modelo sparse en:

```text
results_colmap/v3_0/sparse/0/
```

El modelo se exportó posteriormente a formato TXT para facilitar el análisis de las poses y su procesamiento mediante los scripts del proyecto.

### 13.3. Extensión de la reconstrucción: v3_1

Después de generar `v3_0`, se desarrolló un procedimiento para incorporar imágenes de referencia a una reconstrucción existente sin repetir todo el proceso de reconstrucción desde cero.

Para ello se creó `v3_1`, partiendo de una copia de la base de datos y del modelo sparse de `v3_0`. Se añadieron 15 imágenes de referencia cuyas posiciones físicas conocidas se almacenaron en:

```text
dataset/v3_1/colmap_reference_positions.txt
```

El procedimiento consistió en:

1. Copiar la base de datos y el modelo sparse de `v3_0`.
2. Extraer características SIFT de las 15 referencias utilizando la cámara existente.
3. Ejecutar matching exhaustivo para encontrar correspondencias entre las nuevas referencias y las imágenes originales.
4. Registrar las referencias sobre el modelo existente mediante `image_registrator`.
5. Exportar el modelo extendido a formato TXT.

Esta estrategia permitió conservar la reconstrucción original y generar una versión extendida con las referencias físicas necesarias para estimar la transformación entre el sistema de coordenadas de COLMAP y el sistema físico FLU.

El matching de las referencias tomó aproximadamente 3.43 minutos. Las 15 imágenes contaban con keypoints y descriptores, y las 15 consiguieron registrarse en el modelo.

### 13.4. Resultados de la reconstrucción v3_1

El modelo extendido presentó los siguientes resultados:

| Métrica | Resultado |
|---|---:|
| Imágenes originales | 6,475 |
| Referencias añadidas | 15 |
| Total de imágenes en la base de datos | 6,490 |
| Referencias con características extraídas | 15/15 |
| Referencias registradas | **15/15** |
| Imágenes registradas en el modelo | 6,313 |
| Puntos 3D | 732,602 |
| Observaciones | 5,671,413 |
| Longitud media de track | 7.741465 |
| Observaciones medias por imagen | 898.370505 |
| Error medio de reproyección | 1.000006 px |

La incorporación de las referencias se realizó sin modificar el modelo original `sparse/0`. El modelo extendido se guardó en `sparse/1`.

### 13.5. Alineación al sistema físico FLU

Una vez registradas las referencias, se utilizó `align_colmap_to_flu.py` para alinear las posiciones estimadas por COLMAP con las posiciones físicas conocidas.

El procedimiento incluyó:

- Lectura de las poses WTC (World-to-Camera) de COLMAP.
- Conversión a Camera-to-World para recuperar la orientación de la cámara en el mundo.
- Cálculo del centro de cámara a partir de la rotación y traslación WTC.
- Estimación de una transformación de similitud 3D mediante el método de Umeyama.
- Conversión de las coordenadas al sistema FLU (Forward, Left, Up).
- Conversión de la orientación de cámara óptica a orientación body-to-world del cuerpo del dron.

Los resultados de la alineación fueron:

| Métrica | Resultado |
|---|---:|
| Referencias utilizadas | 15/15 |
| Escala estimada | 0.424743100 m/unidad COLMAP |
| MAE 3D | 0.0216 m |
| RMSE 3D | 0.0244 m |
| Error mediano | 0.0182 m |
| Error máximo | 0.0484 m |
| Determinante de la rotación | 1.000000000 |

El RMSE de 2.44 cm corresponde a los residuos de las mismas 15 referencias utilizadas para calcular la transformación de similitud. Por tanto, debe interpretarse como un error de ajuste y no como una evaluación independiente de la precisión de la reconstrucción.

Las poses alineadas se exportaron a:

```text
results_colmap/v3_1/alignment/poses_drone_FLU.csv
```

Este archivo contiene las posiciones y orientaciones de las imágenes en el sistema FLU, utilizando cuaterniones en el orden `qx, qy, qz, qw`.

### 13.6. Validación y preparación del dataset

Después de generar las poses FLU, se ejecutó `validate_poses.py` para detectar anomalías espaciales y temporales.

La validación inicial produjo:

| Estado | Cantidad |
|---|---:|
| Poses válidas | 6,293 |
| Poses sospechosas | 20 |
| Poses inválidas | 0 |
| **Total** | **6,313** |

Las poses sospechosas se revisaron mediante `manual_review.txt`. Posteriormente, `split_dataset.py` aplicó las correcciones manuales y generó `poses_split.csv`.

El resultado final fue:

| Métrica | Resultado |
|---|---:|
| Poses originales | 6,313 |
| Imágenes incluidas | 6,291 |
| Imágenes excluidas | 22 |
| Train | 4,718 |
| Validation | 1,573 |

La división se realizó por secuencia, manteniendo `bebop_001_val` exclusivamente en validation y las secuencias de entrenamiento en train. De esta manera, se evitó que imágenes de una misma secuencia de video aparecieran simultáneamente en ambos conjuntos.

### 13.7. Avances obtenidos y relevancia para el proyecto

La actualización del pipeline representa un avance importante respecto a las primeras etapas del proyecto, tanto en infraestructura como en procesamiento de datos.

Los principales avances fueron:

- **Reducción del tiempo de reconstrucción:** se pasó de más de 40 horas en la primera reconstrucción realizada en la laptop a aproximadamente 12 horas para procesar el nuevo conjunto de 6,475 imágenes en la estación de trabajo con COLMAP 4.2.1 y aceleración CUDA.
- **Mayor capacidad de procesamiento:** se pudo trabajar con un conjunto de imágenes considerablemente más grande, aprovechando la GPU RTX 3500 Ada y Caspar para las etapas correspondientes.
- **Procedimiento reproducible de extensión de modelos:** se implementó un flujo para añadir nuevas imágenes de referencia a una reconstrucción existente mediante `image_registrator`, evitando repetir la reconstrucción completa.
- **Registro exitoso de las referencias:** las 15 imágenes de referencia consiguieron integrarse en el modelo extendido.
- **Mejora en la alineación física:** se obtuvo un RMSE de ajuste de 2.44 cm al transformar las posiciones de COLMAP al sistema FLU mediante las referencias conocidas.
- **Control de calidad de las etiquetas:** se incorporaron validación automática, revisión manual y separación de datos por secuencia.
- **Preparación de un dataset de mayor tamaño:** se generaron 4,718 imágenes para entrenamiento y 1,573 para validación, listas para las siguientes etapas de aprendizaje profundo.

En conjunto, estos avances permitieron pasar de una reconstrucción inicial limitada por los recursos computacionales a un pipeline más completo y escalable, que incluye reconstrucción 3D, incorporación de referencias, alineación al sistema físico, validación de poses y preparación de datos para entrenamiento.

La versión `v3_1` constituye una nueva base de datos para continuar los experimentos de estimación de pose 6-DoF mediante redes neuronales, tanto con la implementación ResNet del repositorio principal como con MapNet/GeoMapNet.

**Estado del proyecto:** el procesamiento COLMAP de `v3_1`, la alineación FLU, la validación de poses y la división train/validation se completaron. Los experimentos de entrenamiento con esta nueva versión deben documentarse por separado, identificando la versión del dataset y la arquitectura utilizada.