# Drone 6-DoF Pose Estimation

Estimación monocular de la pose 6-DoF de la cámara de un dron Parrot Bebop 2 mediante aprendizaje profundo, utilizando reconstrucciones Structure-from-Motion de COLMAP como fuente inicial de etiquetas.

| Información | Detalle |
|---|---|
| **Proyecto** | `drone-6dof-pose-estimation` |
| **Institución** | Instituto Nacional de Astrofísica, Óptica y Electrónica (INAOE) |
| **Periodo** | 1 de septiembre – 27 de noviembre de 2026 |
| **Última actualización** | **11 de noviembre de 2026** |
| **Plataforma objetivo** | Parrot Bebop 2 |
| **Framework** | PyTorch |
| **Estado** | Dataset v2_0 y pipeline de etiquetas completados; etapa ResNet-18 evaluada; investigación de PoseNet y sus evoluciones como siguiente etapa. |

---

## 1. Resumen del proyecto

El objetivo es desarrollar un sistema que estime la pose tridimensional asociada a una imagen capturada por la cámara frontal de un Parrot Bebop 2 en un entorno interior.

La pose contiene seis grados de libertad (*6 Degrees of Freedom*, 6-DoF):

- **Posición:** `x`, `y`, `z`.
- **Orientación:** rotación 3D representada mediante un cuaternión unitario.

La salida del modelo es:

```text
[x, y, z, qx, qy, qz, qw]
```

La posición se expresa en metros después de transformar las coordenadas de COLMAP al marco físico de referencia. El cuaternión representa la orientación y debe normalizarse. La evaluación debe respetar que `q` y `-q` representan la misma rotación.

### Condición de inferencia

Durante la inferencia final, el modelo debe recibir únicamente una imagen. No debe depender de odometría, GPS ni sensores externos de posicionamiento. Estos recursos pueden utilizarse durante el desarrollo para comparar y validar resultados, pero no forman parte de la entrada del modelo.

> **Alcance actual:** las poses generadas y utilizadas en esta etapa describen principalmente el centro óptico de la cámara. Aunque se usa como referencia práctica para la localización del Bebop, todavía no se ha aplicado una calibración completa de la transformación rígida entre la cámara y el cuerpo del dron. Por ello, no debe afirmarse que la salida ya representa una pose física calibrada del centro del cuerpo.

---

## 2. Objetivos

1. Construir un dataset de imágenes de interior asociado con poses de cámara.
2. Obtener una reconstrucción 3D y poses mediante COLMAP.
3. Alinear la reconstrucción con un marco físico FLU y obtener una escala métrica.
4. Implementar un pipeline reproducible de regresión de pose monocular en PyTorch.
5. Evaluar por separado los errores de posición y orientación.
6. Investigar PoseNet y sus evoluciones para seleccionar una arquitectura especializada en regresión de pose.
7. Comparar la siguiente arquitectura con el checkpoint de referencia ResNet-18.
8. Realizar una evaluación independiente y, si el tiempo y los resultados lo permiten, integrar la inferencia con ROS Noetic y el Parrot Bebop 2.

El entregable principal es un sistema imagen→pose con metodología, datos, métricas y limitaciones documentadas. La integración ROS es una etapa posterior; el proyecto no tiene como objetivo actual implementar control autónomo de vuelo.

---

## 3. Estado general al 11 de noviembre de 2026

| Componente | Estado |
|---|---|
| Captura de datos de `v2_0` | Completada |
| Extracción de frames | Completada: 1,299 frames de cinco recorridos |
| Fotografías con referencias físicas | Completadas: 15 |
| Reconstrucción COLMAP | Completada: 1,189 imágenes registradas |
| Conversión COLMAP → marco físico FLU | Implementada mediante alineación de similitud 3D |
| Exportación de poses métricas | Completada: `poses_drone_FLU.csv` |
| Validación de poses | Ejecutada: 1,181 válidas, 8 sospechosas y 0 inválidas |
| Dataset y pipeline PyTorch | Implementados |
| Experimentos ResNet-18 | 14 ejecuciones documentadas |
| Análisis de pérdidas, errores y sobreajuste | Implementado |
| Checkpoint de referencia ResNet-18 | E08 |
| Investigación de PoseNet y trabajos derivados | Siguiente etapa; pendiente |
| Implementación de PoseNet o evolución | Pendiente |
| Evaluación final en un conjunto de test independiente | Pendiente |
| Validación física independiente | Pendiente |
| Integración ROS Noetic / Bebop | Pendiente |

**Resumen:** la primera etapa permitió construir el dataset v2_0, obtener etiquetas métricas mediante COLMAP y experimentar con ResNet-18. Tras 14 entrenamientos, no se encontró una mejora consistente que justificara seguir ajustando esa misma configuración. En la reunión del 10 de noviembre se acordó investigar PoseNet o una de sus evoluciones antes de seleccionar e implementar la siguiente arquitectura.

---

## 4. Dataset v2_0

### 4.1 Captura y contenido

El dataset actual se encuentra en `dataset/v2_0/`. Contiene cinco secuencias de video procesadas y 15 fotografías de referencia con posiciones físicas medidas. Los frames de los recorridos se extrajeron a aproximadamente **2 FPS**.

| Secuencia | Frames extraídos | Frames registrados por COLMAP | Uso |
|---|---:|---:|---|
| `bebop_001_val` | 325 | 304 | Validación |
| `bebop_002_train` | 165 | 138 | Entrenamiento |
| `bebop_003_train` | 222 | 217 | Entrenamiento |
| `bebop_004_train` | 268 | 234 | Entrenamiento |
| `bebop_005_train` | 319 | 267 | Entrenamiento |
| **Total de recorridos** | **1,299** | **1,160** | Train / validation |
| Fotografías de referencia | 15 | 15 | Alineación física |
| **Total del conjunto** | **1,314** | **1,175** | — |

La reconstrucción registró 1,189 de 1,314 imágenes, aproximadamente el **90.5 %**. Las 15 fotografías de referencia se utilizaron para establecer correspondencias físicas con la reconstrucción.

Los nombres `train` y `val` corresponden a la separación por secuencias completas. No se debe hacer un split aleatorio por imagen porque los frames consecutivos de una misma grabación son altamente correlacionados.

### 4.2 Split y observación sobre los conteos

Los conteos de imágenes registradas por secuencia son:

- Entrenamiento: 138 + 217 + 238 + 276 = **869 imágenes de video**.
- Validación: **305 imágenes** de `bebop_001_val`.
- Referencias: **15 imágenes** utilizadas para la alineación.

En el informe técnico aparece también un total de 884 imágenes de entrenamiento. Esa cifra difiere en 15 de la suma de las cuatro secuencias de entrenamiento; antes de cerrar un split definitivo debe verificarse en `dataset/v2_0/poses_split.csv` si esas 15 filas corresponden a las fotografías de referencia o a otra asignación. Este README no asume silenciosamente que las referencias forman parte del entrenamiento.

**No se considera completada todavía una evaluación de test independiente.** El informe técnico menciona aproximadamente 800 imágenes adicionales reservadas para evaluación, pero en el estado documentado al 11 de noviembre no se dispone aquí de una definición reproducible de su manifiesto, poses, secuencias y split. No deben reportarse como conjunto de test evaluado hasta confirmar esos artefactos.

### 4.3 Reconstrucción COLMAP

COLMAP se utilizó para ejecutar el flujo de *Structure from Motion* (SfM):

1. Extracción de características locales.
2. Matching entre imágenes.
3. Reconstrucción conjunta.
4. Registro de imágenes y estimación de poses de cámara.
5. Exportación de poses y puntos 3D.

Datos documentados de la reconstrucción v2_0:

| Elemento | Resultado |
|---|---:|
| Resolución de imagen | 856 × 480 px |
| Modelo de cámara | `SIMPLE_RADIAL` |
| Imágenes registradas | 1,189 |
| Puntos 3D | 107,703 |
| Error medio de reproyección | 0.966 px |

COLMAP proporciona una reconstrucción en un marco de coordenadas propio. En una reconstrucción monocular, la escala global no queda determinada en metros sin información métrica externa. Por ello, sus coordenadas no se pueden interpretar directamente como posiciones físicas.

---

## 5. Alineación de COLMAP al sistema físico FLU

### 5.1 Marco de referencia

Se definió el marco físico objetivo como **FLU (Forward–Left–Up)**:

- `+X`: adelante (*Forward*).
- `+Y`: izquierda (*Left*).
- `+Z`: arriba (*Up*).
- Unidades de posición: metros.

El origen físico se definió en la esquina a nivel del suelo donde se encuentran las redes. Las 15 fotografías de referencia contienen las correspondencias de posición medidas para alinear el mapa.

Coordenadas físicas registradas para las referencias:

| Referencia | X (m) | Y (m) | Z (m) |
|---|---:|---:|---:|
| 001 | 0.00 | 0.00 | 0.00 |
| 002 | 1.00 | 0.00 | 0.00 |
| 003 | 0.00 | -1.00 | 0.00 |
| 004 | 1.00 | -1.00 | 0.00 |
| 005 | 1.63 | 0.00 | 0.00 |
| 006 | 0.00 | -2.00 | 0.00 |
| 007 | 2.00 | -2.00 | 0.00 |
| 008 | 1.00 | -1.00 | 0.76 |
| 009 | 1.00 | -1.00 | 0.52 |
| 010 | 1.00 | -1.00 | 1.10 |
| 011 | 0.00 | -1.50 | 0.00 |
| 012 | 2.00 | -2.00 | 0.59 |
| 013 | 2.00 | -2.00 | 0.76 |
| 014 | 2.00 | -2.00 | 1.10 |
| 015 | 2.00 | -2.00 | 0.52 |

La correspondencia entre cada identificador y su archivo de imagen debe mantenerse explícita en el archivo de referencias. No se debe inferir el emparejamiento únicamente a partir del número si los nombres físicos y los nombres de archivo no coinciden.

### 5.2 Método utilizado

La conversión no se realizó mediante una función automática de COLMAP que convierta directamente la reconstrucción a metros. Se implementó un paso posterior de alineación en Python, mediante el algoritmo de **Umeyama**, con descomposición en valores singulares (SVD).

Se estimó una transformación de similitud 3D que contempla escala, rotación y traslación:

\[
\mathbf{p}_{FLU} = s\,R_a\,\mathbf{p}_{COLMAP} + \mathbf{t}_a
\]

Donde:

- `s` es el factor de escala para pasar de unidades COLMAP a metros.
- `R_a` alinea los ejes de la reconstrucción con el marco FLU.
- `t_a` traslada el origen al origen físico definido.

También se considera la conversión entre la convención de ejes de cámara de COLMAP y la convención física FLU. La transformación de orientación debe ser coherente con la transformación aplicada a la posición.

### 5.3 Resultados del ajuste

| Métrica | Resultado |
|---|---:|
| Escala | **0.394834 m / unidad COLMAP** |
| MAE 3D | **0.019696 m** |
| RMSE 3D | **0.026765 m** |
| Error relativo | **1.643 %** |

**Interpretación importante:** las 15 referencias utilizadas para estimar la transformación también se utilizaron para calcular estos residuos. Por lo tanto, estas métricas describen el ajuste sobre los puntos de alineación y **no son una validación independiente** de la exactitud física. Para validar la transformación se necesitan referencias adicionales que no participen en el ajuste.

### 5.4 Archivos principales

| Archivo | Función |
|---|---|
| `src/post_colmap/align_colmap_to_flu.py` | Estima/aplica la transformación de alineación y genera las poses en FLU. |
| `dataset/v2_0/colmap_reference_positions.txt` | Posiciones físicas medidas de las imágenes de referencia. |
| `results_colmap/v2_0/alignment/poses_drone_FLU.csv` | Tabla de poses transformadas al marco físico FLU. |
| `results_colmap/v2_0/alignment/pose_validation_all.csv` | Resultados de validación de las poses. |

El nombre `poses_drone_FLU.csv` corresponde al uso dentro del proyecto. La posición derivada de COLMAP es el centro de cámara; no implica que se haya medido y aplicado el desplazamiento físico cámara→centro del cuerpo del Bebop.

### 5.5 Validación de poses

El análisis de las 1,189 poses produjo:

| Clasificación | Cantidad |
|---|---:|
| Válidas | 1,181 |
| Sospechosas | 8 |
| Inválidas | 0 |

Las filas sospechosas requieren inspección antes de utilizarlas sin reservas. Por ejemplo, se identificó un salto espacial atípico en `bebop_001_val_frame_00043`, con una posición reportada aproximada de `(-15.289, -8.515, 6.094)` m. La clasificación como sospechosa no implica que se haya corregido o eliminado automáticamente.

---

## 6. Pipeline de aprendizaje profundo

El flujo desarrollado hasta ahora es:

```text
Cinco secuencias Parrot Bebop 2 + 15 imágenes de referencia
                         │
                         ▼
                Extracción de frames
                         │
                         ▼
             Reconstrucción SfM con COLMAP
                         │
                         ▼
             Exportación de poses de cámara
                         │
                         ▼
        Alineación Umeyama al marco físico FLU
                         │
                         ▼
          Validación y asociación imagen/pose
                         │
                         ▼
          Split por secuencia train / validation
                         │
                         ▼
              Dataset y DataLoader PyTorch
                         │
                         ▼
           Regresión monocular de pose 6-DoF
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
        ResNet-18 (etapa       PoseNet / evolución
         experimental)         (siguiente etapa)
              │                     │
              └──────────┬──────────┘
                         ▼
          Evaluación en rutas no utilizadas
                         │
                         ▼
             Validación física e integración
                  ROS Noetic (pendientes)
```

### 6.1 Preparación de imágenes y etiquetas

La implementación documentada utiliza:

- Imágenes RGB redimensionadas a **224 × 224** píxeles.
- Normalización de imagen con los parámetros de ImageNet.
- Posición normalizada usando la media y desviación estándar calculadas únicamente sobre el conjunto de entrenamiento.
- Cuaterniones normalizados antes de calcular la pérdida de orientación o las métricas.

Estadísticas de posición para `v2_0`:

| Coordenada | Media | Desviación estándar |
|---|---:|---:|
| X | 1.47235 | 1.05284 |
| Y | -1.17480 | 0.93395 |
| Z | 0.85308 | 0.57002 |

### 6.2 Arquitectura ResNet-18

La primera arquitectura fue `ResNetPoseRegressor`, implementada en PyTorch. Utiliza ResNet-18 como extractor de características y una cabeza de regresión de siete salidas:

- Tres valores para la posición: `x`, `y`, `z`.
- Cuatro valores para la orientación: `qx`, `qy`, `qz`, `qw`.

### 6.3 Función de pérdida

La función de pérdida combina dos componentes:

**Posición:** error cuadrático medio (MSE) entre la posición predicha y la posición objetivo normalizada.

**Orientación:** pérdida basada en el producto punto de los cuaterniones unitarios:

```text
L_orientation = 1 - abs(q_pred · q_target)
```

El valor absoluto respeta la equivalencia entre `q` y `-q`. La pérdida total utilizada se describe como:

```text
L_total = L_position + L_orientation
```

### 6.4 Optimizador y regularización

El optimizador utilizado en los 14 experimentos fue **Adam**, mediante `torch.optim.Adam`. No se utilizó AdamW.

La configuración base de los experimentos más competitivos fue:

| Parámetro | Configuración |
|---|---|
| Arquitectura | ResNet-18 |
| Dataset | `v2_0` |
| Optimizador | Adam |
| Learning rate | `1e-4` |
| Batch size | 8 |
| Seed | 42 |
| Weight decay | 0 en la configuración base |

En E13 y E14 se incorporaron `ReduceLROnPlateau` y Early Stopping. En E14 también se utilizó `weight_decay = 1e-4` dentro de Adam. Esto es regularización mediante weight decay en Adam; no debe confundirse con el weight decay desacoplado de AdamW.

---

## 7. Experimentación ResNet-18

Se realizaron **14 ejecuciones** para comprobar el pipeline, explorar hiperparámetros, estudiar el efecto de la semilla y evaluar mecanismos de control del entrenamiento.

### 7.1 Historial de entrenamientos

Los errores de posición y orientación de la tabla corresponden a los mejores valores registrados de forma independiente durante cada corrida. **No necesariamente corresponden a una misma época o a un mismo checkpoint.**

| Run | Batch | LR | Seed | Épocas configuradas | Mejor val_loss | Error medio pos. | Error medio angular | Tiempo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E01 | 2 | 1e-4 | 42 | 2 | 0.43314 | 0.8442 m | 24.99° | 5 min 52 s |
| E02 | 1 | 1e-4 | 42 | 4 | 3.08903 | 2.2641 m | 80.27° | 17 min 08 s |
| E03 | 4 | 1e-4 | 42 | 80 | 0.13575 | 0.3858 m | 9.66° | 3 h 22 min |
| E04 | 8 | 1e-4 | 42 | 10 | 0.16001 | 0.4861 m | 10.88° | 23 min 18 s |
| E05 | 4 | 1e-4 | 42 | 10 | 0.17057 | 0.4748 m | 12.45° | 24 min 59 s |
| E06 | 4 | 5e-5 | 42 | 10 | 0.15670 | 0.4532 m | 14.91° | 25 min 49 s |
| E07 | 4 | 2e-4 | 42 | 10 | 0.20869 | 0.5431 m | 12.52° | 25 min 28 s |
| E08 | 8 | 1e-4 | 42 | 80 | **0.11818** | 0.3771 m | 8.81° | 3 h 07 min |
| E09 | 8 | 5e-5 | 42 | 80 | 0.12999 | 0.4230 m | 9.33° | 3 h 08 min |
| E10 | 8 | 1e-4 | 42 | 300 | **0.11818** | **0.3724 m** | 8.81° | 11 h 42 min |
| E11 | 8 | 1e-4 | 123 | 300 | 0.12067 | 0.3857 m | **8.22°** | 11 h 40 min |
| E12 | 8 | 1e-4 | 42 | 2 | 0.24566 | 0.6124 m | 16.45° | 4 min |
| E13 | 8 | 1e-4 | 42 | 120 | 0.13842 | 0.4056 m | 9.18° | 2 h 58 min |
| E14 | 8 | 1e-4 | 42 | 120 | 0.13643 | 0.4017 m | 8.78° | 4 h 29 min |

### 7.2 Interpretación de resultados

- **E08:** se mantiene como checkpoint de referencia por su mejor `val_loss`, equilibrio entre posición y orientación y menor tiempo que E10/E11. Sus métricas destacadas fueron 37.71 cm de error medio de posición y 8.81° de error medio angular.
- **E10:** consiguió el menor error medio de posición reportado (37.24 cm) y empató el mejor `val_loss`, pero necesitó 300 épocas y presentó evidencia de sobreajuste.
- **E11:** obtuvo el menor error angular medio reportado (8.2238°) al cambiar la semilla a 123, pero también mostró evidencia de sobreajuste.
- **E14:** incorporó scheduler, Early Stopping y `weight_decay = 1e-4`. No superó globalmente a E08; su mejor mediana angular reportada fue 8.452°.
- **E12:** fue un *smoke test* de dos épocas para comprobar que las nuevas funciones se integraran y ejecutaran; no se diseñó para encontrar un modelo competitivo.

Resultados destacados entre todos los entrenamientos:

| Indicador | Resultado | Run |
|---|---:|---|
| Menor `val_loss` | 0.118176 | E08 y E10 |
| Menor error medio de posición | 0.3724 m | E10 |
| Menor error medio angular | 8.2238° | E11 |
| Menor mediana de posición | 35.08 cm | E08 |
| Menor mediana angular | 8.452° | E14 |

Los mínimos individuales no deben combinarse como si describieran un solo modelo. E08 es la referencia para la siguiente comparación controlada.

### 7.3 Sobreajuste

Se observó que, en diferentes corridas, la pérdida de entrenamiento continuaba disminuyendo mientras la pérdida de validación dejaba de mejorar o aumentaba. Esto indica que el ajuste de los datos de entrenamiento no se traducía en una mejora equivalente sobre la secuencia de validación.

Los análisis consideran:

- Diferencia entre `train_loss` y `val_loss`.
- Aumento de `val_loss` después de alcanzar su mínimo.
- Pendiente de las métricas al final del entrenamiento.
- Coeficiente de variación para estudiar estabilidad.

E10, E11 y E14 mostraron evidencia clara de sobreajuste. E03, E08 y E09 también presentaron señales que justifican inspeccionar sus curvas. Los umbrales del analizador son heurísticos y no constituyen pruebas matemáticas definitivas.

### 7.4 Herramientas de análisis

Se implementó un analizador de ejecuciones:

```bash
python -m src.analysis_nn.analyze_run
```

Los reportes de cada entrenamiento pueden contener:

| Archivo | Contenido |
|---|---|
| `01_loss.png` | Curvas de `train_loss` y `val_loss` |
| `02_position_error.png` | Error de posición |
| `03_orientation_error.png` | Error angular |
| `04_learning_rate.png` | Evolución del learning rate |
| `05_generalization_gap.png` | Diferencia entre entrenamiento y validación |
| `06_summary.png` | Dashboard de resultados |
| `report.md` | Informe individual |

También se generaron reportes y comparaciones globales, incluidos `analysis/all_reports.md` y `analysis/summaries/`, para comparar pérdidas, errores, tiempos e indicios de sobreajuste.

---

## 8. Conclusión de la etapa ResNet-18

ResNet-18 permitió comprobar la viabilidad técnica de entrenar una red para estimar posición y orientación a partir de una imagen. Se implementó la regresión de siete valores, se entrenó con el dataset v2_0 y se documentaron 14 experimentos.

El resultado más equilibrado y elegido como referencia fue E08. Sin embargo, los experimentos posteriores no lograron mejorar de manera consistente el comportamiento general. Aumentar las épocas, cambiar el learning rate, variar la semilla e introducir mecanismos adicionales de regularización no resolvió de forma concluyente el sobreajuste ni produjo una mejora sostenida.

Esto **no demuestra que ResNet-18 sea incapaz de resolver el problema**. La conclusión es más acotada: con el dataset, la implementación y las configuraciones estudiadas hasta el 10 de noviembre, no se obtuvo una razón suficiente para seguir invirtiendo tiempo en nuevas variaciones de hiperparámetros de la misma arquitectura.

---

## 9. Nueva dirección: PoseNet y sus evoluciones

Durante la reunión del **10 de noviembre de 2026** se presentaron a los asesores los resultados y análisis de ResNet-18. La recomendación fue detener nuevos ajustes de esa arquitectura e investigar PoseNet o alguna evolución posterior que cuente con una implementación compatible con PyTorch.

La siguiente etapa de investigación consiste en:

1. Estudiar el artículo original de PoseNet y su formulación del problema.
2. Revisar los artículos posteriores que lo citan.
3. Identificar las principales modificaciones de arquitectura, función de pérdida y estrategia de entrenamiento.
4. Comparar las alternativas que tengan implementaciones reproducibles en PyTorch.
5. Determinar cuáles se adaptan a una salida de posición 3D y orientación 3D mediante cuaterniones.
6. Seleccionar una arquitectura que pueda entrenarse con el dataset v2_0.
7. Implementarla y compararla con E08 usando el mismo split, las mismas etiquetas y métricas equivalentes.

La elección no debe basarse únicamente en que una red tenga el nombre PoseNet. Hay que revisar qué versión del método se propone, cómo representa la orientación, qué pérdida utiliza, qué datos necesita y si su código puede adaptarse al problema de una sola imagen del Bebop 2.

**Estado al 11 de noviembre:** esta investigación está pendiente. Todavía no se ha seleccionado ni implementado una variante de PoseNet.

---

## 10. Limitaciones actuales

1. **Validación limitada:** las métricas reportadas corresponden a una única secuencia de validación (`bebop_001_val`). No demuestran generalización a otros entornos ni a rutas independientes.
2. **Test pendiente:** no hay resultados finales de un conjunto de prueba independiente documentados en esta versión.
3. **Referencias de alineación:** los residuos de alineación se calcularon sobre las mismas 15 referencias utilizadas para ajustar la transformación; falta una validación con referencias reservadas.
4. **Poses COLMAP:** las etiquetas son estimaciones de reconstrucción, no mediciones absolutas independientes. Una red entrenada con ellas aprende también sus errores.
5. **Filas sospechosas:** ocho poses fueron clasificadas como sospechosas y requieren inspección.
6. **Cámara y cuerpo del dron:** no se ha validado experimentalmente la transformación extrínseca completa cámara→cuerpo.
7. **Sobreajuste:** varias ejecuciones ResNet-18 mostraron diferencias entre entrenamiento y validación.
8. **Recursos de cómputo:** los entrenamientos registrados se ejecutaron en CPU, lo que incrementó los tiempos experimentales.
9. **ROS:** todavía no se ha completado una integración y prueba de inferencia en ROS Noetic con el Bebop.

---

## 11. Entorno de desarrollo

### Equipo local

| Componente | Especificación |
|---|---|
| Portátil | HP Pavilion 15-cw1xxx |
| CPU | AMD Ryzen 5 3500U |
| RAM | 24 GB |
| GPU | AMD Radeon Vega 8 integrada |
| GPU NVIDIA CUDA | No disponible localmente |
| Sistema operativo | Ubuntu 24.04.4 |
| Python | 3.12.3 |
| COLMAP | 3.9.1, sin CUDA |
| PyTorch | 2.14.1+cu130 reportado en el entorno local |
| Dispositivo de entrenamiento documentado | CPU |

Se verificó también un entorno Google Colab con GPU NVIDIA T4 para pruebas de disponibilidad y operaciones básicas de PyTorch. Los 14 experimentos resumidos en este README se registraron como entrenamientos locales en CPU; no deben atribuirse a la T4.

### Dependencias principales

El proyecto utiliza PyTorch, torchvision, NumPy, OpenCV, pandas, matplotlib, scikit-learn, tqdm y Pillow. Las versiones concretas deben verificarse en `requirements.txt` y en el entorno activo al reproducir experimentos.

### Activar el entorno virtual

```bash
cd ~/drone-6dof-pose-estimation
source .venv/bin/activate
```

Comprobar las versiones y el dispositivo disponible:

```bash
python --version
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device:', 'cuda' if torch.cuda.is_available() else 'cpu')"
```

---

## 12. Estructura del repositorio

La siguiente estructura resume las carpetas y scripts principales documentados para el flujo actual. Los artefactos generados pueden variar entre ejecuciones; verificar el contenido real del checkout antes de asumir que todos los archivos están presentes.

```
cd /data/drone-6dof-pose-estimation

# Crear el archivo dentro del proyecto
echo "# Estructura del Proyecto" > ESTRUCTURA.md
echo '```text' >> ESTRUCTURA.md

# Ejecutar tree limitando el contenido y evitando que se lea a sí mismo (ESTE ES EL QUE HAY QUE REPETIR)
tree -a --dirsfirst --filelimit 20 -I ".git|venv|__pycache__|ESTRUCTURA.md" >> ESTRUCTURA.md

echo '```' >> ESTRUCTURA.md
```


```text
drone-6dof-pose-estimation/
├── dataset/
│   └── v2_0/
│       ├── frames_all/
│       ├── poses_split.csv
│       └── colmap_reference_positions.txt
├── src/
│   ├── pre_colmap/
│   ├── post_colmap/
│   │   └── align_colmap_to_flu.py
│   ├── neuralNetwork/
│   │   ├── dataset.py
│   │   ├── model.py
│   │   ├── train.py
│   │   └── test_resnet18.py
│   └── analysis_nn/
│       └── analyze_run.py
├── results_colmap/              # Artefactos locales de COLMAP/alineación
│   └── v2_0/
│       └── alignment/
│           ├── poses_drone_FLU.csv
│           └── pose_validation_all.csv
├── outputs_nn/                  # Checkpoints e historiales de entrenamiento
│   └── resnet18/
├── analysis/                    # Reportes y comparaciones generadas
├── .gitignore
├── README.md
└── requirements.txt
```

Los datos, reconstrucciones y checkpoints pueden ocupar mucho espacio. Según la política actual del repositorio, `dataset/`, `outputs_nn/` y `results_colmap/` se mantienen fuera de Git. Se recomienda versionar código, documentación y archivos de configuración, no subir datos crudos ni resultados pesados sin una decisión explícita.

---

## 13. Scripts principales

| Script / ruta | Responsabilidad |
|---|---|
| `src/pre_colmap/` | Preparación de datos y etapas previas a la reconstrucción COLMAP. |
| `src/post_colmap/align_colmap_to_flu.py` | Alineación de poses COLMAP al sistema FLU y escala métrica. |
| `src/neuralNetwork/dataset.py` | Dataset PyTorch para cargar imágenes y poses. |
| `src/neuralNetwork/model.py` | Definición del modelo de regresión ResNet-18. |
| `src/neuralNetwork/train.py` | Entrenamiento de la red. |
| `src/neuralNetwork/test_resnet18.py` | Pruebas/evaluación del modelo ResNet-18, según las opciones de la versión actual. |
| `src/analysis_nn/analyze_run.py` | Análisis y generación de reportes de una ejecución. |

Para consultar las opciones exactas admitidas por la versión local del entrenamiento:

```bash
python src/neuralNetwork/train.py --help
```

El comando de ejecución utilizado como punto de entrada en el estado actual es:

```bash
python src/neuralNetwork/train.py
```

Los argumentos deben ajustarse consultando `--help`; no se deben asumir parámetros de versiones anteriores del script.

---

## 14. Próximos pasos

### Prioridad 1 — Investigación de PoseNet

- [ ] Leer y resumir el artículo original de PoseNet.
- [ ] Revisar trabajos que lo citan e identificar sus evoluciones.
- [ ] Comparar arquitecturas, representación de orientación y funciones de pérdida.
- [ ] Localizar implementaciones PyTorch y revisar su reproducibilidad.
- [ ] Seleccionar una arquitectura candidata compatible con el dataset v2_0.

### Prioridad 2 — Comparación controlada

- [ ] Conservar E08 como baseline de referencia.
- [ ] Entrenar la arquitectura seleccionada con el mismo split y preprocesamiento.
- [ ] Comparar error medio y mediano de posición y orientación.
- [ ] Comparar curvas de entrenamiento/validación, tiempos e inferencia.
- [ ] Mantener separado el conjunto de test hasta la selección final.

### Prioridad 3 — Validación de etiquetas y pose

- [ ] Revisar las ocho poses sospechosas.
- [ ] Confirmar la asignación exacta de las 15 referencias en `poses_split.csv`.
- [ ] Validar la alineación con puntos físicos no usados para ajustarla.
- [ ] Definir la transformación cámara→cuerpo del Bebop si la salida requerida es la pose del cuerpo.
- [ ] Evaluar con una referencia externa independiente, por ejemplo Vicon si está disponible.

### Prioridad 4 — Integración y cierre

- [ ] Medir latencia de inferencia y tamaño del modelo seleccionado.
- [ ] Probar inferencia offline con imágenes nuevas del Bebop.
- [ ] Integrar la publicación de pose en ROS Noetic.
- [ ] Validar convenciones de coordenadas, orden del cuaternión y marco ROS.
- [ ] Documentar resultados, limitaciones y conclusiones finales.

---

## 15. Cronograma restante

| Periodo | Actividad | Estado al 11 nov. |
|---|---|---|
| 1 sep – 27 nov | Periodo total del proyecto | En curso |
| Hasta 13 nov | Cerrar etapa ResNet-18 y estudiar alternativas | ResNet-18 documentada; investigación PoseNet iniciada como siguiente tarea |
| 9 – 20 nov | Pruebas de inferencia e integración ROS/Bebop | Pendiente; sujeto a selección y calidad de la nueva arquitectura |
| 16 – 23 nov | Validación final, métricas y visualizaciones | Pendiente |
| 23 – 27 nov | Documentación final, limpieza del repositorio y conclusiones | Pendiente |

Las actividades pueden ajustarse según los resultados de la investigación de PoseNet. La prioridad es obtener una comparación reproducible y una evaluación honesta, no completar una integración ROS apresurada sin un modelo validado.

---

## 16. Criterios para reportar resultados

Toda comparación entre arquitecturas debe especificar:

- Versión del dataset y archivos de poses utilizados.
- Secuencias incluidas en train, validation y test.
- Número de imágenes registradas y descartadas.
- Arquitectura, pesos iniciales y configuración de entrenamiento.
- Preprocesamiento y estadísticas de normalización.
- Optimizador, learning rate, batch size, scheduler, regularización y semilla.
- Mejor época y criterio para seleccionar el checkpoint.
- Error medio y mediano de posición en metros.
- Error medio y mediano angular en grados.
- Tiempo de entrenamiento, latencia de inferencia y hardware.
- Curvas de entrenamiento/validación y análisis de sobreajuste.

Las métricas contra etiquetas COLMAP alineadas evalúan la concordancia del modelo con esas etiquetas. No demuestran por sí mismas precisión física absoluta. Las afirmaciones de exactitud física requieren referencias independientes y una calibración documentada.

---

**Última actualización: 11 de noviembre de 2026.**
