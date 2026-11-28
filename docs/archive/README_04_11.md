# Drone 6-DoF Pose Estimation — README unificado

**Periodo del proyecto:** 1 de septiembre – 27 de noviembre de 2026  
**Última actualización:** 28 de octubre de 2026  
**Plataforma prevista:** Parrot Bebop 2  
**Objetivo:** estimar la pose 6-DoF del dron a partir de una imagen de su cámara, con salida de posición y orientación, para su futura integración con ROS Noetic.

> **Nota de fusión.** Este README integra las tres versiones previas (7 oct, 21 oct y 28 oct de 2026). La sección de **estado actual** refleja la información más reciente (28 oct): extracción de 1,299 imágenes de cinco videos a ~2 FPS con recortes individuales y 15 fotografías de referencia con coordenadas físicas medidas. Los resultados de la ronda de doce videos (21 oct) —reconstrucción COLMAP, 609 imágenes registradas y baseline ResNet-18 entrenado 20 épocas— se conservan como **hito previo y base metodológica reutilizable**. Si la reconciliación entre ambas rondas no es correcta, debe corregirse antes de dar por válido este documento.

---

## 1. Resumen del proyecto

Este proyecto investiga si una red neuronal convolucional puede estimar la pose 6-DoF asociada a una imagen de interior.

Una pose 6-DoF comprende:

- **Posición:** \(x, y, z\)
- **Orientación:** tres grados de libertad rotacionales, representados por un cuaternión unitario \(q_x, q_y, q_z, q_w\)

La salida de regresión prevista contiene siete valores numéricos:

```text
[x, y, z, qx, qy, qz, qw]
```

Un cuaternión usa cuatro valores para representar una rotación de tres grados de libertad. Los cuaterniones predichos deben normalizarse y la evaluación de orientación debe tener en cuenta que \(q\) y \(-q\) representan la misma rotación.

El dataset actual proviene de secuencias de interior grabadas con un Parrot Bebop 2. Los frames se extrajeron y procesaron con COLMAP, y las poses de cámara exportadas se usan como **etiquetas de pose estimadas**, no como ground truth independiente.

El pipeline reproducible imagen→pose y un baseline ResNet-18 están implementados. Quedan pendientes: la alineación métrica, la validación independiente, la evaluación final en test y la transformación de pose de cámara a pose del cuerpo del dron.

---

## 2. Objetivos

1. Revisar y aplicar métodos de estimación visual de pose y las herramientas necesarias para implementarlos.
2. Construir un dataset de imágenes a partir de secuencias de video del Bebop 2 y asociar las imágenes registradas con poses de cámara estimadas por COLMAP.
3. Inspeccionar la calidad de la reconstrucción y documentar las limitaciones de usar poses de COLMAP como etiquetas de entrenamiento.
4. Implementar un baseline ResNet-18 que regrese posición y orientación a partir de una imagen.
5. Evaluar errores de posición y orientación en secuencias de video reservadas.
6. Investigar cómo alinear la reconstrucción con un marco de coordenadas físico y una escala métrica.
7. Explorar inferencia o integración con ROS y el Bebop, si el tiempo y la calidad del modelo lo permiten.
8. Comparar arquitecturas adicionales solo si el baseline está completo y el cronograma lo permite.

El entregable central es un pipeline imagen→pose funcional y evaluado, con una descripción clara de sus limitaciones. Arquitecturas adicionales, Gaussian Splatting y un dataset con una segunda cámara son extensiones opcionales.

---

## 3. Cronograma

El proyecto se ejecuta del 1 de septiembre al 27 de noviembre de 2026. El plan refleja el estado al 28 de octubre y prioriza terminar un baseline fiable antes que extensiones opcionales.

| Fechas objetivo | Hito | Estado |
|---|---|---|
| Sep 1–25 | Revisión del estado del arte y familiarización con herramientas | Completado / continúa según necesidad |
| Sep 21–Oct 13 | Captura de secuencias de interior, extracción de frames, COLMAP | Completado en la ronda de 12 videos (609 imágenes registradas) |
| Oct 7–9 | Experimento práctico PyTorch + primera prueba COLMAP | Completado |
| Oct 9–12 | Metodología del dataset + primera adquisición Bebop 2 | Completado |
| Oct 12–23 | Experimentos CNN/regresión + primera implementación ResNet-18 | Completado (20 épocas, mejor epoch 16) |
| Oct 13–20 | Inspección de etiquetas, split por video y pipeline PyTorch | Completado |
| Oct 23–30 | Primera evaluación cuantitativa del baseline | En curso / siguiente prioridad |
| Oct 28–Nov 6 | Nueva extracción (5 videos, 1,299 frames, 2 FPS) + 15 fotos de referencia | Completado: extracción y referencias registradas |
| Oct 30–Nov 6 | Reconstrucción COLMAP sobre el set actual y alineación métrica | Pendiente |
| Nov 6–13 | Mejora del baseline y resultados cuantitativos definitivos | Planificado |
| Nov 9–20 | Integración ROS + Parrot Bebop 2 | Planificado; alcance según calidad del baseline |
| Nov 16–23 | Validación final, métricas y visualizaciones | Planificado |
| Nov 23–27 | Documentación final, limpieza del repositorio y conclusiones | Planificado |

Los fines de semana no forman parte del cronograma planificado y se tratan como buffer adicional.

---

## 4. Estrategia de desarrollo

El proyecto sigue una estrategia *implementation-first*:

1. Revisar un concepto cuando sea necesario.
2. Implementarlo en PyTorch.
3. Ejecutar un experimento controlado.
4. Inspeccionar predicciones, pérdidas, gradientes y métricas.
5. Modificar parámetros o probar deliberadamente casos de fallo.
6. Documentar el resultado.
7. Aplicar la lección a la tarea real de estimación de pose.

Un ejercicio separado con MNIST **no es un hito obligatorio**. Las comprobaciones locales y en Colab ya verificaron el forward pass, la salida de regresión, el cálculo de pérdida, el cálculo de gradientes y la actualización del optimizador. Los siguientes pasos de aprendizaje deben usar el dataset real imagen-pose siempre que sea posible.

---

## 5. Metodología general

Pipeline actual:

```text
5 videos Bebop 2 (ronda actual) / 12 videos (ronda previa)
             │
             ▼
      Extracción de frames (~2 FPS, recortes por video)
             │
             ▼
  data/frames/<video>/ y data/frames_colmap_all/
             │
             ▼
      Extracción de características COLMAP
             │
             ▼
      Matching exhaustivo
             │
             ▼
      Structure-from-Motion conjunta
             │
             ▼
  Inspección de la reconstrucción e imágenes registradas
             │
             ▼
  Exportación de poses a data/poses_colmap.csv
             │
             ▼
  Validación imagen/pose y convenciones
             │
             ▼
 Split por video completo en train / val / test
             │
             ▼
  Dataset y DataLoader PyTorch
             │
             ▼
  Regresión ResNet-18 imagen→pose
             │
             ▼
  Evaluación en secuencias reservadas
             │
             ▼
 Alineación métrica (15 fotos de referencia) / inferencia ROS (opcional)
```

Los scripts de exportación, validación y split están en `src/`: `export_colmap_poses.py`, `validate_poses.py` y `split_dataset.py`. Los scripts hacen el flujo repetible, pero los nombres de video y las asignaciones del split son específicos de este dataset Bebop y deben revisarse al usar datos nuevos.

Las etiquetas de pose actuales provienen de COLMAP procesando las mismas imágenes Bebop usadas como entrada del modelo. Por tanto, **no son mediciones de ground truth independientes**. El proyecto no usa la odometría del Bebop como fuente principal de etiquetas y todavía no usa mediciones de Vicon. La validación independiente sigue siendo deseable y debe reportarse por separado de la concordancia con COLMAP.

---

## 6. Representación de la pose y convenciones

### 6.1 Formato de salida

`[x, y, z, qx, qy, qz, qw]`

- `x, y, z`: posición (metros tras la alineación métrica; unidades de reconstrucción COLMAP mientras no exista alineación).
- `qx, qy, qz, qw`: cuaternión de orientación normalizado.

### 6.2 Marco de coordenadas deseado: FLU (Forward–Left–Up)

- `+X`: hacia delante.
- `+Y`: hacia la izquierda.
- `+Z`: hacia arriba.

Roll, pitch y yaw pueden añadirse para interpretar resultados, pero el formato principal de orientación será el cuaternión.

### 6.3 Cámara frente a cuerpo del dron

La cámara integrada del Bebop 2 es la fuente de imagen durante la inferencia final. La posición de referencia usada para entrenar debe corresponder de forma consistente al centro óptico de la cámara o a otro punto definido explícitamente. **No se debe mezclar la pose de la cámara con la del centro del dron sin aplicar la transformación entre ambos.** La transformación cámara→cuerpo debe medirse, obtenerse de especificaciones fiables o calibrarse; no debe asumirse silenciosamente la identidad.

### 6.4 Cuaterniones

- Deben normalizarse antes de calcular pérdidas o métricas de orientación.
- La ambigüedad de signo (\(q\) y \(-q\)) debe manejarse en la pérdida y en la evaluación.
- La evaluación de orientación debe usar error angular invariante al signo, no resta ingenua de ángulos de Euler.

---

## 7. Etiquetas de pose y sus limitaciones

### 7.1 Archivo de poses

El archivo exportado es:

```text
data/poses_colmap.csv
```

Contiene una fila por imagen registrada y se espera que incluya:

```text
image_name, x, y, z, qx, qy, qz, qw
```

Debe comprobarse el encabezado real del CSV antes de ejecutar scripts que dependan de nombres exactos de columnas.

### 7.2 Resultados de validación (ronda de 12 videos, 21 oct)

| Comprobación | Resultado |
|---|---:|
| Imágenes con pose exportada | 609 |
| Nombres de imagen únicos | 609 |
| Imágenes del CSV ausentes en la carpeta | 0 |
| Filas con valores numéricos inválidos | 0 |
| Cuaterniones no normalizados | 0 |

Rangos de coordenadas exportadas:

| Coordenada | Mínimo | Máximo |
|---|---:|---:|
| \(x\) | −2.53 | 4.91 |
| \(y\) | −2.50 | 1.96 |
| \(z\) | −3.49 | 5.23 |

Estos valores están expresados en el sistema de coordenadas de la reconstrucción, tal como los exporta el script actual. **No deben asumirse como metros.**

El número de imágenes registradas varía por secuencia. Una secuencia con menos imágenes registradas no es automáticamente inválida, pero debe inspeccionarse la cobertura y calidad de la reconstrucción.

### 7.3 Advertencias de interpretación

- **Etiquetas estimadas:** las poses de COLMAP son estimaciones de reconstrucción, no ground truth medido de forma independiente.
- **Escala monocular:** una reconstrucción monocular tiene escala global desconocida salvo que se introduzca información métrica.
- **Marco de coordenadas:** el origen y los ejes de COLMAP no están alineados automáticamente con la habitación ni con ROS.
- **Convención de pose:** las extrínsecas almacenadas por COLMAP suelen representar una transformación mundo→cámara. El centro de cámara en el marco de reconstrucción se calcula a partir de rotación y traslación. Verificar que el código de exportación hace que `x, y, z` y el cuaternión describan consistentemente la pose de cámara pretendida.
- **Cámara frente a dron:** la pose de la imagen describe la cámara; no es automáticamente la pose del cuerpo del Bebop.
- **Objetivo de entrenamiento:** un modelo entrenado con estas etiquetas aprende a reproducir las estimaciones de COLMAP y sus errores. Un buen rendimiento en test contra estas etiquetas no demuestra por sí solo localización física precisa.

Antes del entrenamiento final, documentar el significado exacto de la posición y el cuaternión exportados, el orden del cuaternión, la dirección de rotación y el marco de coordenadas.

---

## 8. Marco de coordenadas físico y alineación

### 8.1 Marco objetivo (provisional)

- **Origen:** esquina a nivel del suelo donde se encuentran las redes.
- **Eje X:** horizontal, apuntando hacia el interior del espacio en la dirección de vista inicial del Bebop.
- **Eje Y:** horizontal y perpendicular a X, siguiendo la otra dirección del espacio.
- **Eje Z:** vertical, positivo hacia arriba.
- **Unidades:** metros, tras una alineación métrica válida.

Esta es la convención objetivo, no el marco actual de COLMAP. La ubicación física exacta de la cámara en el primer frame aún no se ha establecido. La primera imagen no debe asignarse automáticamente a la posición \((0,0,0)\) solo porque la grabación empezara cerca de la esquina de referencia.

### 8.2 Transformación de similitud

Para posiciones:

\[
\mathbf{p}_{target} = s R_a \mathbf{p}_{COLMAP} + \mathbf{t}_a
\]

donde \(s\) es el factor de escala, \(R_a\) alinea los ejes y \(\mathbf{t}_a\) establece el origen objetivo. Debe aplicarse una transformación consistente a las orientaciones.

Las fuentes potenciales de alineación incluyen dimensiones medidas de la habitación y posiciones de cámara conocidas, o referencias de posición independientes obtenidas con el sistema Vicon del INAOE. Una sola distancia conocida puede restringir la escala pero no determina por sí sola la alineación completa escala/rotación/traslación.

**Estado:** alineación física, escala métrica y mediciones de referencia independientes pendientes. **No describir el CSV actual como ground truth métrico.**

### 8.3 Quince fotografías de referencia con posiciones físicas medidas

Se registraron 15 fotografías con posiciones físicas conocidas. Estas referencias se usarán para alinear la reconstrucción de COLMAP con el marco del entorno y determinar la escala en metros.

| Foto | X (m) | Y (m) | Z (m) |
|---|---:|---:|---:|
| 001 | 0.00 | 0.00 | 0.00 |
| 002 | 1.00 | 0.00 | 0.00 |
| 003 | 0.00 | −1.00 | 0.00 |
| 004 | 1.00 | −1.00 | 0.00 |
| 005 | 1.63 | 0.00 | 0.00 |
| 006 | 0.00 | −2.00 | 0.00 |
| 007 | 2.00 | −2.00 | 0.00 |
| 008 | 1.00 | −1.00 | 0.76 |
| 009 | 1.00 | −1.00 | 0.52 |
| 010 | 1.00 | −1.00 | 1.10 |
| 011 | 0.00 | −1.50 | 0.00 |
| 012 | 2.00 | −2.00 | 0.59 |
| 013 | 2.00 | −2.00 | 0.76 |
| 014 | 2.00 | −2.00 | 1.10 |
| 015 | 2.00 | −2.00 | 0.52 |

Estas coordenadas representan las posiciones físicas comunicadas para las fotografías de referencia. Antes de usarlas debe confirmarse que el punto físico medido corresponde al mismo punto que representa la pose extraída de COLMAP. Si las medidas se refieren a la posición del dron pero COLMAP estima el centro óptico de la cámara, debe considerarse el desplazamiento entre ambos. No debe suponerse que los nombres `001`–`015` corresponden automáticamente a nombres concretos de archivo: mantener una tabla explícita que relacione cada foto con su archivo de imagen.

### 8.4 Decisiones todavía necesarias

- Si la primera cámara estaba exactamente en la esquina o con un desplazamiento distinto de cero.
- La altura de la cámara sobre el suelo.
- Suficientes mediciones físicas fiables o correspondencias de posición para estimar una transformación de similitud 3D.
- Si se dispone de referencia métrica o medición Vicon.
- La convención exacta de pose y cuaternión en el CSV actual.
- La transformación fija cámara↔cuerpo del Bebop, si se requiere pose del cuerpo.

No restar simplemente la primera posición del CSV para definir el origen de la habitación salvo que esa posición de cámara se sepa correspondiente al origen físico deseado. No asumir que la escala de la reconstrucción COLMAP es métrica.

El modelo inicial puede entrenarse en coordenadas COLMAP si eso permite obtener un baseline útil, pero el error de posición reportado debe expresarse entonces en unidades de reconstrucción. Un dataset alineado separado puede crearse una vez establecida la transformación.

---

## 9. Dataset y captura

### 9.1 Ronda actual (28 oct 2026)

- [x] Se seleccionaron **cinco videos** del entorno interior.
- [x] Se definieron recortes individuales para evitar partes no deseadas al principio o al final.
- [x] Se extrajeron imágenes a aproximadamente **2 FPS** → **1,299 imágenes**.
- [x] Cada imagen se guardó en la carpeta de su video y en una carpeta plana para COLMAP.
- [ ] Revisar visualmente nitidez, desenfoque y solapamiento.
- [ ] Ejecutar la reconstrucción de COLMAP sobre este set.
- [ ] Registrar las 15 fotografías de referencia con medidas físicas en la reconstrucción.
- [ ] Estimar escala en metros y transformación al marco FLU del entorno.
- [ ] Validar la alineación con distancias de referencia no usadas para ajustarla.
- [ ] Exportar las poses y crear los conjuntos de entrenamiento, validación y prueba.
- [ ] Entrenar y evaluar la CNN sobre este set.
- [ ] Integrar la inferencia con ROS Noetic y el Bebop 2.

**Importante:** COLMAP proporciona poses estimadas y una reconstrucción que inicialmente tiene escala y marco arbitrarios. No deben tratarse automáticamente como verdad absoluta. La escala y la alineación deben validarse con las medidas físicas.

### 9.2 Ronda previa (21 oct 2026) — referencia metodológica

- Doce videos de interior grabados con el Parrot Bebop 2.
- 646 frames extraídos; COLMAP (feature extraction, matching exhaustivo, SfM conjunta) completado.
- 609 imágenes registradas en el modelo seleccionado (`sparse/1`).
- Poses exportadas a `data/poses_colmap.csv`, validación básica superada.
- Split por video preparado (410 train / 77 val / 122 test).
- Dataset y DataLoader PyTorch implementados.
- Modelo ResNet-18 de siete salidas y bucle de entrenamiento implementados.
- **Entrenamiento de 20 épocas completado.** Mejor checkpoint en `outputs/resnet18/best_model.pth`; mejor epoch 16; `val loss = 0.09146746872113896`.
- **Pendiente:** evaluación final en test y alineación métrica.

Las secuencias de la ronda previa son:

```text
bebop_001_desde_piso
bebop_002_avance_bajo
bebop_003_elevacion
bebop_004_avance_elevacion
bebop_005_pared_1
bebop_006_pared_2
bebop_007_avance_giro
bebop_008_diagonal
bebop_009_esquina_opuesta
bebop_010_recorrido_lateral
bebop_011_recorrido_circular
bebop_012_recorrido_completo
```

El split por video de esa ronda se define en `VIDEO_SPLITS` dentro de `src/split_dataset.py`:

| Split | Secuencias |
|---|---|
| Train | `bebop_001_desde_piso`, `bebop_002_avance_bajo`, `bebop_003_elevacion`, `bebop_004_avance_elevacion`, `bebop_005_pared_1`, `bebop_007_avance_giro`, `bebop_009_esquina_opuesta`, `bebop_012_recorrido_completo` |
| Validation | `bebop_008_diagonal`, `bebop_010_recorrido_lateral` |
| Test | `bebop_006_pared_2`, `bebop_011_recorrido_circular` |

Conteos: **410 train / 77 val / 122 test = 609 imágenes**. Salida: `data/poses_colmap_split.csv` con columna `split`.

> Este split corresponde a la ronda de 12 videos. Para la ronda actual de 5 videos, la separación provisional indicada por el nombre es: `bebop_001_val` para validación y `bebop_002_train`–`bebop_005_train` para entrenamiento. **Todavía no hay conjunto de test independiente**; para una prueba final más independiente conviene grabar uno o dos recorridos nuevos otro día y mantenerlos completamente fuera del entrenamiento y de la selección de hiperparámetros.

### 9.3 Estructura de carpetas (ronda actual)

```text
drone-6dof-pose-estimation/
├── src/
│   └── extract_frames.py
└── data/
    ├── videos/
    │   ├── bebop_001_val.avi
    │   ├── bebop_002_train.avi
    │   ├── bebop_003_train.avi
    │   ├── bebop_004_train.avi
    │   └── bebop_005_train.avi
    ├── frames/
    │   ├── bebop_001_val/
    │   ├── bebop_002_train/
    │   ├── bebop_003_train/
    │   ├── bebop_004_train/
    │   └── bebop_005_train/
    └── frames_colmap_all/
        └── (todas las imágenes extraídas, en una sola carpeta)
```

`data/frames/<video>/` facilita revisar cada grabación por separado; `data/frames_colmap_all/` contiene todas las imágenes juntas para una única reconstrucción COLMAP.

Los nombres de archivo incluyen el video, el tiempo original aproximado en milisegundos y el índice de frame. Ejemplo: `bebop_001_val_t000005000_f000150.jpg`.

### 9.4 Videos y recortes (ronda actual)

Archivos de **856 × 480 píxeles** y ~**30 FPS**.

| Archivo | Duración aprox. | Inicio descartado | Final descartado | Frames extraídos | Uso previsto |
|---|---:|---:|---:|---:|---|
| `bebop_001_val.avi` | 172.10 s | 5 s | 5 s | 325 | Validación provisional |
| `bebop_002_train.avi` | 84.10 s | 0 s | 2 s | 165 | Entrenamiento |
| `bebop_003_train.avi` | 112.57 s | 0 s | 2 s | 222 | Entrenamiento |
| `bebop_004_train.avi` | 145.53 s | 5 s | 7 s | 268 | Entrenamiento |
| `bebop_005_train.avi` | 170.03 s | 5 s | 6 s | 319 | Entrenamiento |
| **Total** | | | | **1,299** | |

Criterios de elección: los videos 002 y 003 se grabaron de día con luces apagadas y encendidas, respectivamente; 004 y 005 se grabaron de noche con recorridos parecidos; 001 se reservó provisionalmente para validación. La separación por nombre es solo una propuesta inicial y debe revisarse antes de entrenar.

### 9.5 Cómo ejecutar la extracción de frames

Requisitos: desde la raíz del repositorio, activar el entorno virtual y comprobar que los videos están en `data/videos/` y el script en `src/extract_frames.py`.

**Ejecución normal (recortes por video):**

```bash
python src/extract_frames.py --fps 2 --cut-mode per-video
```

Esta es la ejecución que produjo las 1,299 imágenes registradas.

**Cambiar los recortes:** editar el diccionario `VIDEO_CUTS` en `src/extract_frames.py`:

```python
VIDEO_CUTS = {
    "bebop_001_val.avi":   {"start_seconds": 5, "end_seconds": 5},
    "bebop_002_train.avi": {"start_seconds": 0, "end_seconds": 2},
    "bebop_003_train.avi": {"start_seconds": 0, "end_seconds": 2},
    "bebop_004_train.avi": {"start_seconds": 5, "end_seconds": 7},
    "bebop_005_train.avi": {"start_seconds": 5, "end_seconds": 6},
}
```

`start_seconds` es el tiempo descartado al principio; `end_seconds` el descartado al final.

**Recorte global para todos los videos:**

```bash
python src/extract_frames.py --fps 2 --cut-mode global --start-seconds 5 --end-seconds 2
```

**Cambiar la frecuencia** (p. ej. 3 FPS):

```bash
python src/extract_frames.py --fps 3 --cut-mode per-video
```

No aumentar la frecuencia automáticamente. Primero inspeccionar imágenes y evaluar el registro COLMAP. Si el movimiento entre imágenes es demasiado grande y hay poco solapamiento, comparar con 3–4 FPS.

**Limpiar y volver a extraer:**

```bash
python src/extract_frames.py --fps 2 --cut-mode per-video --clean-output
```

> **Precaución:** `--clean-output` elimina los `.jpg` existentes en las ubicaciones de salida. Copiar o respaldar antes lo que se quiera conservar. No mezclar extracciones de distintas frecuencias o recortes sin limpiar.

**Comprobar el número de imágenes:**

```bash
find data/frames_colmap_all -maxdepth 1 -type f -name '*.jpg' | wc -l
```

Resultado esperado para la extracción actual: `1299`.

### 9.6 Reglas para mantener el dataset fiable

- No mezclar imágenes de una misma secuencia o frames casi idénticos entre entrenamiento y prueba.
- No usar el conjunto de prueba para elegir hiperparámetros.
- Mantener una copia de los videos originales.
- Registrar la frecuencia, los recortes y el script exacto usado en cada extracción.
- No borrar resultados de COLMAP anteriores sin respaldarlos.
- Guardar la transformación de alineación, escala y convención de ejes en un archivo documentado.
- Separar claramente medidas físicas, estimaciones de COLMAP y predicciones de la CNN.
- Anotar limitaciones de iluminación, desenfoque, movimiento y cobertura del entorno.

---

## 10. Flujo COLMAP y comprobaciones de calidad

Etapas del flujo COLMAP (ronda previa ya completada; ronda actual pendiente):

1. Extraer frames de los videos fuente.
2. Ejecutar extracción de características.
3. Ejecutar matching exhaustivo.
4. Generar la reconstrucción conjunta.
5. Exportar poses de las imágenes registradas.
6. Validar nombres de imagen, campos numéricos y normas de cuaternión.

Comprobaciones de calidad recomendadas:

- Número de imágenes registradas por secuencia fuente.
- Que todas las secuencias estén conectadas en la reconstrucción conjunta.
- Que ninguna secuencia tenga muy pocas imágenes registradas.
- Distribución espacial de los centros de cámara reconstruidos.
- Orientaciones de cámara y su plausibilidad con los movimientos grabados.
- Artefactos de reconstrucción, outliers y posible deriva.
- Confirmación de la convención de pose implementada por el script de exportación.
- Que imágenes de distintos videos se hayan reconstruido en un modelo compartido consistente.

La existencia de una pose en el CSV confirma que la imagen fue registrada y exportada; **no garantiza que la pose sea físicamente precisa**.

La reconstrucción puede ejecutarse en Google Colab, pero no debe asumirse que la GPU acelerará todas las etapas de COLMAP: depende de la versión, configuración y operación. Conviene guardar el notebook, los parámetros, los registros de ejecución y los resultados descargados.

No volver a ejecutar extracción de características o matching exhaustivo sin un motivo concreto. Si un cambio posterior en la reconstrucción es necesario, documentar la configuración y regenerar los artefactos dependientes de forma consistente.

---

## 11. División train/val/test

Los frames adyacentes de un video están altamente correlacionados. Un split aleatorio por imagen podría colocar frames casi idénticos en train y test y exagerar el rendimiento. Por eso el split se hace **por secuencia de video completa**, no por imagen individual.

- **Ronda previa (12 videos):** 410 train / 77 val / 122 test (ver sección 9.2).
- **Ronda actual (5 videos):** separación provisional por nombre: `bebop_001_val` → validación; `bebop_002_train`–`bebop_005_train` → entrenamiento. **Falta un conjunto de test independiente.** Para una prueba final más independiente, grabar uno o dos recorridos nuevos otro día y mantenerlos completamente fuera del entrenamiento y de la selección de hiperparámetros.

Un split a nivel de secuencia reduce la fuga de información por frames adyacentes, pero todos los videos se grabaron en el mismo entorno general. La evaluación mide generalización a rutas reservadas dentro de este entorno, no a habitaciones o entornos completamente nuevos. Reservar `test` para la evaluación final y usar `val` para selección de modelo.

---

## 12. Arquitectura del modelo

Modelo inicial: ResNet-18 como extractor visual con la capa de clasificación reemplazada por una cabeza de regresión.

```text
                   Image
                     │
                     ▼
                 ResNet-18
                     │
                     ▼
               Visual features
                     │
                     ▼
                Regression head
                     │
             ┌───────┴───────┐
             ▼               ▼
          Position        Orientation
           x, y, z       qx, qy, qz, qw
```

Salida prevista: `[x, y, z, qx, qy, qz, qw]`.

El cuaternión de salida se normaliza antes de calcular pérdidas o métricas de orientación. La implementación debe manejar la ambigüedad de signo \(q \sim -q\).

ResNet-18 es el baseline obligatorio. ResNet-34 y EfficientNet-B0 son candidatos para comparación opcional si el baseline funciona y el cronograma lo permite.

---

## 13. Pipeline de entrenamiento

Pipeline implementado en `src/train.py`:

1. Cargar `data/poses_colmap_split.csv`.
2. Leer cada imagen y su etiqueta de pose mediante el dataset PyTorch.
3. Redimensionar y normalizar las imágenes.
4. Normalizar los objetivos de posición usando estadísticas calculadas **solo** con el split de entrenamiento.
5. Normalizar cuaterniones predichos para los cálculos de orientación.
6. Calcular pérdidas de posición y orientación.
7. Entrenar con retropropagación y optimizador.
8. Monitorizar pérdida/métricas de train y val.
9. Guardar el mejor checkpoint según rendimiento en validación.
10. Evaluar el checkpoint seleccionado en el conjunto de test reservado (evaluación final pendiente).

Pérdida conceptual:

\[
L = L_{position} + \lambda L_{rotation}
\]

Las pérdidas de posición y rotación tienen escalas y unidades distintas; la implementación y los pesos deben documentarse al comparar experimentos. La formulación de rotación debe respetar la equivalencia de signo: `q` y `-q` representan la misma rotación.

Comando de la ronda previa (20 épocas):

```bash
python -u -m src.train --epochs 20 --batch-size 8
```

Configuración por defecto: ResNet-18 preentrenado en ImageNet, salida de siete valores, batch size 8, learning rate `1e-4`, semilla 42. Verificar opciones disponibles con `python -m src.train --help`.

Salidas: `outputs/resnet18/best_model.pth` y `outputs/resnet18/history.json`. Todas las estadísticas de preprocesado deben ajustarse solo con datos de entrenamiento. El conjunto de validación se usa para selección de modelo; el de test no debe usarse repetidamente para ajustar hiperparámetros.

Configuración inicial del proyecto: imagen de entrada 224 × 224 px con normalización ImageNet. Confirmar estos parámetros en el script de entrenamiento vigente antes de ejecutarlo.

---

## 14. Evaluación

Métricas iniciales:

- Error de posición en el sistema de coordenadas de las etiquetas.
- Error angular de orientación en grados.
- Pérdidas de entrenamiento y validación.
- Rendimiento en el conjunto de test.
- Latencia de inferencia.
- Tamaño del modelo y coste computacional cuando sea relevante.

Si las etiquetas permanecen en coordenadas COLMAP, el error de posición está en **unidades de reconstrucción COLMAP**, no en metros. No debe reportarse como metros hasta que exista una alineación métrica establecida.

El error de orientación debe calcularse a partir de rotaciones, no restando ingenuamente ángulos de Euler. Para cuaterniones unitarios \(q_{pred}\) y \(q_{ref}\), puede calcularse un error angular invariante al signo a partir de su rotación relativa usando el producto punto absoluto y recortando valores numéricos al rango válido.

Dado que las etiquetas son generadas por COLMAP, estas métricas cuantifican la concordancia con las estimaciones de COLMAP. **No establecen por sí solas la precisión física absoluta de la pose.** La validación independiente requeriría una referencia externa como posiciones de cámara levantadas topográficamente, Vicon u otro método de medición adecuadamente calibrado.

Los resultados deben incluir la definición del split y el número de imágenes registradas usadas de cada secuencia.

---

## 15. Pose de cámara frente a pose del dron

Las imágenes y etiquetas COLMAP actuales describen poses de cámara. La pose de cámara y la pose del cuerpo del Bebop no son necesariamente idénticas.

Para localización posterior del dron, el sistema debe contemplar la transformación fija cámara→cuerpo. Una vez definida esa transformación y el marco de referencia objetivo, el pipeline previsto es:

```text
Imagen Bebop
     │
     ▼
  ResNet-18
     │
     ▼
Pose de cámara estimada
     │
     ▼
Alineación al marco de coordenadas
     │
     ▼
Transformación cámara→cuerpo Bebop
     │
     ▼
Pose expresada en el marco de referencia ROS seleccionado
```

La extrínseca cámara→cuerpo debe medirse, obtenerse de especificaciones fiables o calibrarse. No debe asumirse silenciosamente la identidad. Este proyecto apunta inicialmente a estimación de pose a partir de imágenes; no reclama control autónomo de vuelo. La integración ROS/Bebop es una prueba posterior de inferencia y compatibilidad de interfaces, sujeta al tiempo y a la calidad del modelo.

---

## 16. Entorno de desarrollo

### Máquina local

- Portátil: HP Pavilion 15-cw1xxx
- CPU: AMD Ryzen 5 3500U
- RAM: 24 GB
- GPU: AMD Radeon Vega 8
- GPU NVIDIA CUDA: no disponible localmente
- SO: Ubuntu 24.04 LTS
- Python: 3.12.3

El portátil se usa para preparación de datos, desarrollo, depuración, experimentos pequeños y evaluación. Google Colab o una GPU NVIDIA disponible pueden usarse para entrenamiento más pesado.

### Bibliotecas principales

PyTorch, torchvision, NumPy, OpenCV, pandas, matplotlib, scikit-learn, tqdm, Pillow. Las dependencias están registradas en `requirements.txt`. Para reproducibilidad, registrar también las versiones usadas en el entrenamiento final.

---

## 17. Entorno virtual Python

El repositorio usa un entorno virtual `.venv`, excluido intencionalmente de Git.

Activar en una terminal nueva:

```bash
cd ~/drone-6dof-pose-estimation
source .venv/bin/activate
```

Verificar Python y el entorno activo:

```bash
which python
python --version
```

Verificar PyTorch y disponibilidad de CUDA:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

En el portátil local se espera CUDA no disponible (sin GPU NVIDIA compatible). Al terminar:

```bash
deactivate
```

Desactivar no elimina el entorno.

---

## 18. Verificación inicial del entorno y del entrenamiento

### Verificación local

- PyTorch y torchvision instalados.
- Forward pass de ResNet-18 con entrada `1 × 3 × 224 × 224` completado.
- Salida estándar de ResNet-18 `1 × 1000` verificada.
- Modelo de regresión modificado produjo salida de seis valores en una prueba técnica inicial.
- Cálculo de pérdida, gradientes, retropropagación y actualización de pesos correctos.
- Ejecución local en CPU.

La prueba de seis salidas fue solo una verificación técnica de las operaciones de entrenamiento. No era el modelo final de siete valores ni usó el dataset real de poses.

### Verificación en Google Colab

La prueba básica de regresión/entrenamiento también se ejecutó en Google Colab con GPU NVIDIA T4.

| Comprobación | Portátil | Colab |
|---|---:|---:|
| PyTorch / torchvision | ✓ | ✓ |
| Forward pass ResNet-18 | ✓ | ✓ |
| Salida de regresión | ✓ | ✓ |
| Cálculo de pérdida | ✓ | ✓ |
| Gradientes y actualización de pesos | ✓ | ✓ |
| GPU CUDA disponible | No | Sí, NVIDIA T4 |

Las versiones de PyTorch instaladas difirieron entre entornos durante estas comprobaciones. Registrar el entorno exacto usado en los experimentos finales.

---

## 19. Estructura del repositorio

```text
drone-6dof-pose-estimation/
├── data/
│   ├── videos/
│   ├── frames/
│   ├── frames_colmap_all/
│   ├── poses_colmap.csv
│   └── poses_colmap_split.csv
├── results/
│   └── colmap_all_12/
│       └── sparse/1_txt/images.txt
├── src/
│   ├── extract_frames.py
│   ├── export_colmap_poses.py
│   ├── validate_poses.py
│   ├── split_dataset.py
│   ├── align_colmap_poses.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── test_resnet18.py
├── outputs/
│   └── resnet18/
│       ├── best_model.pth
│       └── history.json
├── .gitignore
├── README.md
└── requirements.txt
```

Esta es la estructura esperada para el flujo actual, no una garantía de que cada artefacto generado esté trackeado en Git. Inspeccionar el repositorio antes de confiar en una ruta. Los videos crudos, carpetas de imágenes, bases de datos/salidas de reconstrucción COLMAP, entornos virtuales y checkpoints deben manejarse según `.gitignore` y la política de almacenamiento; no commitearlos a ciegas.

---

## 20. Scripts reutilizables

| Archivo | Función | ¿Se utiliza ahora? |
|---|---|---|
| `extract_frames.py` | Extrae imágenes de los videos. | No, si ya tienes los frames actualizados. |
| `validate_poses.py` | Comprueba la consistencia de las poses y los datos de referencia, según su implementación. | Sí, cuando preparemos las nuevas poses o coordenadas. |
| `export_colmap_poses.py` | Exporta las poses reconstruidas por COLMAP a un CSV. | Después de la reconstrucción. |
| `align_colmap_poses.py` | Alinea las coordenadas de COLMAP con el sistema de referencia físico y aplica la transformación y escala definidas en el código. | Después de exportar las poses, adaptándolo a las nuevas referencias. |
| `split_dataset.py` | Divide las imágenes y las poses en conjuntos de entrenamiento, validación y prueba. | No para ejecutar COLMAP; sí posteriormente para entrenar la red neuronal. |
| `dataset.py` | Prepara los datos para entrenar o evaluar el modelo. | No durante la reconstrucción. |
| `model.py` | Define la arquitectura de la red neuronal. | No durante la reconstrucción. |
| `train.py` | Entrena la red neuronal. | Después de preparar y validar el nuevo dataset. |
| `test_resnet18.py` | Evalúa el modelo ResNet-18, según su implementación. | Después del entrenamiento. |

---

## 21. Registro de experimentos

Para cada experimento significativo, registrar:

- Fecha e identificador del experimento.
- Objetivo e hipótesis.
- Versión del dataset y split.
- Número de imágenes y secuencias usadas.
- Arquitectura del modelo y elección de pesos preentrenados.
- Resolución de entrada y preprocesado.
- Método de normalización de posición.
- Convención y normalización de cuaterniones.
- Funciones de pérdida y pesos.
- Optimizador, learning rate, batch size y número de épocas.
- Curvas de entrenamiento y validación.
- Métricas de test, reportadas solo tras la selección de modelo.
- Tiempo de inferencia y hardware.
- Fallos, observaciones y conclusiones.

Guardar archivos de configuración y semillas aleatorias cuando sea posible para reproducir resultados.

---

## 22. Estado actual — 28 de octubre de 2026

### Configuración del proyecto

- [x] Repositorio Git y acceso SSH a GitHub configurados.
- [x] Entorno virtual y bibliotecas principales instalados.
- [x] PyTorch/torchvision locales y operaciones básicas de regresión verificadas.
- [x] Flujo básico de entrenamiento verificado en Google Colab.

### Datos, captura y COLMAP (ronda previa, 21 oct)

- [x] Doce videos Bebop 2 grabados y frames extraídos.
- [x] Feature extraction, matching exhaustivo y reconstrucción conjunta COLMAP completados.
- [x] Poses exportadas a `data/poses_colmap.csv`.
- [x] Validación básica: 609 imágenes registradas únicas, sin imágenes faltantes en el dataset comprobado, sin filas numéricas inválidas, cuaterniones normalizados.
- [x] Split por video establecido: 410 train / 77 val / 122 test.
- [x] Scripts reutilizables de exportación, validación y split preparados.
- [ ] Continuar inspeccionando cobertura de reconstrucción y plausibilidad de poses por secuencia.
- [ ] Reconfirmar convenciones de exportación antes de cualquier transformación de coordenadas.

### Dataset y modelo (ronda previa)

- [x] Dataset PyTorch imagen/pose y preprocesado implementados.
- [x] Normalización de posición ajustada solo con train.
- [x] Modelo ResNet-18 de siete salidas implementado.
- [x] Pérdida de posición/orientación y bucle de validación implementados.
- [x] Entrenamiento de 20 épocas completado.
- [x] Mejor checkpoint en `outputs/resnet18/best_model.pth`; mejor epoch 16; `val loss = 0.09146746872113896`.
- [ ] Ejecutar y documentar la evaluación final reservada de test.
- [ ] Inspeccionar poses predichas y casos de error; guardar gráficos y métricas cuantitativas.
- [ ] Medir latencia de inferencia y tamaño del modelo.

### Ronda actual (28 oct)

- [x] Cinco videos seleccionados con recortes individuales.
- [x] 1,299 imágenes extraídas a ~2 FPS, en `data/frames/<video>/` y `data/frames_colmap_all/`.
- [x] 15 fotografías de referencia con coordenadas físicas medidas registradas.
- [ ] Revisión visual de nitidez, desenfoque y solapamiento.
- [ ] Reconstrucción COLMAP sobre el set actual.
- [ ] Registro de las 15 referencias en la reconstrucción y estimación de escala/alineación al marco FLU.
- [ ] Validación de la alineación con distancias no usadas en el ajuste.
- [ ] Exportación de poses y creación de splits train/val/test (test independiente pendiente).
- [ ] Entrenamiento y evaluación de la CNN sobre el set actual.
- [ ] Integración de inferencia con ROS Noetic y Bebop 2.

### Alineación de coordenadas y validación independiente

- [ ] Definir y establecer el marco físico de la habitación.
- [ ] Establecer la ubicación real de la cámara respecto al origen elegido.
- [ ] Obtener suficientes referencias físicas fiables para estimar escala, rotación y traslación.
- [ ] Alinear poses COLMAP al marco físico si hay referencias adecuadas.
- [ ] Investigar validación independiente con posiciones medidas o Vicon.
- [ ] Determinar la transformación cámara→cuerpo del Bebop antes de reclamar salida de pose del cuerpo.

### Integración y trabajo opcional

- [ ] Probar inferencia offline en imágenes nuevas.
- [ ] Explorar integración ROS/Bebop si la calidad del baseline y el tiempo lo permiten.
- [ ] Comparar ResNet-34 o EfficientNet-B0 solo tras la evaluación del baseline.
- [ ] Considerar una segunda fuente de cámara o Gaussian Splatting solo si responde a una necesidad concreta y no retrasa entregables requeridos.

---

## 23. Próximos pasos inmediatos

La prioridad inmediata es evaluar y entender el primer baseline con datos reales antes de ampliar el alcance del proyecto.

1. Confirmar el checkpoint actual, el archivo de historial, el CSV del dataset y los conteos del split.
2. Revisar visualmente las 1,299 imágenes de la ronda actual (nitidez, desenfoque, solapamiento).
3. Ejecutar la reconstrucción COLMAP sobre `data/frames_colmap_all/` y registrar métricas de reconstrucción (imágenes registradas, puntos 3D, imágenes fuera).
4. Identificar las 15 fotografías de referencia en la reconstrucción, asociarlas con sus coordenadas físicas y estimar la transformación de similitud (escala + rotación + traslación) al marco FLU.
5. Validar la alineación con distancias físicas no usadas en el ajuste y documentar errores.
6. Ejecutar la evaluación final reservada del baseline de la ronda previa (sin usar test para ajustar el modelo).
7. Reportar error de posición en unidades de reconstrucción COLMAP hasta establecer escala métrica, y error angular de orientación en grados.
8. Inspeccionar errores por secuencia y predicciones representativas.
9. Verificar las convenciones de centro de cámara y cuaternión en el script de exportación antes de transformar etiquetas.
10. Medir latencia de inferencia y registrar tamaño del modelo/hardware.
11. Intentar la integración ROS/Bebop solo después de que la inferencia offline sea reproducible y el marco de salida esté claramente definido.

No modificar `data/poses_colmap.csv` in situ. Mantenerlo como fuente exportada de etiquetas COLMAP. Guardar asignaciones de split y futuras etiquetas alineadas/transformadas en archivos separados.

### Comandos reproducibles

Desde la raíz del repositorio con `.venv` activado:

```bash
python src/export_colmap_poses.py
python src/validate_poses.py
python src/split_dataset.py
python -u -m src.train --epochs 20 --batch-size 8
```

Los tres primeros pasos deben volver a ejecutarse cuando cambien el modelo COLMAP, el conjunto de imágenes o la configuración del split. El entrenamiento puede repetirse sin regenerar los CSV si esas entradas no han cambiado. Confirmar argumentos de los scripts con `--help` donde esté soportado.

---

## 24. Control de alcance

### Requerido

- Reconstrucción COLMAP conjunta de las secuencias Bebop (ronda previa de 12 videos; ronda actual de 5 videos con referencias físicas).
- Exportación y validación de etiquetas imagen-pose.
- Split train/val/test por secuencia.
- Dataset y pipeline de carga PyTorch.
- Baseline ResNet-18 con salidas de posición y cuaternión.
- Evaluación cuantitativa en secuencias reservadas.
- Documentación de convenciones de pose, limitaciones de escala de reconstrucción y limitaciones de evaluación.

### Deseable si el tiempo lo permite

- Alineación al marco de coordenadas físico y escala métrica con referencias fiables (15 fotografías de referencia).
- Validación independiente con posiciones medidas o Vicon.
- Prueba de inferencia offline con imágenes Bebop nuevas.
- Integración de mensajes/interfaces ROS.
- Una comparación adicional de arquitectura.

### Opcional / solo tras el baseline

- Comparación con dataset de webcam.
- Experimentos adicionales con ResNet-34 o EfficientNet-B0.
- Gaussian Splatting o generación de imágenes sintéticas.
- Expansión adicional del dataset.

El proyecto no debe depender de completar todas las tecnologías opcionales. Un baseline pequeño, reproducible y correctamente evaluado es preferible a varios métodos sin terminar.

---

## 25. Entregables finales

1. Metodología documentada para generar y comprobar etiquetas de pose basadas en COLMAP a partir de imágenes Bebop.
2. Índice de dataset reproducible con asignaciones train/val/test a nivel de video.
3. Baseline ResNet-18 imagen→pose entrenado, con historial y checkpoint guardados.
4. Resultados cuantitativos reservados de test, métricas de posición/orientación y gráficos de entrenamiento/validación.
5. Discusión de las convenciones de pose de COLMAP, la escala monocular desconocida y la diferencia entre etiquetas estimadas y ground truth físico independiente.
6. Descripción clara de los límites de generalización y casos de fallo.
7. Informe final y repositorio limpio.
8. Integración de inferencia ROS/Bebop si puede completarse y validarse dentro del cronograma restante.

El informe final debe distinguir entre resultados medidos en coordenadas de reconstrucción COLMAP y resultados obtenidos tras una alineación métrica verificada. Una pérdida de validación baja por sí sola **no** es evidencia suficiente de localización física precisa.

---

## 26. Registro de cambios

| Fecha | Cambio o resultado |
|---|---|
| 2026-10-07 | Repositorio Git, entorno virtual, PyTorch/torchvision y flujo básico de entrenamiento verificados en local y Colab. ResNet-18 y regresión de seis salidas probados. |
| 2026-10-21 | Doce videos Bebop procesados con COLMAP; 609 imágenes registradas y poses exportadas a `data/poses_colmap.csv`. Split por video (410/77/122). Baseline ResNet-18 entrenado 20 épocas; mejor epoch 16; `val loss = 0.09146746872113896`. |
| 2026-10-28 | Cinco videos seleccionados con recortes individuales; 1,299 imágenes extraídas a ~2 FPS en `data/frames/` y `data/frames_colmap_all/`. Quince fotografías de referencia con coordenadas físicas medidas registradas. |
| Pendiente | Inspección visual de imágenes y decisión sobre la frecuencia definitiva de la ronda actual. |
| Pendiente | Reconstrucción COLMAP sobre el set actual y registro de métricas. |
| Pendiente | Alineación métrica usando las 15 referencias físicas y validación independiente. |
| Pendiente | Evaluación final del baseline de la ronda previa en test. |
| Pendiente | Entrenamiento y evaluación sobre el set actual. |
| Pendiente | Integración ROS/Bebop. |

---

## 27. Cómo actualizar este README

Después de cada etapa, añadir:

1. **Fecha y objetivo** de la ejecución.
2. **Comando o notebook** utilizado.
3. **Parámetros** relevantes (FPS, recortes, versión de COLMAP, resolución, etc.).
4. **Resultados medidos** (número de imágenes registradas, puntos 3D, errores de alineación, métricas del modelo).
5. **Archivos de salida** y sus ubicaciones.
6. **Problemas observados** y cómo se resolvieron.
7. **Siguiente acción concreta**.

No registrar como resultado confirmado algo que todavía no se haya ejecutado o validado.