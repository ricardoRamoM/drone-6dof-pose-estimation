# Drone 6-DoF Pose Estimation — Estado del proyecto

**Última actualización:** 28 de octubre de 2026  
**Plataforma prevista:** Parrot Bebop 2  
**Objetivo:** estimar la pose 6-DoF del dron a partir de una imagen de su cámara, con salida de posición y orientación, para su futura integración con ROS Noetic.

> Este documento resume el estado conocido del proyecto y cómo reproducir el paso de extracción de imágenes. Debe actualizarse después de cada etapa importante. Los resultados de COLMAP y la alineación métrica todavía deben añadirse cuando se ejecuten y validen.

---

## 1. Objetivo y representación de la pose

El modelo debe estimar:

`[x, y, z, qx, qy, qz, qw]`

- `x, y, z`: posición en metros.
- `qx, qy, qz, qw`: cuaternión de orientación, normalizado.
- El marco de coordenadas deseado es **FLU (Forward–Left–Up)**:
  - `+X`: hacia delante.
  - `+Y`: hacia la izquierda.
  - `+Z`: hacia arriba.
- Roll, pitch y yaw pueden añadirse para interpretar resultados, pero el formato principal de orientación será el cuaternión.

La cámara integrada del Bebop 2 será la fuente de imagen durante la inferencia final. La posición de referencia usada para entrenar debe corresponder consistentemente al centro óptico de la cámara o a otro punto definido explícitamente. No se debe mezclar la pose de la cámara con la del centro del dron sin aplicar la transformación entre ambos.

## 2. Estado actual

- [x] Se seleccionaron cinco videos del entorno interior.
- [x] Se definieron recortes individuales para evitar partes no deseadas al principio o al final.
- [x] Se extrajeron imágenes a aproximadamente **2 FPS**.
- [x] Cada imagen se guardó en la carpeta de su video y también en una carpeta plana para COLMAP.
- [ ] Revisar visualmente nitidez, desenfoque y solapamiento.
- [ ] Ejecutar la reconstrucción de COLMAP.
- [ ] Registrar las 15 fotografías de referencia con medidas físicas en la reconstrucción.
- [ ] Estimar escala en metros y transformación al marco FLU del entorno.
- [ ] Validar la alineación con distancias de referencia no usadas para ajustarla.
- [ ] Exportar las poses y crear los conjuntos de entrenamiento, validación y prueba.
- [ ] Entrenar y evaluar la CNN.
- [ ] Integrar la inferencia con ROS Noetic y el Bebop 2.

**Importante:** COLMAP proporciona poses estimadas y una reconstrucción que inicialmente tiene escala y marco arbitrarios. No deben tratarse automáticamente como verdad absoluta. La escala y la alineación deben validarse con las medidas físicas.

---

## 3. Estructura de carpetas relevante

La estructura utilizada en esta etapa es:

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

Las carpetas `frames/` y `frames_colmap_all/` contienen copias de las mismas imágenes organizadas de dos formas distintas:

- `data/frames/<video>/`: facilita revisar cada grabación por separado.
- `data/frames_colmap_all/`: contiene todas las imágenes juntas para procesarlas en una sola reconstrucción de COLMAP.

Los archivos de imagen incluyen el nombre del video, el tiempo original aproximado en milisegundos y el índice del frame. Por ejemplo:

`bebop_001_val_t000005000_f000150.jpg`

Esto permite identificar de qué grabación procede cada imagen.

---

## 4. Videos y recortes utilizados

Los archivos son de **856 × 480 píxeles** y aproximadamente **30 FPS**.

| Archivo | Duración original aproximada | Inicio descartado | Final descartado | Frames extraídos | Uso previsto |
|---|---:|---:|---:|---:|---|
| `bebop_001_val.avi` | 172.10 s | 5 s | 5 s | 325 | Validación provisional |
| `bebop_002_train.avi` | 84.10 s | 0 s | 2 s | 165 | Entrenamiento |
| `bebop_003_train.avi` | 112.57 s | 0 s | 2 s | 222 | Entrenamiento |
| `bebop_004_train.avi` | 145.53 s | 5 s | 7 s | 268 | Entrenamiento |
| `bebop_005_train.avi` | 170.03 s | 5 s | 6 s | 319 | Entrenamiento |
| **Total** | | | | **1,299** | |

Los conteos anteriores corresponden a la ejecución realizada y comunicada el 28 de octubre de 2026.

### Cómo se eligieron los videos

- Los videos 002 y 003 se grabaron durante el día, con las luces apagadas y encendidas, respectivamente.
- Los videos 004 y 005 se grabaron de noche y sus recorridos son bastante parecidos.
- El video 001 es de otro momento y se reservó provisionalmente para validación.
- Los recorridos son relativamente rápidos y las trayectorias no siguen exactamente la misma ruta.

La separación por nombre es solo una propuesta inicial. Antes de entrenar, debe revisarse si el video 001 representa suficiente diversidad. Para una prueba final más independiente, es preferible grabar uno o dos recorridos nuevos otro día y mantenerlos completamente fuera del entrenamiento y de la selección de hiperparámetros.

---

## 5. Cómo ejecutar la extracción de frames

### Requisitos previos

Desde la raíz del repositorio, activa el entorno virtual si aún no está activo:

```bash
source .venv/bin/activate
```

Comprueba que los videos estén en `data/videos/` y que el script esté en `src/extract_frames.py`.

### Ejecución normal: recortes individuales

El script contiene un diccionario `VIDEO_CUTS` dentro del propio archivo. Para utilizar los recortes definidos por video:

```bash
python src/extract_frames.py --fps 2 --cut-mode per-video
```

Esta es la ejecución que produjo las 1,299 imágenes registradas en este documento.

### Cambiar los recortes

Abre `src/extract_frames.py` y edita el diccionario `VIDEO_CUTS`. Cada entrada debe coincidir con el nombre del archivo de video:

```python
VIDEO_CUTS = {
    "bebop_001_val.avi": {"start_seconds": 5, "end_seconds": 5},
    "bebop_002_train.avi": {"start_seconds": 0, "end_seconds": 2},
    "bebop_003_train.avi": {"start_seconds": 0, "end_seconds": 2},
    "bebop_004_train.avi": {"start_seconds": 5, "end_seconds": 7},
    "bebop_005_train.avi": {"start_seconds": 5, "end_seconds": 6},
}
```

`start_seconds` es el tiempo que se descarta al principio y `end_seconds` el tiempo que se descarta al final. Por ejemplo, `start_seconds: 5` y `end_seconds: 2` significa empezar a extraer a partir de los 5 segundos y detenerse 2 segundos antes del final del video.

Después de cambiar los recortes, vuelve a ejecutar el comando de extracción.

### Usar el mismo recorte para todos los videos

Si se necesita aplicar un recorte global, puede usarse el modo global, por ejemplo:

```bash
python src/extract_frames.py --fps 2 --cut-mode global --start-seconds 5 --end-seconds 2
```

En este modo, los valores globales sustituyen a los recortes específicos de `VIDEO_CUTS`.

### Cambiar la frecuencia

Ejemplo para extraer aproximadamente 3 imágenes por segundo:

```bash
python src/extract_frames.py --fps 3 --cut-mode per-video
```

No hace falta aumentar la frecuencia automáticamente. Primero se deben inspeccionar las imágenes y evaluar el registro de COLMAP. Si el movimiento entre imágenes es demasiado grande y hay poco solapamiento, se puede comparar una extracción a 3 FPS o 4 FPS.

### Limpiar y volver a extraer

El script dispone de `--clean-output`, que elimina los archivos `.jpg` existentes en las ubicaciones de salida antes de extraer las nuevas imágenes:

```bash
python src/extract_frames.py --fps 2 --cut-mode per-video --clean-output
```

**Precaución:** no uses `--clean-output` si necesitas conservar imágenes ya existentes en `data/frames/` o `data/frames_colmap_all/`. Copia o respalda primero los archivos que quieras conservar. No se recomienda mezclar extracciones de distintas frecuencias o recortes sin limpiar, porque podrían quedar imágenes antiguas.

### Comprobar el número de imágenes

Para contar las imágenes de la carpeta plana:

```bash
find data/frames_colmap_all -maxdepth 1 -type f -name '*.jpg' | wc -l
```

El resultado esperado para la extracción actual es:

```text
1299
```

El conteo puede ser diferente después de cambiar los recortes, la frecuencia o los videos de entrada.

---

## 6. Fotografías de referencia con posiciones físicas medidas

Se registraron 15 fotografías con posiciones físicas conocidas. Estas referencias se usarán para alinear la reconstrucción de COLMAP con el marco del entorno y determinar la escala en metros.

| Foto | X (m) | Y (m) | Z (m) |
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

Estas coordenadas representan las posiciones físicas que se comunicaron para las fotografías de referencia. Antes de utilizarlas, debe confirmarse que el punto físico medido corresponde al mismo punto que representa la pose extraída de COLMAP. Si las medidas se refieren a la posición del dron pero COLMAP estima el centro óptico de la cámara, debe considerarse el desplazamiento entre ambos.

No debe suponerse que los nombres `001`–`015` corresponden automáticamente a nombres concretos de archivo: hace falta mantener una tabla explícita que relacione cada foto de referencia con su archivo de imagen.

---

## 7. Flujo de trabajo que sigue

### Etapa A — Inspección de las imágenes

1. Abrir muestras de cada carpeta de video.
2. Revisar desenfoque, iluminación, textura y solapamiento.
3. Comprobar que las imágenes de distintas grabaciones muestran el mismo entorno.
4. Decidir si 2 FPS es suficiente o si se necesita una comparación a 3–4 FPS.

### Etapa B — Reconstrucción de COLMAP

1. Cargar `data/frames_colmap_all/` como conjunto de imágenes.
2. Ejecutar extracción de características y emparejamiento.
3. Ejecutar la reconstrucción incremental.
4. Registrar cuántas imágenes se registraron, cuántos puntos 3D se reconstruyeron y qué imágenes quedaron fuera.
5. Inspeccionar visualmente la geometría antes de continuar.

La reconstrucción puede ejecutarse en Google Colab para aprovechar su entorno, pero no se debe asumir que la GPU acelerará todas las etapas de COLMAP: depende de la versión, de la configuración y de la operación ejecutada. Conviene guardar el notebook, los parámetros, los registros de ejecución y los resultados descargados.

### Etapa C — Escala y alineación al marco físico

1. Identificar las 15 fotografías de referencia dentro de las imágenes procesadas por COLMAP.
2. Asociar cada imagen con su posición física medida.
3. Estimar la transformación rígida y la escala de la reconstrucción a metros.
4. Asegurar que los ejes cumplen la convención FLU elegida.
5. Comparar distancias reconstruidas con medidas físicas y documentar los errores.
6. Guardar la transformación aplicada y los resultados de validación.

No se debe entrenar el modelo hasta comprobar que las poses tienen unidades y ejes correctos.

### Etapa D — Preparación del conjunto de datos

1. Exportar una fila por imagen con pose y nombre de archivo.
2. Mantener la relación entre archivo, video de origen y pose.
3. Separar entrenamiento, validación y prueba sin mezclar frames casi duplicados entre particiones.
4. Reservar los nuevos videos de prueba completamente fuera del entrenamiento y de la selección de modelo.
5. Documentar que las etiquetas derivadas de COLMAP son aproximaciones.

### Etapa E — Entrenamiento y evaluación

La primera arquitectura prevista es ResNet-18 preentrenada, con una cabeza de salida de siete valores: tres de posición y cuatro de cuaternión. La configuración inicial del proyecto ha sido una imagen de entrada de 224 × 224 píxeles con normalización ImageNet; estos parámetros deben confirmarse en el script de entrenamiento vigente antes de ejecutarlo.

Registrar como mínimo:

- error de posición en metros;
- error angular de orientación en grados;
- pérdidas de entrenamiento y validación;
- tiempo de inferencia;
- tamaño del modelo.

### Etapa F — Integración con ROS Noetic

Integrar la inferencia con la cámara del Bebop 2 y verificar primero que las coordenadas, las unidades, el punto de referencia y la orientación sean consistentes. La inferencia final no debe depender de odometría ni de posicionamiento externo si ese es el requisito final del proyecto.

---

## 8. Reglas para mantener el conjunto de datos fiable

- No mezclar imágenes de una misma secuencia o frames casi idénticos entre entrenamiento y prueba.
- No utilizar el conjunto de prueba para elegir hiperparámetros.
- Mantener una copia de los videos originales.
- Registrar la frecuencia, los recortes y el script exacto usado en cada extracción.
- No borrar resultados de COLMAP anteriores sin respaldarlos.
- Guardar la transformación de alineación, escala y convención de ejes en un archivo documentado.
- Separar claramente medidas físicas, estimaciones de COLMAP y predicciones de la CNN.
- Anotar las limitaciones de iluminación, desenfoque, movimiento y cobertura del entorno.

## 9. Registro de cambios

| Fecha | Cambio o resultado |
|---|---|
| 2026-10-28 | Se extrajeron 1,299 imágenes de cinco videos a aproximadamente 2 FPS, con recortes individuales. Se guardaron en carpetas por video y en `data/frames_colmap_all/`. |
| Pendiente | Inspección visual de imágenes y decisión sobre la frecuencia definitiva. |
| Pendiente | Reconstrucción de COLMAP y registro de métricas de reconstrucción. |
| Pendiente | Alineación métrica usando las 15 referencias físicas y validación independiente. |

## 10. Cómo actualizar este README después

Después de cada etapa, añadir:

1. **Fecha y objetivo** de la ejecución.
2. **Comando o notebook** utilizado.
3. **Parámetros** relevantes (FPS, recortes, versión de COLMAP, resolución, etc.).
4. **Resultados medidos** (número de imágenes registradas, puntos 3D, errores de alineación, métricas del modelo).
5. **Archivos de salida** y sus ubicaciones.
6. **Problemas observados** y cómo se resolvieron.
7. **Siguiente acción concreta**.

No registrar como resultado confirmado algo que todavía no se haya ejecutado o validado.
