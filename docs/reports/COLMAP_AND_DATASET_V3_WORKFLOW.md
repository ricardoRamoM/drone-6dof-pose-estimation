# COLMAP 4.2.1: instalación, reconstrucción v3_0 y registro de imágenes en v3_1

**Equipo:** Dell Precision 7780\
**Proyecto:** `/data/drone-6dof-pose-estimation`\
**COLMAP:** 4.2.1, commit `bd1fcf65`\
**Ejecutable instalado:** `/opt/colmap-4.2.1/bin/colmap`

Este documento reúne el procedimiento seguido para compilar COLMAP 4.2.1
con soporte CUDA y Caspar, generar la reconstrucción inicial `v3_0` y
añadir 15 imágenes de referencia a una reconstrucción existente para
crear `v3_1`.

> **Convención de poses:** los modelos COLMAP exportados hasta estos
> pasos contienen poses **WTC (World-to-Camera)**. En `images.txt`, el
> cuaternión y la traslación describen la transformación del mundo hacia
> la cámara:
>
> $$ `\mathbf{x}`{=tex}*c = R*{cw}`\mathbf{x}`{=tex}*w +
> `\mathbf{t}`{=tex}*{cw} $$
>
> Por tanto, `TX`, `TY`, `TZ` no son directamente el centro de la cámara
> en coordenadas del mundo. El centro de cámara se obtiene mediante:
>
> $$ `\mathbf{C}`{=tex}*w = -R*{cw}\^{T}`\mathbf{t}`{=tex}\_{cw} $$
>
> En este procedimiento no se convierten las poses a CTW.

------------------------------------------------------------------------

## 1. Instalación y compilación de COLMAP 4.2.1

### 1.1. Entorno de compilación

Se utilizó:

-   GCC/G++ 12.4.0.
-   CUDA Toolkit 12.0.140.
-   Arquitectura CUDA `89`, correspondiente a la GPU RTX 3500 Ada.
-   CMake con Ninja.
-   Compilación Release.
-   CUDA habilitado.
-   Caspar habilitado para bundle adjustment.
-   ONNX deshabilitado.

La fuente se ubicó en:

``` bash
/data/research/colmap-4.2.1
```

El directorio de compilación fue:

``` bash
/data/research/colmap-4.2.1/build
```

### 1.2. Obtener el código fuente

El repositorio se clonó en la ruta de investigación y se utilizó la
versión 4.2.1:

``` bash
cd /data/research

git clone https://github.com/colmap/colmap.git colmap-4.2.1

cd /data/research/colmap-4.2.1

git checkout 4.2.1
```

### 1.3. Configurar CMake

Crear y entrar al directorio de compilación:

``` bash
mkdir -p /data/research/colmap-4.2.1/build

cd /data/research/colmap-4.2.1/build
```

Configurar COLMAP con GCC/G++ 12, CUDA, Caspar y Ninja:

``` bash
CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12 cmake .. \
    -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCUDA_ENABLED=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
    -DCASPAR_ENABLED=ON \
    -DONNX_ENABLED=OFF \
    -DCMAKE_INSTALL_PREFIX=/opt/colmap-4.2.1
```

**Nota sobre ONNX:** en el primer intento, la descarga de ONNX Runtime
falló con un error HTTP 404. La configuración se completó deshabilitando
ONNX mediante `-DONNX_ENABLED=OFF`. CUDA y Caspar permanecieron
habilitados.

### 1.4. Compilar e instalar

Desde el directorio `build`:

``` bash
ninja -j8
```

Instalar en `/opt/colmap-4.2.1`:

``` bash
sudo ninja install
```

### 1.5. Verificar la instalación

``` bash
/opt/colmap-4.2.1/bin/colmap -h
```

La versión instalada reportó:

``` text
COLMAP 4.2.1 (Commit bd1fcf65 on 2026-09-29 with CUDA, std hash maps)
```

La configuración utilizada fue CUDA habilitado, arquitectura 89, Caspar
habilitado y ONNX deshabilitado.

------------------------------------------------------------------------

## 2. Reconstrucción inicial: dataset v3_0

### 2.1. Rutas y dataset

Directorio del proyecto:

``` bash
/data/drone-6dof-pose-estimation
```

Imágenes:

``` bash
/data/drone-6dof-pose-estimation/dataset/v3_0/frames_all
```

Directorio de resultados:

``` bash
/data/drone-6dof-pose-estimation/results_colmap/v3_0
```

El conjunto `v3_0` contiene cinco secuencias:

  Secuencia              Imágenes
  ------------------- -----------
  `bebop_001_val`           1,621
  `bebop_002_train`           821
  `bebop_003_train`         1,106
  `bebop_004_train`         1,336
  `bebop_005_train`         1,591
  **Total**             **6,475**

Todas las imágenes tienen resolución `856 × 480`. Se utilizó una única
cámara `SIMPLE_RADIAL` para el conjunto.

Crear el directorio de salida:

``` bash
mkdir -p /data/drone-6dof-pose-estimation/results_colmap/v3_0
```

Los tres comandos siguientes son las tres etapas de la reconstrucción:
extracción de características, matching y mapeo.

### 2.2. Comando 1: extracción de características

Se extrajeron características SIFT con la GPU 0. Se configuró una sola
cámara compartida (`single_camera`) y el modelo `SIMPLE_RADIAL`, con un
máximo de 8,192 características por imagen.

``` bash
/opt/colmap-4.2.1/bin/colmap feature_extractor \
    --database_path /data/drone-6dof-pose-estimation/results_colmap/v3_0/database.db \
    --image_path /data/drone-6dof-pose-estimation/dataset/v3_0/frames_all \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model SIMPLE_RADIAL \
    --FeatureExtraction.type SIFT \
    --FeatureExtraction.use_gpu 1 \
    --FeatureExtraction.gpu_index 0 \
    --SiftExtraction.max_num_features 8192
```

### 2.3. Comando 2: matching exhaustivo

Se utilizó matching exhaustivo con SIFT por fuerza bruta
(`SIFT_BRUTEFORCE`) y GPU 0. Se eligió matching exhaustivo porque las
cinco secuencias comparten zonas del entorno y se buscaba establecer
correspondencias entre distintas secuencias, no solamente entre
fotogramas cercanos de un mismo video.

``` bash
/opt/colmap-4.2.1/bin/colmap exhaustive_matcher \
    --database_path /data/drone-6dof-pose-estimation/results_colmap/v3_0/database.db \
    --FeatureMatching.type SIFT_BRUTEFORCE \
    --FeatureMatching.use_gpu 1 \
    --FeatureMatching.gpu_index 0
```

### 2.4. Comando 3: reconstrucción con mapper

Se ejecutó el mapper incremental y se configuró Caspar como backend de
bundle adjustment local y global. El índice de GPU para Caspar fue 0.

``` bash
/opt/colmap-4.2.1/bin/colmap mapper \
    --database_path /data/drone-6dof-pose-estimation/results_colmap/v3_0/database.db \
    --image_path /data/drone-6dof-pose-estimation/dataset/v3_0/frames_all \
    --output_path /data/drone-6dof-pose-estimation/results_colmap/v3_0/sparse \
    --Mapper.ba_local_backend CASPAR \
    --Mapper.ba_global_backend CASPAR \
    --Mapper.ba_gpu_index 0
```
### 2.5. Analizar el modelo v3_0 

``` bash
/opt/colmap-4.2.1/bin/colmap model_analyzer \
    --path results_colmap/v3_0/sparse/0
```

Resultado obtenido:

``` text
Rigs: 1
Cameras: 1
Frames: 6298
Registered frames: 6298
Images: 6298
Registered images: 6298
Points: 732602
Observations: 5657936
Mean track length: 7.723069
Mean observations per image: 898.370276
Mean reprojection error: 1.000006px
```

### 2.6. Resultados y exportación del modelo v3_0

La reconstrucción produjo un modelo en:

``` text
results_colmap/v3_0/sparse/0/
```

El modelo contiene:

``` text
cameras.bin
images.bin
points3D.bin
```

El modelo se exportó a texto con:

``` bash
mkdir -p /data/drone-6dof-pose-estimation/results_colmap/v3_0/sparse/0_txt

/opt/colmap-4.2.1/bin/colmap model_converter \
    --input_path /data/drone-6dof-pose-estimation/results_colmap/v3_0/sparse/0 \
    --output_path /data/drone-6dof-pose-estimation/results_colmap/v3_0/sparse/0_txt \
    --output_type TXT
```

El directorio `sparse/0_txt/` contiene `cameras.txt`, `images.txt` y
`points3D.txt`.

Para analizar el modelo:

``` bash
/opt/colmap-4.2.1/bin/colmap model_analyzer \
    --path /data/drone-6dof-pose-estimation/results_colmap/v3_0/sparse/0
```

La salida de `model_analyzer` se conserva en la sección 2.5, donde se documentan las características principales de la reconstrucción, incluyendo el número de imágenes registradas, puntos 3D, observaciones, longitud media de las pistas y error medio de reproyección.

Por lo tanto, los resultados de la reconstrucción sí están documentados y pueden utilizarse como referencia para futuras comparaciones.

### 2.7. Convención de poses del modelo v3_0

Las poses de `images.txt` están en formato **WTC**:

``` text
IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID IMAGE_NAME
```

La transformación es mundo-a-cámara:

$$ `\mathbf{x}`{=tex}*c = R*{cw}`\mathbf{x}`{=tex}*w +
`\mathbf{t}`{=tex}*{cw} $$

Para obtener el centro de cámara en el sistema del mundo:

$$ `\mathbf{C}`{=tex}*w = -R*{cw}\^{T}`\mathbf{t}`{=tex}\_{cw} $$

No interpretar directamente `TX TY TZ` como posición de la cámara.

------------------------------------------------------------------------

## 3. Añadir imágenes a una reconstrucción existente

Esta sección documenta el procedimiento seguido para crear `v3_1` a
partir de `v3_0`, incorporando 15 imágenes de referencia sin modificar
la reconstrucción original.

### 3.1. Preparar el dataset v3_1

El dataset nuevo se encuentra en:

``` text
dataset/v3_1/
```

Las imágenes de referencia están en:

``` text
dataset/v3_1/frames/ref/
```

Sus nombres son:

``` text
ref_frame_00001.jpg
ref_frame_00002.jpg
ref_frame_00003.jpg
ref_frame_00004.jpg
ref_frame_00005.jpg
ref_frame_00006.jpg
ref_frame_00007.jpg
ref_frame_00008.jpg
ref_frame_00009.jpg
ref_frame_00010.jpg
ref_frame_00011.jpg
ref_frame_00012.jpg
ref_frame_00013.jpg
ref_frame_00014.jpg
ref_frame_00015.jpg
```

Se mantuvo por separado el archivo de posiciones conocidas:

``` text
dataset/v3_1/colmap_reference_positions.txt
```

Este archivo contiene las posiciones de referencia conocidas. **No se
utilizó como lista de imágenes para COLMAP.**

### 3.2. Crear una copia de los resultados v3_0

Se creó `results_colmap/v3_1` copiando la base de datos y los modelos de
v3_0. Así, la base de datos y la reconstrucción originales permanecen
intactas.

``` bash
mkdir -p /data/drone-6dof-pose-estimation/results_colmap/v3_1

cp --reflink=auto \
    /data/drone-6dof-pose-estimation/results_colmap/v3_0/database.db \
    /data/drone-6dof-pose-estimation/results_colmap/v3_1/database.db

cp -a \
    /data/drone-6dof-pose-estimation/results_colmap/v3_0/sparse \
    /data/drone-6dof-pose-estimation/results_colmap/v3_1/sparse
```

La base de datos copiada ya contenía la cámara original. Se verificó
con:

``` bash
sqlite3 results_colmap/v3_1/database.db \
    "SELECT camera_id, model, width, height FROM cameras;"
```

Resultado obtenido:

``` text
1|2|856|480
```

La cámara `1` corresponde al modelo `SIMPLE_RADIAL`, con resolución
`856 × 480`.

También se comprobó que las referencias todavía no estaban registradas
en la base de datos copiada.

### 3.3. Crear `images_to_register.txt`

Se creó una lista genérica de las imágenes que se quieren añadir a la
reconstrucción. Se eligió el nombre `images_to_register.txt` para que
pueda reutilizarse en futuras incorporaciones.

Desde la raíz del repositorio:

``` bash
find dataset/v3_1/frames/ref -maxdepth 1 -type f \
    $ -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" $ \
    -printf '%f\n' \
    | sort \
    > dataset/v3_1/images_to_register.txt
```

La lista contiene únicamente los nombres de archivo, porque
`--image_path` indica el directorio donde se encuentran.

Verificar su contenido y cantidad:

``` bash
cat dataset/v3_1/images_to_register.txt

wc -l dataset/v3_1/images_to_register.txt
```

Resultado obtenido:

``` text
15 dataset/v3_1/images_to_register.txt
```

### 3.4. Extraer características de las nuevas imágenes

Se añadieron las características SIFT de las 15 referencias a la base de
datos copiada. Se reutilizó la cámara existente mediante
`--ImageReader.existing_camera_id 1`, sin crear una cámara nueva.

``` bash
/opt/colmap-4.2.1/bin/colmap feature_extractor \
    --database_path results_colmap/v3_1/database.db \
    --image_path dataset/v3_1/frames/ref \
    --image_list_path dataset/v3_1/images_to_register.txt \
    --ImageReader.existing_camera_id 1 \
    --FeatureExtraction.type SIFT \
    --FeatureExtraction.use_gpu 1 \
    --FeatureExtraction.gpu_index 0 \
    --SiftExtraction.max_num_features 8192
```

Resultado observado:

-   Se procesaron las 15 imágenes.
-   Resolución: `856 × 480`.
-   Cámara utilizada: `#1 - SIMPLE_RADIAL`.
-   Extracción SIFT mediante GPU.
-   La extracción terminó correctamente.

Ejemplo del log:

``` text
Processed file [1/15]
Name: ref_frame_00001.jpg
Dimensions: 856 x 480
Camera: #1 - SIMPLE_RADIAL

Processed file [15/15]
Name: ref_frame_00015.jpg
Dimensions: 856 x 480
Camera: #1 - SIMPLE_RADIAL

Elapsed time: 0.005 [minutes]
```

Verificación de la base de datos:

``` bash
sqlite3 results_colmap/v3_1/database.db "
SELECT
    COUNT(*) AS total_images,
    SUM(CASE WHEN rows > 0 THEN 1 ELSE 0 END) AS images_with_keypoints
FROM images
LEFT JOIN keypoints USING(image_id);
"
```

Resultado:

``` text
6490|6474
```

Las 6,490 imágenes corresponden a 6,475 originales más 15 referencias.
Las 16 imágenes sin keypoints ya eran imágenes del dataset original;
ninguna de las 15 referencias nuevas estaba entre ellas.

Verificación de las referencias:

``` bash
sqlite3 results_colmap/v3_1/database.db "
SELECT
    images.name,
    keypoints.rows AS keypoints,
    descriptors.rows AS descriptors
FROM images
LEFT JOIN keypoints USING(image_id)
LEFT JOIN descriptors USING(image_id)
WHERE images.name LIKE 'ref_frame_%'
ORDER BY images.name;
"
```

Las 15 referencias tenían keypoints y descriptores. Por ejemplo:

``` text
ref_frame_00001.jpg|2189|2189
ref_frame_00002.jpg|3018|3018
...
ref_frame_00015.jpg|2785|2785
```

### 3.5. Calcular correspondencias con las imágenes existentes

Se ejecutó matching exhaustivo sobre la base de datos v3_1:

``` bash
mkdir -p results_colmap/v3_1/logs

/opt/colmap-4.2.1/bin/colmap exhaustive_matcher \
    --database_path results_colmap/v3_1/database.db \
    --FeatureMatching.type SIFT_BRUTEFORCE \
    --FeatureMatching.use_gpu 1 \
    --FeatureMatching.gpu_index 0 \
    --log_path results_colmap/v3_1/logs/matching_references.log
```

El matching terminó en:

``` text
Elapsed time: 3.426 [minutes]
```

Antes del matching había `20,959,575` registros en
`two_view_geometries`; después había `21,056,805`.

Incremento:

``` text
97,230
```

El incremento coincide con la cantidad de pares potenciales entre las 15
referencias y las 6,475 imágenes originales, más los pares entre las
propias referencias:

$$ 15(6475)+`\frac{15(14)}{2}`{=tex}=97,230 $$

Para consultar las correspondencias de las referencias se utilizó la
codificación de pares de COLMAP:

$$ pair_id =
`\min`{=tex}(i_1,i_2)`\cdot 2147483647`{=tex}+`\max`{=tex}(i_1,i_2) $$

Consulta para las referencias como segundo identificador:

``` bash
sqlite3 results_colmap/v3_1/database.db "
SELECT
    i2.name,
    COUNT(*) AS matched_pairs,
    SUM(g.rows) AS total_inlier_matches,
    SUM(CASE WHEN g.rows >= 15 THEN 1 ELSE 0 END) AS valid_pairs
FROM two_view_geometries g
JOIN images i2
    ON i2.image_id = (g.pair_id % 2147483647)
WHERE i2.name LIKE 'ref_frame_%'
GROUP BY i2.image_id, i2.name
ORDER BY i2.name;
"
```

Consulta para las referencias como primer identificador:

``` bash
sqlite3 results_colmap/v3_1/database.db "
SELECT
    i1.name,
    COUNT(*) AS matched_pairs,
    SUM(g.rows) AS total_inlier_matches
FROM two_view_geometries g
JOIN images i1
    ON i1.image_id = (g.pair_id / 2147483647)
WHERE i1.name LIKE 'ref_frame_%'
GROUP BY i1.image_id, i1.name
ORDER BY i1.name;
"
```

Las consultas mostraron correspondencias geométricas para las 15
referencias. El número de inliers por par no equivale al número de
puntos 3D independientes; el registro final debe verificarse con
`image_registrator`.

### 3.6. Registrar las nuevas imágenes en el modelo existente

Se creó el directorio de salida `sparse/1` y se ejecutó
`image_registrator` tomando `sparse/0` como modelo de entrada:

``` bash
mkdir results_colmap/v3_1/sparse/1

/opt/colmap-4.2.1/bin/colmap image_registrator \
    --database_path results_colmap/v3_1/database.db \
    --input_path results_colmap/v3_1/sparse/0 \
    --output_path results_colmap/v3_1/sparse/1 \
    --Mapper.ba_refine_focal_length 0 \
    --Mapper.ba_refine_principal_point 0 \
    --Mapper.ba_refine_extra_params 0 \
    --Mapper.ba_global_max_num_iterations 50 \
    --log_path results_colmap/v3_1/logs/image_registrator.log
```

Se mantuvieron fijos los parámetros intrínsecos de la cámara para evitar
refinar la calibración durante el registro de las referencias.

El modelo de entrada `sparse/0` no se modificó. El resultado se escribió
en `sparse/1`.

El log mostró que las referencias se pudieron registrar. Ejemplo de las
últimas imágenes:

``` text
=== Registering image #6487 (6310) ===
=> Image sees 1682 / 2018 points

=== Registering image #6488 (6311) ===
=> Image sees 1768 / 2129 points

=== Registering image #6489 (6312) ===
=> Image sees 1673 / 2013 points

=== Registering image #6490 (6313) ===
=> Image sees 1622 / 1897 points
```

### 3.7. Analizar el modelo v3_1 extendido

``` bash
/opt/colmap-4.2.1/bin/colmap model_analyzer \
    --path results_colmap/v3_1/sparse/1
```

Resultado obtenido:

``` text
Rigs: 1
Cameras: 1
Frames: 6313
Registered frames: 6313
Images: 6313
Registered images: 6313
Points: 732602
Observations: 5671413
Mean track length: 7.741465
Mean observations per image: 898.370505
Mean reprojection error: 1.000006px
```

### 3.8. Exportar el modelo v3_1 a TXT

``` bash
mkdir results_colmap/v3_1/sparse/1_txt

/opt/colmap-4.2.1/bin/colmap model_converter \
    --input_path results_colmap/v3_1/sparse/1 \
    --output_path results_colmap/v3_1/sparse/1_txt \
    --output_type TXT
```

Se comprobó que las 15 referencias estaban presentes:

``` bash
grep -c "ref_frame_" results_colmap/v3_1/sparse/1_txt/images.txt
```

Resultado:

``` text
15
```

También se contó explícitamente una línea de pose por imagen:

``` bash
awk '
/^#/ { next }
/^[0-9]+ / {
    if ($0 ~ /ref_frame_/) count++
}
END {
    print "Referencias registradas:", count
}' results_colmap/v3_1/sparse/1_txt/images.txt
```

Resultado:

``` text
Referencias registradas: 15
```

------------------------------------------------------------------------

## 4. Resultados finales de v3_1

  Métrica                                                    Resultado
  ------------------------------------------------------ -------------
  Imágenes originales en la base de datos                        6,475
  Imágenes de referencia añadidas                                   15
  Total de imágenes en la base de datos                          6,490
  Referencias con keypoints y descriptores                       15/15
  Registros `two_view_geometries` antes del matching        20,959,575
  Registros `two_view_geometries` después del matching      21,056,805
  Referencias registradas en el modelo                       **15/15**
  Imágenes registradas en `sparse/1`                             6,313
  Puntos 3D                                                    732,602
  Observaciones                                              5,671,413
  Longitud media de track                                     7.741465
  Observaciones medias por imagen                           898.370505
  Error medio de reproyección                              1.000006 px

Estructura relevante de resultados:

``` text
results_colmap/
├── v3_0/
│   ├── database.db
│   └── sparse/
│       └── 0/
│
└── v3_1/
    ├── database.db
    ├── logs/
    │   ├── matching_references.log
    │   └── image_registrator.log
    └── sparse/
        ├── 0/          # Modelo original copiado de v3_0
        ├── 1/          # Modelo con las 15 referencias registradas
        └── 1_txt/      # Exportación TXT del modelo extendido
```

## 5. Convención de poses en v3_1

El modelo `sparse/1` y su exportación `sparse/1_txt` siguen utilizando
poses **WTC (World-to-Camera)**, al igual que el modelo original.

En `images.txt`:

``` text
IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID IMAGE_NAME
```

La transformación es:

$$ `\mathbf{x}`{=tex}*c = R*{cw}`\mathbf{x}`{=tex}*w +
`\mathbf{t}`{=tex}*{cw} $$

El centro de cámara en coordenadas del mundo se calcula como:

$$ `\mathbf{C}`{=tex}*w = -R*{cw}\^{T}`\mathbf{t}`{=tex}\_{cw} $$

**No se ha realizado todavía una conversión de las poses WTC a CTW ni
una comparación de las posiciones estimadas de las referencias con las
posiciones conocidas.** Esos análisis son pasos posteriores.

------------------------------------------------------------------------

## 6. Alineación de COLMAP al sistema físico FLU

Una vez exportado el modelo `v3_1` a TXT, se realiza la alineación entre las posiciones estimadas por COLMAP y las posiciones físicas conocidas de las 15 imágenes de referencia.

El procedimiento utiliza el script:

```bash
src/post_colmap/align_colmap_to_flu.py
```

### 6.1. Configuración del script

Las variables principales se encuentran al inicio del archivo:

```python
DEFAULT_VERSION = "v3_1"
DEFAULT_SPARSE_VERSION = "1_txt"
```

- `DEFAULT_VERSION`: versión del dataset.
- `DEFAULT_SPARSE_VERSION`: modelo sparse que se utilizará.

Las rutas se construyen automáticamente:

```text
results_colmap/v3_1/sparse/1_txt/images.txt
dataset/v3_1/colmap_reference_positions.txt
results_colmap/v3_1/alignment/
```

Para cambiar de reconstrucción solamente es necesario modificar `DEFAULT_SPARSE_VERSION`.

### 6.2. Preparar las referencias

El archivo:

```text
dataset/v3_1/colmap_reference_positions.txt
```

debe contener los nombres de las imágenes exactamente como aparecen en `images.txt`, además de sus posiciones físicas conocidas.

Formato:

```text
nombre_imagen x y z
```

Ejemplo:

```text
ref_frame_00001.jpg 0 0 0
ref_frame_00002.jpg 1 0 0
ref_frame_00003.jpg 0 -1 0
```

Es importante que los nombres coincidan exactamente. Inicialmente se utilizaron nombres diferentes entre el archivo de referencias y la reconstrucción, lo que provocó cero coincidencias. Se corrigió el archivo para utilizar los nombres registrados en COLMAP.

### 6.3. Ejecutar la alineación

Desde la raíz del repositorio:

```bash
python src/post_colmap/align_colmap_to_flu.py
```

El script realiza las siguientes operaciones:

1. Lee las poses WTC de `images.txt`.
2. Convierte las poses world-to-camera a camera-to-world para obtener la orientación de la cámara en el mundo.
3. Calcula el centro de cámara mediante:

   \[
   \mathbf{C}_w=-R_{cw}^{T}\mathbf{t}_{cw}
   \]

4. Busca las correspondencias entre las imágenes registradas y las referencias físicas.
5. Estima una transformación de similitud 3D mediante Umeyama, incluyendo escala, rotación y traslación.
6. Alinea las posiciones COLMAP con el sistema físico FLU.
7. Convierte la orientación de cámara óptica a orientación del cuerpo del dron en FLU.
8. Exporta las poses y los resultados de la alineación.

La convención física utilizada es FLU:

- X: Forward.
- Y: Left.
- Z: Up.

COLMAP utiliza ejes de cámara óptica:

- X: Right.
- Y: Down.
- Z: Forward.

La matriz utilizada para transformar los ejes de cámara óptica a cuerpo FLU es:

```python
R_BODY_FROM_CAMERA = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=float,
)
```

La orientación final representa la transformación **CTW (Camera/Body-to-World)**, específicamente la orientación body-to-world del cuerpo FLU.

Por tanto, el proceso no consiste únicamente en invertir WTC a CTW: también incorpora la alineación COLMAP → FLU y la transformación de ejes cámara → cuerpo.

### 6.4. Resultados de la alineación v3_1

Resultado obtenido:

```text
Versión seleccionada: v3_1
images:     results_colmap/v3_1/sparse/1_txt/images.txt
references: dataset/v3_1/colmap_reference_positions.txt
output:     results_colmap/v3_1/alignment

ALINEACIÓN Y EXPORTACIÓN COMPLETADAS
Versión: v3_1
Imágenes registradas: 6313
Referencias utilizadas: 15/15
Escala total: 0.424743100 m/unidad COLMAP
MAE 3D: 0.0216 m
RMSE 3D: 0.0244 m
Mediana: 0.0182 m
Error máximo: 0.0484 m (ref_frame_00004.jpg)
det(R_align): 1.000000000
```

El ajuste utilizó las 15 referencias disponibles.

El RMSE de 0.0244 m corresponde a los residuos de las mismas referencias utilizadas para estimar la transformación. No representa una evaluación independiente de la precisión de la reconstrucción.

### 6.5. Archivos generados

Los resultados se guardan en:

```text
results_colmap/v3_1/alignment/
```

Archivos principales:

| Archivo | Contenido |
|---|---|
| `poses_drone_FLU.csv` | Poses del dron expresadas en el sistema físico FLU. |
| `similarity_transform_colmap_to_FLU.txt` | Transformación de similitud COLMAP → FLU. |
| `alignment_summary.txt` | Resumen de la alineación y errores de las referencias. |

El archivo `poses_drone_FLU.csv` contiene:

```text
image_name
image_id
x_m
y_m
z_m
qx
qy
qz
qw
roll_deg
pitch_deg
yaw_deg
```

Los cuaterniones se guardan en el orden `qx, qy, qz, qw`, mientras que las funciones internas de conversión utilizan el orden `qw, qx, qy, qz`.

Las posiciones corresponden al centro de cámara transformado al sistema FLU. No se aplica una traslación adicional entre el centro de cámara y el centro físico del dron.

------------------------------------------------------------------------

## 7. Validación de las poses

Después de la alineación se realiza una validación automática de las poses para identificar posibles errores espaciales y saltos temporales.

### 7.1. Ejecutar validate_poses.py

```bash
python src/post_colmap/validate_poses.py
```

El script utiliza como entrada:

```text
results_colmap/v3_1/alignment/poses_drone_FLU.csv
```

La configuración utilizada para esta validación fue:

- FPS: 2.
- Velocidad lineal máxima: 3 m/s.
- Velocidad angular máxima: 240 deg/s.

También se establecieron límites espaciales iniciales:

| Eje | Límite inferior | Límite superior |
|---|---:|---:|
| X | -0.3 m | 4.5 m |
| Y | -3.0 m | 0.5 m |
| Z | -0.3 m | 3.0 m |

Estos límites sirven como criterios de diagnóstico y no representan necesariamente límites físicos absolutos.

### 7.2. Criterios de validación

El validador clasifica las poses en tres categorías:

- `valid`: pose que cumple los criterios de validación.
- `suspicious`: pose que presenta alguna anomalía que requiere revisión.
- `invalid`: pose que se considera inválida.

Entre las condiciones que pueden generar una clasificación `suspicious` se encuentran:

- Posiciones fuera de los límites espaciales.
- Velocidades lineales superiores al umbral.
- Saltos temporales entre imágenes consecutivas.
- Velocidades angulares superiores al umbral.

Los saltos temporales se calculan utilizando los índices de los frames incluidos en los nombres de las imágenes y el FPS configurado. Los frames faltantes se tienen en cuenta.

Cuando se detecta un salto temporal, se pueden marcar las dos poses adyacentes como sospechosas.

Una pose sospechosa no se invalida automáticamente. Debe revisarse antes de decidir si se utiliza para entrenamiento.

### 7.3. Resultados de validación v3_1

Resultado obtenido:

```text
VALIDACIÓN DE POSES COLMAP — SISTEMA FLU

Total de poses: 6313
Válidas: 6293
Sospechosas: 20
Inválidas: 0
```

Se identificaron 20 poses sospechosas y ninguna pose inválida.

Algunas de las anomalías detectadas fueron:

- `bebop_002_train_frame_00631.jpg`
- `bebop_002_train_frame_00632.jpg`

Ambas presentaron un salto de velocidad lineal de aproximadamente 6.03 m/s.

También se identificaron varias imágenes de `bebop_005_train` ligeramente fuera de los límites espaciales establecidos.

Las referencias físicas también presentaron algunos saltos temporales, debido a que sus posiciones conocidas pueden estar separadas espacialmente y no representan necesariamente una trayectoria continua a 2 FPS.

### 7.4. Archivos generados

El validador genera:

```text
results_colmap/v3_1/alignment/
├── pose_validation_all.csv
├── pose_validation_summary.txt
└── manual_review.txt
```

El archivo `manual_review.txt` es especialmente importante porque permite modificar manualmente el estado de las imágenes sospechosas antes de generar los conjuntos de entrenamiento y validación.

------------------------------------------------------------------------

## 8. Revisión manual de las poses

### 8.1. Editar manual_review.txt

Abrir:

```text
results_colmap/v3_1/alignment/manual_review.txt
```

El archivo tiene el siguiente formato:

```text
# Cambia 'suspicious' por 'valid' o 'invalid' tras revisar cada imagen.
# Las que dejes como 'suspicious' se excluirán del entrenamiento.
# Formato: <image_name><TAB><status>
```

Cada imagen debe tener su estado correspondiente:

- `valid`: conservar la imagen para entrenamiento o validación.
- `invalid`: excluir la imagen.
- `suspicious`: excluir la imagen hasta que se revise y se determine su estado.

La revisión consiste en comprobar visualmente las imágenes señaladas y evaluar si sus posiciones y orientaciones son razonables.

No se deben marcar automáticamente todas las imágenes sospechosas como válidas. Es necesario revisar cada caso.

### 8.2. Aplicar la revisión manual

Una vez editado `manual_review.txt`, se ejecuta:

```bash
python src/post_colmap/split_dataset.py
```

Este script utiliza:

- `poses_drone_FLU.csv` como fuente de poses.
- `manual_review.txt` como fuente de correcciones manuales.
- La configuración de división del dataset definida en el propio script.

Los estados manuales tienen prioridad sobre la clasificación automática cuando existe una corrección correspondiente.

### 8.3. Resultados de la revisión y división v3_1

Resultado obtenido:

```text
Archivo generado:
dataset/v3_1/poses_split.csv

Poses en CSV original: 6313

Estados finales:
{'valid': 6291, 'invalid': 22}

Overrides aplicados desde:
results_colmap/v3_1/alignment/manual_review.txt

Overrides aplicados: 41

Excluidas por no ser 'valid': 22

Imágenes incluidas: 6291
```

La cantidad de overrides corresponde a las entradas manuales aplicadas, no necesariamente al número de imágenes sospechosas detectadas inicialmente.

### 8.4. División train/validation

El dataset se dividió de la siguiente manera:

**Train:**

```text
4718 imágenes

- bebop_002_train
- bebop_003_train
- bebop_004_train
- bebop_005_train
- ref_frame
```

**Validation:**

```text
1573 imágenes

- bebop_001_val
```

La comprobación final confirmó que ningún video aparece simultáneamente en train y validation.

Esta separación evita que frames de una misma secuencia de video aparezcan en ambos conjuntos.

### 8.5. Archivos generados

El archivo principal para las siguientes etapas es:

```text
dataset/v3_1/poses_split.csv
```

Este archivo contiene las poses aceptadas y su asignación a los conjuntos correspondientes.

Estructura relevante:

```text
dataset/
└── v3_1/
    ├── frames_all/
    ├── frames/
    │   └── ref/
    ├── colmap_reference_positions.txt
    ├── images_to_register.txt
    └── poses_split.csv
```

------------------------------------------------------------------------

## 9. Preparación para entrenamiento con Deep Learning

Después de generar `poses_split.csv`, el procesamiento de COLMAP y la preparación inicial de las etiquetas han terminado.

A partir de este punto se puede continuar con los experimentos de estimación de pose mediante redes neuronales.

Se contemplan dos alternativas: entrenar una arquitectura ResNet en el repositorio principal o utilizar MapNet/GeoMapNet en su repositorio correspondiente.

### 9.1. Entrenamiento con ResNet

Si se utiliza una arquitectura ResNet implementada en el repositorio principal, no es necesario copiar el dataset al repositorio de MapNet.

Se puede utilizar directamente:

```text
dataset/v3_1/
```

y las etiquetas:

```text
dataset/v3_1/poses_split.csv
```

Sin embargo, antes de entrenar es necesario verificar que el DataLoader de ResNet:

1. Pueda leer `poses_split.csv`.
2. Interprete correctamente las etiquetas de posición y orientación.
3. Resuelva las rutas de las imágenes de `frames_all` y las imágenes de referencia de `frames/ref`.
4. Respete la separación entre train y validation.
5. Utilice la convención de cuaterniones `qx, qy, qz, qw`.
6. Aplique el preprocesamiento y las normalizaciones esperadas por la arquitectura.

Si el DataLoader ya admite esta estructura, se puede entrenar directamente sin duplicar los datos.

### 9.2. Entrenamiento con MapNet / GeoMapNet

Si se desea entrenar con MapNet o GeoMapNet, es necesario preparar una copia o exportación del dataset en la estructura que espera ese repositorio.

Repositorio:

```text
/data/research/mapnet/
```

El proyecto utiliza una estructura de datos propia y un DataLoader específico. Por ello, no basta con copiar únicamente `poses_split.csv`.

Se debe adaptar o copiar:

- Las imágenes de entrenamiento y validación.
- Las posiciones FLU.
- Las orientaciones en cuaterniones.
- Los nombres de las imágenes.
- La asignación de train y validation.
- Los archivos de configuración correspondientes a Bebop.

La adaptación debe conservar las mismas etiquetas y la misma separación entre conjuntos que se generaron en `dataset/v3_1/poses_split.csv`.

La ruta de datos utilizada para los experimentos de Bebop en el entorno de investigación es:

```text
/data/research/bebop_data
```

Se debe comprobar la configuración del DataLoader de MapNet antes de copiar los datos para evitar utilizar una estructura antigua o un dataset de otra versión.

### 9.3. Diferencia entre ambas alternativas

| Característica | ResNet | MapNet / GeoMapNet |
|---|---|---|
| Repositorio | Proyecto principal | `/data/research/mapnet` |
| Requiere copiar el dataset | No, si el DataLoader lo admite | Requiere adaptar/exportar a su estructura |
| Etiquetas | Posición y orientación | Posición y orientación |
| División train/validation | `poses_split.csv` | Debe conservarse al adaptar los datos |
| Preparación adicional | Configuración del DataLoader | Adaptación de estructura y configuración |

**Importante:** ambos métodos deben utilizar las mismas etiquetas de poses y la misma división de datos para que sus resultados sean comparables.

### 9.4. Resumen del flujo completo

El procedimiento completo desde COLMAP hasta el entrenamiento queda así:

```text
COLMAP 4.2.1
    |
    v
Reconstrucción sparse v3_1
    |
    v
Exportación a TXT
    |
    v
images.txt (WTC)
    |
    v
align_colmap_to_flu.py
    |
    v
Alineación COLMAP -> FLU
Conversión de orientación a body-to-world
    |
    v
poses_drone_FLU.csv
    |
    v
validate_poses.py
    |
    v
manual_review.txt
    |
    v
Revisión manual de imágenes sospechosas
    |
    v
split_dataset.py
    |
    v
dataset/v3_1/poses_split.csv
    |
    +-------------------------+
    |                         |
    v                         v
  ResNet                 MapNet / GeoMapNet
    |                         |
    v                         v
DataLoader del          Adaptación de datos
proyecto principal      al formato de MapNet
    |                         |
    v                         v
 Entrenamiento             Entrenamiento
```

------------------------------------------------------------------------

## 10. Resultados finales del procesamiento v3_1

| Etapa | Resultado |
|---|---|
| Reconstrucción COLMAP | 6,313 imágenes registradas |
| Referencias registradas | 15/15 |
| Alineación | RMSE 3D de 0.0244 m |
| Validación automática | 6,293 válidas y 20 sospechosas inicialmente |
| Revisión y división final | 6,291 imágenes incluidas |
| Train | 4,718 imágenes |
| Validation | 1,573 imágenes |
| Separación por secuencia | Sin videos compartidos entre conjuntos |

**Resultado final:** `v3_1` cuenta con una reconstrucción COLMAP extendida con 15 referencias, poses alineadas al sistema físico FLU, revisión de calidad y una división train/validation preparada para utilizarse en los experimentos de Deep Learning.

Los resultados de entrenamiento deben documentarse por separado, conservando la identificación de la versión del dataset (`v3_1`), la arquitectura utilizada y la configuración experimental.