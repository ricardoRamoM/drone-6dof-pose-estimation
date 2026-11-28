
#!/usr/bin/env python3
"""
verify_c2w_colmap_pipeline.py

Verificación independiente de la convención C2W a través del pipeline COLMAP.

Flujo verificado:
    COLMAP images.txt
        |
        v
    poses_drone_FLU.csv
        |
        v
    pose_validation_all.csv
        |
        v
    poses_split.csv

Convenciones:
    COLMAP:
        R_wc = world-to-camera
        t_wc = world-to-camera translation
        C_w  = -R_wc.T @ t_wc

    Mundo físico:
        FLU = [forward, left, up]

    Orientación:
        R_camera_world = R_align @ R_wc.T
        R_body_world = R_camera_world @ R_BODY_FROM_CAMERA.T

    Quaternions en CSV:
        qx, qy, qz, qw

El script NO escribe ni modifica archivos.

Uso:
    python src/post_colmap/verify_c2w_colmap_pipeline.py --version v2_3

Opcional:
    python src/post_colmap/verify_c2w_colmap_pipeline.py \
        --version v2_3 \
        --root /data/drone-6dof-pose-estimation
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys

from collections import defaultdict
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURACIÓN
# ============================================================

DEFAULT_VERSION = "v2_3"

# Transformación de vectores de cámara COLMAP [right, down, forward]
# a vectores del cuerpo del dron FLU [forward, left, up].
R_BODY_FROM_CAMERA = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# Tolerancias numéricas.
POSITION_TOL = 1e-6
CSV_TOL = 1e-8
ROTATION_TOL_DEG = 1e-4
ORTHOGONALITY_TOL = 1e-6
DETERMINANT_TOL = 1e-6

# Asignación de videos utilizada por split_dataset.py.
VIDEO_SPLITS = {
    "bebop_001_val": "val",
    "bebop_002_train": "train",
    "bebop_003_train": "train",
    "bebop_004_train": "train",
    "bebop_005_train": "train",
    "bebop_test_001": "train",
    "bebop_test_002": "train",
    "bebop_test_003": "train",
    "bebop_test_004": "val",
    "bebop_test_005": "train",
    "bebop_test_006": "train",
    "bebop_test_007": "train",
    "bebop_test_008": "val",
    "bebop_test_009": "train",
    "bebop_test_010": "val",
    "bebop_test_011": "train",
    "ref_frame": "train",
}


# ============================================================
# UTILIDADES GENERALES
# ============================================================

class VerificationError(Exception):
    """Error controlado durante la verificación."""


class Results:
    """Registra resultados PASS/FAIL."""

    def __init__(self):
        self.tests = []
        self.failures = 0

    def check(self, name, condition, details=""):
        status = bool(condition)

        self.tests.append(
            {
                "name": name,
                "status": status,
                "details": details,
            }
        )

        if not status:
            self.failures += 1

        label = "PASS" if status else "FAIL"

        print(f"[{label}] {name}")

        if details:
            print(f"       {details}")

    def summary(self):
        print("\n" + "=" * 68)
        print("RESUMEN DE VERIFICACIÓN C2W")
        print("=" * 68)

        passed = len(self.tests) - self.failures

        print(f"Pruebas ejecutadas: {len(self.tests)}")
        print(f"Correctas:          {passed}")
        print(f"Fallidas:           {self.failures}")

        if self.failures == 0:
            print("\nRESULTADO FINAL: PASS")
            print("No se encontraron inconsistencias en las comprobaciones.")
        else:
            print("\nRESULTADO FINAL: FAIL")
            print("Hay inconsistencias que deben investigarse.")

        print("=" * 68)


def ensure_file(path: Path, description: str):
    if not path.is_file():
        raise VerificationError(
            f"No se encontró {description}:\n{path}"
        )


def safe_float(value, field_name):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise VerificationError(
            f"Valor numérico inválido en '{field_name}': {value!r}"
        )

    if not math.isfinite(result):
        raise VerificationError(
            f"Valor no finito en '{field_name}': {value!r}"
        )

    return result


def normalize_quaternion(q):
    q = np.asarray(q, dtype=np.float64)

    norm = np.linalg.norm(q)

    if not np.isfinite(norm) or norm < 1e-12:
        raise VerificationError("Quaternion inválido o de norma cero.")

    return q / norm


# ============================================================
# CONVERSIONES DE ROTACIÓN Y QUATERNION
# ============================================================

def quaternion_to_rotation(qw, qx, qy, qz):
    """
    Convierte quaternion COLMAP [qw, qx, qy, qz]
    a matriz de rotación world-to-camera.
    """

    q = normalize_quaternion([qw, qx, qy, qz])

    w, x, y, z = q

    return np.array(
        [
            [
                1 - 2 * (y * y + z * z),
                2 * (x * y - z * w),
                2 * (x * z + y * w),
            ],
            [
                2 * (x * y + z * w),
                1 - 2 * (x * x + z * z),
                2 * (y * z - x * w),
            ],
            [
                2 * (x * z - y * w),
                2 * (y * z + x * w),
                1 - 2 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def rotation_to_quaternion(R):
    """
    Convierte una matriz de rotación a quaternion [qw, qx, qy, qz].
    """

    R = np.asarray(R, dtype=np.float64)

    trace = np.trace(R)

    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0

        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s

    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(
            1.0 + R[0, 0] - R[1, 1] - R[2, 2]
        ) * 2.0

        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s

    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(
            1.0 + R[1, 1] - R[0, 0] - R[2, 2]
        ) * 2.0

        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s

    else:
        s = math.sqrt(
            1.0 + R[2, 2] - R[0, 0] - R[1, 1]
        ) * 2.0

        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s

    return normalize_quaternion([qw, qx, qy, qz])


def quaternion_angular_error_deg(q1, q2):
    """
    Error angular entre dos quaterniones.

    Considera que q y -q representan la misma rotación.
    """

    q1 = normalize_quaternion(q1)
    q2 = normalize_quaternion(q2)

    dot = abs(float(np.dot(q1, q2)))
    dot = np.clip(dot, -1.0, 1.0)

    return math.degrees(2.0 * math.acos(dot))


# ============================================================
# LECTURA DE COLMAP
# ============================================================

def read_colmap_images(images_path: Path):
    """
    Lee images.txt de COLMAP.

    Devuelve:
        {
            image_name: {
                "image_id": int,
                "R_wc": matriz 3x3,
                "t_wc": vector 3,
                "center": vector 3
            }
        }
    """

    images = {}

    with images_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    i = 0

    while i < len(lines):
        line = lines[i].strip()

        if not line or line.startswith("#"):
            i += 1
            continue

        parts = line.split()

        if len(parts) < 10:
            raise VerificationError(
                f"Cabecera COLMAP inválida en línea {i + 1}:\n{line}"
            )

        image_id = int(parts[0])

        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])

        image_name = " ".join(parts[9:])

        R_wc = quaternion_to_rotation(qw, qx, qy, qz)

        t_wc = np.array(
            [tx, ty, tz],
            dtype=np.float64,
        )

        # Inversión de la transformación W2C:
        #
        # C_world = -R_wc.T @ t_wc
        #
        center = -R_wc.T @ t_wc

        if image_name in images:
            raise VerificationError(
                f"Imagen duplicada en images.txt: {image_name}"
            )

        images[image_name] = {
            "image_id": image_id,
            "R_wc": R_wc,
            "t_wc": t_wc,
            "center": center,
        }

        # La siguiente línea contiene los puntos 2D.
        i += 2

    return images


# ============================================================
# LECTURA DE TRANSFORMACIÓN COLMAP -> FLU
# ============================================================

def read_similarity_transform(transform_path: Path):
    """
    Lee la matriz homogénea guardada por align_colmap_to_flu.py.

    La parte superior izquierda contiene:
        A = scale * R_align

    La última columna contiene:
        translation
    """

    try:
        matrix = np.loadtxt(
            transform_path,
            dtype=np.float64,
            comments="#",
        )
    except Exception as exc:
        raise VerificationError(
            f"No se pudo leer la transformación: {exc}"
        )

    if matrix.shape != (4, 4):
        raise VerificationError(
            f"Se esperaba una matriz 4x4; se obtuvo {matrix.shape}"
        )

    if not np.all(np.isfinite(matrix)):
        raise VerificationError(
            "La matriz de transformación contiene valores no finitos."
        )

    A = matrix[:3, :3]
    translation = matrix[:3, 3]

    det_A = float(np.linalg.det(A))

    if det_A <= 0:
        raise VerificationError(
            f"Determinante de A no positivo: {det_A}"
        )

    scale = det_A ** (1.0 / 3.0)

    if scale <= 0 or not np.isfinite(scale):
        raise VerificationError(
            f"Escala inválida: {scale}"
        )

    R_align = A / scale

    return {
        "matrix": matrix,
        "A": A,
        "scale": scale,
        "R_align": R_align,
        "translation": translation,
    }


# ============================================================
# LECTURA DE CSV
# ============================================================

def read_csv_by_image(path: Path):
    """
    Lee un CSV y lo indexa por image_name.
    Comprueba que no existan nombres duplicados.
    """

    rows = {}

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        if not reader.fieldnames:
            raise VerificationError(
                f"El CSV no contiene encabezados: {path}"
            )

        if "image_name" not in reader.fieldnames:
            raise VerificationError(
                f"Falta la columna image_name en {path}"
            )

        for line_number, row in enumerate(reader, start=2):
            image_name = row.get("image_name", "").strip()

            if not image_name:
                raise VerificationError(
                    f"image_name vacío en {path}, línea {line_number}"
                )

            if image_name in rows:
                raise VerificationError(
                    f"Imagen duplicada en {path}: {image_name}"
                )

            rows[image_name] = row

    return rows


def get_pose_from_row(row, position_columns, quaternion_columns):
    position = np.array(
        [
            safe_float(row[c], c)
            for c in position_columns
        ],
        dtype=np.float64,
    )

    # El orden CSV es qx, qy, qz, qw.
    qx, qy, qz, qw = [
        safe_float(row[c], c)
        for c in quaternion_columns
    ]

    quaternion = normalize_quaternion(
        [qw, qx, qy, qz]
    )

    return position, quaternion


# ============================================================
# RECONSTRUCCIÓN INDEPENDIENTE DE POSES
# ============================================================

def reconstruct_expected_poses(colmap_images, transform):
    """
    Reconstruye las poses físicas a partir de COLMAP.

    Posición:
        p_FLU = scale * R_align @ C_COLMAP + translation

    Orientación:
        R_body_world =
            R_align @ R_wc.T @ R_BODY_FROM_CAMERA.T
    """

    scale = transform["scale"]
    R_align = transform["R_align"]
    translation = transform["translation"]

    expected = {}

    for image_name, data in colmap_images.items():

        R_wc = data["R_wc"]
        center = data["center"]

        position = (
            scale * (R_align @ center)
            + translation
        )

        R_camera_world = R_align @ R_wc.T

        R_body_world = (
            R_camera_world
            @ R_BODY_FROM_CAMERA.T
        )

        quaternion_wxyz = rotation_to_quaternion(
            R_body_world
        )

        expected[image_name] = {
            "position": position,
            "quaternion_wxyz": quaternion_wxyz,
        }

    return expected


# ============================================================
# VERIFICACIÓN 1: TRANSFORMACIÓN
# ============================================================

def verify_transform(transform, results):

    R_align = transform["R_align"]
    scale = transform["scale"]
    matrix = transform["matrix"]

    orthogonality_error = np.linalg.norm(
        R_align.T @ R_align - np.eye(3),
        ord="fro",
    )

    determinant = np.linalg.det(R_align)

    results.check(
        "Matriz homogénea 4x4",
        matrix.shape == (4, 4),
        f"Shape: {matrix.shape}",
    )

    results.check(
        "Escala positiva",
        scale > 0,
        f"scale = {scale:.12f}",
    )

    results.check(
        "R_align ortogonal",
        orthogonality_error < ORTHOGONALITY_TOL,
        f"Error de ortogonalidad = {orthogonality_error:.3e}",
    )

    results.check(
        "R_align con determinante +1",
        abs(determinant - 1.0) < DETERMINANT_TOL,
        f"det(R_align) = {determinant:.12f}",
    )

    bottom_row_ok = np.allclose(
        matrix[3, :],
        [0.0, 0.0, 0.0, 1.0],
        atol=1e-10,
    )

    results.check(
        "Última fila homogénea correcta",
        bottom_row_ok,
        f"Fila: {matrix[3, :]}",
    )

    camera_rotation_ok = np.allclose(
        R_BODY_FROM_CAMERA.T @ R_BODY_FROM_CAMERA,
        np.eye(3),
        atol=1e-10,
    )

    results.check(
        "R_BODY_FROM_CAMERA ortogonal",
        camera_rotation_ok,
        f"det = {np.linalg.det(R_BODY_FROM_CAMERA):.1f}",
    )


# ============================================================
# VERIFICACIÓN 2: COLMAP -> poses_drone_FLU.csv
# ============================================================

def verify_alignment_output(
    expected,
    aligned_rows,
    results,
):
    expected_names = set(expected)
    aligned_names = set(aligned_rows)

    results.check(
        "Mismo conjunto de imágenes COLMAP y poses_drone_FLU",
        expected_names == aligned_names,
        (
            f"COLMAP: {len(expected_names)}, "
            f"poses_drone_FLU: {len(aligned_names)}, "
            f"faltantes: {len(expected_names - aligned_names)}, "
            f"extras: {len(aligned_names - expected_names)}"
        ),
    )

    common = expected_names & aligned_names

    position_errors = []
    angular_errors = []
    quaternion_norm_errors = []

    for image_name in common:

        row = aligned_rows[image_name]
        pose = expected[image_name]

        try:
            actual_position, actual_q = get_pose_from_row(
                row,
                ["x_m", "y_m", "z_m"],
                ["qx", "qy", "qz", "qw"],
            )

            expected_position = pose["position"]
            expected_q = pose["quaternion_wxyz"]

            position_error = float(
                np.linalg.norm(
                    actual_position - expected_position
                )
            )

            angular_error = quaternion_angular_error_deg(
                expected_q,
                actual_q,
            )

            raw_q = np.array(
                [
                    safe_float(row["qw"], "qw"),
                    safe_float(row["qx"], "qx"),
                    safe_float(row["qy"], "qy"),
                    safe_float(row["qz"], "qz"),
                ],
                dtype=np.float64,
            )

            norm_error = abs(
                np.linalg.norm(raw_q) - 1.0
            )

            position_errors.append(position_error)
            angular_errors.append(angular_error)
            quaternion_norm_errors.append(norm_error)

        except (VerificationError, KeyError) as exc:
            results.check(
                f"Pose numérica válida: {image_name}",
                False,
                str(exc),
            )

    if position_errors:
        max_position_error = max(position_errors)
        mean_position_error = float(np.mean(position_errors))

        results.check(
            "Posiciones FLU reconstruidas desde COLMAP",
            max_position_error < POSITION_TOL,
            (
                f"Error máximo = {max_position_error:.3e} m; "
                f"error medio = {mean_position_error:.3e} m"
            ),
        )

    if angular_errors:
        max_angular_error = max(angular_errors)
        mean_angular_error = float(np.mean(angular_errors))

        results.check(
            "Orientaciones C2W reconstruidas desde COLMAP",
            max_angular_error < ROTATION_TOL_DEG,
            (
                f"Error angular máximo = {max_angular_error:.6f}°; "
                f"medio = {mean_angular_error:.6f}°"
            ),
        )

    if quaternion_norm_errors:
        max_norm_error = max(quaternion_norm_errors)

        results.check(
            "Quaterniones de poses_drone_FLU normalizados",
            max_norm_error < 1e-5,
            f"Error máximo de norma = {max_norm_error:.3e}",
        )

    return common


# ============================================================
# VERIFICACIÓN 3: poses_drone_FLU -> pose_validation_all
# ============================================================

def compare_pose_csvs(
    source_rows,
    target_rows,
    source_position_columns,
    target_position_columns,
    results,
    label,
):
    source_names = set(source_rows)
    target_names = set(target_rows)

    same_names = source_names == target_names

    results.check(
        f"{label}: mismo conjunto de imágenes",
        same_names,
        (
            f"Origen: {len(source_names)}, "
            f"destino: {len(target_names)}, "
            f"faltantes: {len(source_names - target_names)}, "
            f"extras: {len(target_names - source_names)}"
        ),
    )

    common = source_names & target_names

    max_position_error = 0.0
    max_quaternion_error = 0.0
    comparison_count = 0

    for image_name in common:

        source = source_rows[image_name]
        target = target_rows[image_name]

        try:
            source_position, source_q = get_pose_from_row(
                source,
                source_position_columns,
                ["qx", "qy", "qz", "qw"],
            )

            target_position, target_q = get_pose_from_row(
                target,
                target_position_columns,
                ["qx", "qy", "qz", "qw"],
            )

            position_error = float(
                np.max(
                    np.abs(source_position - target_position)
                )
            )

            quaternion_error = float(
                np.max(
                    np.abs(source_q - target_q)
                )
            )

            # La comparación componente a componente de quaternion
            # se hace aquí porque estos CSV deben conservar exactamente
            # los valores, incluido el signo del quaternion.
            max_position_error = max(
                max_position_error,
                position_error,
            )

            max_quaternion_error = max(
                max_quaternion_error,
                quaternion_error,
            )

            comparison_count += 1

        except (VerificationError, KeyError) as exc:
            results.check(
                f"{label}: valores válidos en {image_name}",
                False,
                str(exc),
            )

    results.check(
        f"{label}: posiciones conservadas",
        max_position_error < CSV_TOL,
        f"Error absoluto máximo = {max_position_error:.3e}",
    )

    results.check(
        f"{label}: quaterniones conservados",
        max_quaternion_error < CSV_TOL,
        f"Error absoluto máximo = {max_quaternion_error:.3e}",
    )

    print(
        f"       Poses comparadas: {comparison_count}"
    )


# ============================================================
# MANUAL REVIEW Y ASIGNACIÓN DE SPLITS
# ============================================================

def read_manual_review(path: Path):
    """
    Lee overrides de manual_review.txt.

    Formato esperado:
        image_name,status

    También admite líneas separadas por espacios o tabuladores.
    Las líneas de comentario se ignoran.
    """

    overrides = {}

    if not path.is_file():
        return overrides

    with path.open("r", encoding="utf-8-sig") as f:

        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            # Permite CSV y separadores sencillos.
            if "," in line:
                parts = [
                    p.strip().strip('"')
                    for p in line.split(",", 1)
                ]
            else:
                parts = line.split()

            if len(parts) < 2:
                continue

            image_name = parts[0]
            status = parts[1].strip().lower()

            if status in {"valid", "suspicious", "invalid"}:
                overrides[image_name] = status

    return overrides


def extract_video_and_frame(image_name):
    """
    Reproduce la identificación de video/frame utilizada
    por split_dataset.py.
    """

    filename = Path(image_name).name

    video_names = sorted(
        VIDEO_SPLITS.keys(),
        key=len,
        reverse=True,
    )

    for video_name in video_names:

        pattern = (
            rf"^{re.escape(video_name)}"
            rf"(?:_frame)?_?\d+\.(?:jpg|jpeg|png)$"
        )

        match = re.match(
            pattern,
            filename,
            flags=re.IGNORECASE,
        )

        if match:
            frame_match = re.search(
                r"(\d+)\.(?:jpg|jpeg|png)$",
                filename,
                flags=re.IGNORECASE,
            )

            frame_index = (
                int(frame_match.group(1))
                if frame_match
                else None
            )

            return video_name, frame_index

    return None, None


def verify_split_output(
    validation_rows,
    split_rows,
    manual_review_path,
    results,
):
    """
    Comprueba:
        - que poses_split solo contenga poses válidas;
        - que se conserven las posiciones y quaterniones;
        - que la asignación train/val corresponda al video;
        - que no existan poses válidas sin asignación;
        - que no haya solapamiento entre videos de train y val.
    """

    overrides = read_manual_review(manual_review_path)

    effective_status = {}

    for image_name, row in validation_rows.items():

        status = row.get("status", "").strip().lower()

        if image_name in overrides:
            status = overrides[image_name]

        effective_status[image_name] = status

    expected_names = set()
    unassigned_valid = []
    expected_splits = {}
    video_assignments = defaultdict(set)

    for image_name, status in effective_status.items():

        if status != "valid":
            continue

        video_name, frame_index = extract_video_and_frame(
            image_name
        )

        if video_name is None:
            unassigned_valid.append(image_name)
            continue

        split = VIDEO_SPLITS.get(video_name)

        if split is None:
            unassigned_valid.append(image_name)
            continue

        expected_names.add(image_name)
        expected_splits[image_name] = split
        video_assignments[video_name].add(split)

    actual_names = set(split_rows)

    results.check(
        "Todas las poses válidas tienen video/split asignado",
        len(unassigned_valid) == 0,
        (
            f"Sin asignación: {len(unassigned_valid)}"
            + (
                f"; ejemplos: {unassigned_valid[:5]}"
                if unassigned_valid
                else ""
            )
        ),
    )

    results.check(
        "poses_split contiene exactamente las poses válidas asignables",
        actual_names == expected_names,
        (
            f"Esperadas: {len(expected_names)}, "
            f"obtenidas: {len(actual_names)}, "
            f"faltantes: {len(expected_names - actual_names)}, "
            f"extras: {len(actual_names - expected_names)}"
        ),
    )

    invalid_in_split = [
        name
        for name in actual_names
        if effective_status.get(name) != "valid"
    ]

    results.check(
        "No hay poses suspicious/invalid en poses_split",
        len(invalid_in_split) == 0,
        (
            f"Encontradas: {len(invalid_in_split)}"
            + (
                f"; ejemplos: {invalid_in_split[:5]}"
                if invalid_in_split
                else ""
            )
        ),
    )

    max_position_error = 0.0
    max_quaternion_error = 0.0
    wrong_split = []
    missing_metadata = []
    missing_image_ids = []

    common = actual_names & set(validation_rows)

    for image_name in common:

        source = validation_rows[image_name]
        target = split_rows[image_name]

        try:
            source_position, source_q = get_pose_from_row(
                source,
                ["x_m", "y_m", "z_m"],
                ["qx", "qy", "qz", "qw"],
            )

            target_position, target_q = get_pose_from_row(
                target,
                ["x", "y", "z"],
                ["qx", "qy", "qz", "qw"],
            )

            position_error = float(
                np.max(
                    np.abs(source_position - target_position)
                )
            )

            quaternion_error = float(
                np.max(
                    np.abs(source_q - target_q)
                )
            )

            max_position_error = max(
                max_position_error,
                position_error,
            )

            max_quaternion_error = max(
                max_quaternion_error,
                quaternion_error,
            )

        except (VerificationError, KeyError) as exc:
            results.check(
                f"Pose split válida: {image_name}",
                False,
                str(exc),
            )

        expected_split = expected_splits.get(image_name)
        actual_split = target.get("split", "").strip().lower()

        if actual_split not in {"train", "val"}:
            wrong_split.append(
                (image_name, actual_split, expected_split)
            )

        elif expected_split != actual_split:
            wrong_split.append(
                (image_name, actual_split, expected_split)
            )

        # Las imágenes ref_frame son referencias físicas independientes,
        # no frames de un video convencional. Se excluyen únicamente
        # de la comprobación de metadatos video_name/frame_index.
        is_reference_image = re.fullmatch(
            r"ref_frame\d+\.(?:jpg|jpeg|png)",
            Path(image_name).name,
            flags=re.IGNORECASE,
        )

        if not is_reference_image:
            if not target.get("video_name", "").strip():
                missing_metadata.append(image_name)

            if not target.get("frame_index", "").strip():
                missing_metadata.append(image_name)

        if (
            "image_id" in source
            and "image_id" in target
            and source["image_id"].strip() != target["image_id"].strip()
        ):
            missing_image_ids.append(image_name)

    results.check(
        "Posiciones conservadas en poses_split",
        max_position_error < CSV_TOL,
        f"Error absoluto máximo = {max_position_error:.3e}",
    )

    results.check(
        "Quaterniones conservados en poses_split",
        max_quaternion_error < CSV_TOL,
        f"Error absoluto máximo = {max_quaternion_error:.3e}",
    )

    results.check(
        "Asignación train/val correcta",
        len(wrong_split) == 0,
        (
            f"Asignaciones incorrectas: {len(wrong_split)}"
            + (
                f"; ejemplos: {wrong_split[:5]}"
                if wrong_split
                else ""
            )
        ),
    )

    results.check(
        "Metadatos video_name/frame_index presentes "
        "(excluyendo imágenes de referencia)",
        len(missing_metadata) == 0,
        (
            f"Filas incompletas: {len(missing_metadata)}; "
            "las imágenes ref_frame están excluidas."
        ),
    )

    results.check(
        "image_id conservado",
        len(missing_image_ids) == 0,
        f"IDs diferentes: {len(missing_image_ids)}",
    )

    overlapping_videos = [
        video
        for video, splits in video_assignments.items()
        if len(splits) > 1
    ]

    results.check(
        "Ningún video aparece en train y val",
        len(overlapping_videos) == 0,
        (
            f"Videos con solapamiento: {overlapping_videos}"
        ),
    )

    train_count = sum(
        1 for split in expected_splits.values()
        if split == "train"
    )

    val_count = sum(
        1 for split in expected_splits.values()
        if split == "val"
    )

    print("\nDistribución esperada:")
    print(f"  Train: {train_count}")
    print(f"  Val:   {val_count}")
    print(f"  Total: {len(expected_names)}")


# ============================================================
# MAIN
# ============================================================

def parse_args():

    default_root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(
        description=(
            "Verifica independientemente la convención C2W "
            "en el pipeline COLMAP."
        )
    )

    parser.add_argument(
        "--version",
        type=str,
        default=DEFAULT_VERSION,
        help=f"Versión del dataset (default: {DEFAULT_VERSION})",
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help="Raíz del repositorio.",
    )

    return parser.parse_args()


def main():

    args = parse_args()

    root = args.root.resolve()
    version = args.version

    results = Results()

    print("=" * 68)
    print("VERIFICADOR INDEPENDIENTE DEL PIPELINE C2W")
    print("=" * 68)

    print(f"Repositorio: {root}")
    print(f"Versión:     {version}")

    # --------------------------------------------------------
    # RUTAS
    # --------------------------------------------------------

    colmap_images_path = (
        root
        / "results_colmap"
        / version
        / "sparse"
        / "0_txt"
        / "images.txt"
    )

    alignment_dir = (
        root
        / "results_colmap"
        / version
        / "alignment"
    )

    references_path = (
        root
        / "dataset"
        / version
        / "colmap_reference_positions.txt"
    )

    aligned_path = (
        alignment_dir
        / "poses_drone_FLU.csv"
    )

    transform_path = (
        alignment_dir
        / "similarity_transform_colmap_to_FLU.txt"
    )

    validation_path = (
        alignment_dir
        / "pose_validation_all.csv"
    )

    manual_review_path = (
        alignment_dir
        / "manual_review.txt"
    )

    split_path = (
        root
        / "dataset"
        / version
        / "poses_split.csv"
    )

    # --------------------------------------------------------
    # EXISTENCIA DE ARCHIVOS
    # --------------------------------------------------------

    print("\n[1] Comprobación de archivos")

    required_files = [
        (colmap_images_path, "COLMAP images.txt"),
        (references_path, "referencias físicas"),
        (aligned_path, "poses_drone_FLU.csv"),
        (transform_path, "transformación COLMAP -> FLU"),
        (validation_path, "pose_validation_all.csv"),
        (split_path, "poses_split.csv"),
    ]

    for path, description in required_files:
        ensure_file(path, description)
        print(f"  OK: {description}")

    results.check(
        "Todos los archivos requeridos existen",
        True,
        f"Versión: {version}",
    )

    # --------------------------------------------------------
    # LECTURA DE ARCHIVOS
    # --------------------------------------------------------

    print("\n[2] Lectura de COLMAP y CSV")

    colmap_images = read_colmap_images(
        colmap_images_path
    )

    aligned_rows = read_csv_by_image(
        aligned_path
    )

    validation_rows = read_csv_by_image(
        validation_path
    )

    split_rows = read_csv_by_image(
        split_path
    )

    transform = read_similarity_transform(
        transform_path
    )

    print(f"  Imágenes COLMAP:       {len(colmap_images)}")
    print(f"  poses_drone_FLU:       {len(aligned_rows)}")
    print(f"  pose_validation_all:   {len(validation_rows)}")
    print(f"  poses_split:           {len(split_rows)}")
    print(f"  Escala:                {transform['scale']:.12f}")

    results.check(
        "COLMAP contiene imágenes",
        len(colmap_images) > 0,
        f"Imágenes: {len(colmap_images)}",
    )

    results.check(
        "CSV de alineación contiene poses",
        len(aligned_rows) > 0,
        f"Poses: {len(aligned_rows)}",
    )

    results.check(
        "CSV de validación contiene poses",
        len(validation_rows) > 0,
        f"Poses: {len(validation_rows)}",
    )

    results.check(
        "CSV split contiene poses",
        len(split_rows) > 0,
        f"Poses: {len(split_rows)}",
    )

    # --------------------------------------------------------
    # TRANSFORMACIÓN
    # --------------------------------------------------------

    print("\n[3] Verificación de la transformación")

    verify_transform(
        transform,
        results,
    )

    # --------------------------------------------------------
    # RECONSTRUCCIÓN INDEPENDIENTE
    # --------------------------------------------------------

    print("\n[4] Reconstrucción C2W desde COLMAP")

    expected = reconstruct_expected_poses(
        colmap_images,
        transform,
    )

    print(
        f"  Poses reconstruidas: {len(expected)}"
    )

    common_names = verify_alignment_output(
        expected,
        aligned_rows,
        results,
    )

    # --------------------------------------------------------
    # ALINEACIÓN -> VALIDACIÓN
    # --------------------------------------------------------

    print("\n[5] Conservación entre alineación y validación")

    compare_pose_csvs(
        aligned_rows,
        validation_rows,
        ["x_m", "y_m", "z_m"],
        ["x_m", "y_m", "z_m"],
        results,
        "poses_drone_FLU -> pose_validation_all",
    )

    # --------------------------------------------------------
    # VALIDACIÓN -> SPLIT
    # --------------------------------------------------------

    print("\n[6] Conservación entre validación y split")

    verify_split_output(
        validation_rows,
        split_rows,
        manual_review_path,
        results,
    )

    # --------------------------------------------------------
    # RESULTADO
    # --------------------------------------------------------

    print("\n[7] Resumen")

    print(
        f"Imágenes comunes COLMAP/alineación: "
        f"{len(common_names)}"
    )

    results.summary()

    if results.failures > 0:
        return 1

    return 0


if __name__ == "__main__":

    try:
        sys.exit(main())

    except VerificationError as exc:
        print("\n" + "=" * 68)
        print("ERROR DE VERIFICACIÓN")
        print("=" * 68)
        print(str(exc))
        sys.exit(2)

    except KeyboardInterrupt:
        print("\nVerificación interrumpida.")
        sys.exit(130)
