# export_predictions_pkl.py

"""
Exporta predicciones de un checkpoint ResNet18 al formato PKL
utilizado por el evaluador original de MapNet.

Formato:
{
    "targ_poses": np.ndarray (N, 7),
    "pred_poses": np.ndarray (N, 7),
    "valid_indices": np.ndarray (N,)
}

Orden de las poses:
[x, y, z, qx, qy, qz, qw]
"""

from pathlib import Path
import argparse
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import ColmapPoseDataset
from model import ResNetPoseRegressor, normalize_quaternion


def export_predictions(
    run_dir: Path,
    split: str = "val",
    batch_size: int = 8,
    num_workers: int = 0,
    device_name: str = "auto",
    output_path: Path | None = None,
):
    run_dir = Path(run_dir)
    checkpoint_path = run_dir / "best_model.pth"
    run_info_path = run_dir / "run_info.json"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el checkpoint: {checkpoint_path}"
        )

    if not run_info_path.is_file():
        raise FileNotFoundError(
            f"No se encontró run_info.json: {run_info_path}"
        )

    import json

    run_info = json.loads(run_info_path.read_text())
    version = run_info.get("args", {}).get("version", "v2_0")

    if device_name == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device_name)

    print("=" * 65)
    print("EXPORTACIÓN DE PREDICCIONES RESNET18")
    print("=" * 65)
    print("Ejecución:", run_dir.name)
    print("Dataset:", version)
    print("Split:", split)
    print("Dispositivo:", device)

    # Cargar checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    checkpoint_version = checkpoint.get("dataset_version")
    if checkpoint_version and checkpoint_version != version:
        raise ValueError(
            f"Versiones incompatibles: run_info={version}, "
            f"checkpoint={checkpoint_version}"
        )

    if "position_mean" not in checkpoint:
        raise KeyError("El checkpoint no contiene position_mean.")

    if "position_std" not in checkpoint:
        raise KeyError("El checkpoint no contiene position_std.")

    position_mean = checkpoint["position_mean"].to(device)
    position_std = checkpoint["position_std"].to(device)

    # Reconstruir ResNet18.
    pretrained = not run_info.get(
        "args", {}
    ).get("no_pretrained", False)

    model = ResNetPoseRegressor(pretrained=pretrained).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Dataset y DataLoader.
    dataset = ColmapPoseDataset(
        split=split,
        version=version,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    print("Imágenes en el split:", len(dataset))
    print("Mejor época:", checkpoint.get("epoch", "desconocida"))
    print(
        "Mejor val_loss:",
        checkpoint.get("best_val_loss", "desconocida"),
    )

    predicted_poses = []
    target_poses = []

    with torch.no_grad():
        for batch_idx, (images, targets, image_names) in enumerate(loader):
            images = images.to(device)

            # Inferencia.
            predictions = model(images)

            # Desnormalizar posición predicha.
            predicted_position = (
                predictions[:, :3] * position_std + position_mean
            )

            # Normalizar cuaternión predicho.
            predicted_quaternion = normalize_quaternion(
                predictions[:, 3:7]
            )

            # Ground truth: ya está en unidades originales.
            target_position = targets[:, :3]
            target_quaternion = targets[:, 3:7]

            # Mantener orden [x, y, z, qx, qy, qz, qw].
            batch_predictions = torch.cat(
                [predicted_position, predicted_quaternion],
                dim=1,
            )

            batch_targets = torch.cat(
                [target_position, target_quaternion],
                dim=1,
            )

            predicted_poses.append(
                batch_predictions.cpu().numpy()
            )
            target_poses.append(
                batch_targets.cpu().numpy()
            )

            if (batch_idx + 1) % 10 == 0 or (
                batch_idx + 1 == len(loader)
            ):
                print(
                    f"Procesados: "
                    f"{min((batch_idx + 1) * batch_size, len(dataset))}"
                    f"/{len(dataset)}"
                )

    # Concatenar todos los batches.
    pred_poses = np.concatenate(
        predicted_poses, axis=0
    ).astype(np.float32)

    targ_poses = np.concatenate(
        target_poses, axis=0
    ).astype(np.float32)

    # Todos los elementos del split fueron evaluados.
    # Los índices son relativos al orden del split del dataset.
    valid_indices = np.arange(
        len(dataset), dtype=np.int64
    )

    if pred_poses.shape != targ_poses.shape:
        raise RuntimeError(
            f"Dimensiones incompatibles: "
            f"pred={pred_poses.shape}, targ={targ_poses.shape}"
        )

    if pred_poses.shape != (len(dataset), 7):
        raise RuntimeError(
            f"Forma inesperada de las poses: {pred_poses.shape}"
        )

    if not (
        np.isfinite(pred_poses).all()
        and np.isfinite(targ_poses).all()
    ):
        raise RuntimeError("Se encontraron valores NaN o infinitos.")

    # Formato compatible con el evaluador original.
    results = {
        "targ_poses": targ_poses,
        "pred_poses": pred_poses,
        "valid_indices": valid_indices,
    }

    if output_path is None:
        output_path = run_dir / f"predictions_{split}.pkl"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as file:
        pickle.dump(results, file, protocol=pickle.HIGHEST_PROTOCOL)

    print("\nExportación completada.")
    print("Archivo:", output_path)
    print("Ground truth:", targ_poses.shape)
    print("Predicciones:", pred_poses.shape)
    print("Índices válidos:", valid_indices.shape)
    print("Orden de pose: [x, y, z, qx, qy, qz, qw]")
    print("=" * 65)

    return results


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Exporta las predicciones de un checkpoint ResNet18 "
            "a un archivo PKL."
        )
    )

    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Carpeta de la ejecución que contiene best_model.pth.",
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu o cuda.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta opcional del PKL de salida.",
    )

    args = parser.parse_args()

    export_predictions(
        run_dir=args.run,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_name=args.device,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
