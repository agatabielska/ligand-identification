"""Export per-sample test predictions for the six finalized MinkLoc models."""

import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Dict, Mapping, Tuple

import MinkowskiEngine as ME
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import models
from data_new import BlobDataset, collation_fn_sparse


ROOT = Path(__file__).resolve().parents[1]
DATASETS = (
    "unthresholded-transform-probabilistic",
    "thresholded-transform-probabilistic",
    "thresholded-transform-uniform",
)
CSV_COLUMNS = (
    "sample_identifier",
    "true_class",
    "predicted_class",
    "model_certainty",
    "true_class_rank",
)
BLOCK_PATTERN = re.compile(r"^backbone\.blocks\.(\d+)\.(\d+)\.conv1\.kernel$")
TCONV_PATTERN = re.compile(r"^backbone\.tconvs\.(\d+)\.kernel$")
MODEL_HPARAMETERS = (
    "planes",
    "layers",
    "num_top_down",
    "conv0_kernel_size",
    "feature_size",
    "block",
    "pooling",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--accuracy-checkpoints-dir",
        type=Path,
        default=ROOT / "accuracy-optimized",
    )
    parser.add_argument(
        "--loss-checkpoints-dir",
        type=Path,
        default=ROOT / "loss-optimized",
    )
    parser.add_argument(
        "--loss-metadata",
        type=Path,
        default=ROOT / "logs" / "hpo" / "best_parameters.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "predictions")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def contiguous_indices(indices, description: str) -> Tuple[int, ...]:
    result = tuple(sorted(indices))
    if result != tuple(range(len(result))):
        raise ValueError(
            "Cannot infer model architecture: {} indices are not contiguous: {}".format(
                description, result
            )
        )
    return result


def infer_model_overrides(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, object]:
    blocks = {}
    for key, tensor in state_dict.items():
        match = BLOCK_PATTERN.match(key)
        if match:
            stage, block = int(match.group(1)), int(match.group(2))
            blocks.setdefault(stage, {})[block] = tensor

    stages = contiguous_indices(blocks, "backbone stages")
    planes = []
    layers = []
    for stage in stages:
        block_indices = contiguous_indices(blocks[stage], "blocks in stage {}".format(stage))
        planes.append(int(blocks[stage][block_indices[0]].shape[-1]))
        layers.append(len(block_indices))

    top_down_indices = contiguous_indices(
        (
            int(match.group(1))
            for key in state_dict
            for match in [TCONV_PATTERN.match(key)]
            if match
        ),
        "top-down layers",
    )
    initial_kernel = state_dict["backbone.conv0.kernel"]
    kernel_points = int(initial_kernel.shape[0])
    conv0_kernel_size = round(kernel_points ** (1.0 / 3.0))
    if conv0_kernel_size ** 3 != kernel_points:
        raise ValueError(
            "Cannot infer conv0_kernel_size from {} kernel points".format(kernel_points)
        )

    lateral_projection = state_dict["backbone.conv1x1.0.kernel"]
    block = (
        "ECABasicBlock"
        if any(".eca." in key for key in state_dict)
        else "BasicBlock"
    )
    pooling = (
        "netvladgc"
        if any("pooling.pooling.net_vlad.context_gating." in key for key in state_dict)
        else "netvlad"
    )
    return {
        "planes": planes,
        "layers": layers,
        "num_top_down": len(top_down_indices),
        "conv0_kernel_size": conv0_kernel_size,
        "feature_size": int(lateral_projection.shape[1]),
        "block": block,
        "pooling": pooling,
    }


def class_mapping(dataset_path: Path) -> Dict[str, int]:
    classes = set()
    for split in ("train", "val", "test", "holdout"):
        split_path = dataset_path / split
        if split_path.is_dir():
            classes.update(
                path.name for path in split_path.iterdir() if path.is_dir()
            )
    if not classes:
        raise FileNotFoundError("No class directories found under {}".format(dataset_path))
    return {name: index for index, name in enumerate(sorted(classes))}


def validate_loss_metadata(
    metadata_path: Path, dataset_name: str, overrides: Mapping[str, object]
) -> None:
    with metadata_path.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    dataset_metadata = metadata.get(dataset_name)
    if not dataset_metadata:
        raise KeyError(
            "Loss-model metadata has no entry for {}".format(dataset_name)
        )
    if dataset_metadata.get("objective_metric") != "loss":
        raise ValueError(
            "{} is not marked as loss-optimized in {}".format(
                dataset_name, metadata_path
            )
        )
    mismatches = {
        key: (dataset_metadata.get(key), overrides[key])
        for key in MODEL_HPARAMETERS
        if dataset_metadata.get(key) != overrides[key]
    }
    if mismatches:
        raise ValueError(
            "Loss checkpoint architecture does not match {}: {}".format(
                metadata_path, mismatches
            )
        )


def find_checkpoint(checkpoints_dir: Path, dataset_name: str) -> Path:
    candidates = []
    unpacked_checkpoint = checkpoints_dir / dataset_name / "final.pt"
    if unpacked_checkpoint.is_file():
        candidates.append(unpacked_checkpoint)
    candidates.extend(
        sorted(checkpoints_dir.glob("final-{}-*.zip".format(dataset_name)))
    )
    if len(candidates) != 1:
        raise FileNotFoundError(
            "Expected exactly one final checkpoint for {} in {}, found {}".format(
                dataset_name, checkpoints_dir, len(candidates)
            )
        )
    return candidates[0]


def load_state_dict(checkpoint_path: Path) -> Mapping[str, torch.Tensor]:
    if checkpoint_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(str(checkpoint_path)) as archive:
            members = [
                name
                for name in archive.namelist()
                if name.rsplit("/", 1)[-1] == "final.pt"
            ]
            if len(members) != 1:
                raise ValueError(
                    "Expected one final.pt inside {}, found {}".format(
                        checkpoint_path, len(members)
                    )
                )
            state_dict = torch.load(
                io.BytesIO(archive.read(members[0])), map_location="cpu"
            )
    else:
        state_dict = torch.load(str(checkpoint_path), map_location="cpu")
    if not isinstance(state_dict, Mapping):
        raise TypeError(
            "Checkpoint is not a state dict: {}".format(checkpoint_path)
        )
    return state_dict


def build_test_loader(dataset_path: Path, labels: Dict[str, int], batch_size: int):
    test_path = dataset_path / "test"
    if not test_path.is_dir():
        raise FileNotFoundError("Missing test split: {}".format(test_path))
    dataset = BlobDataset(str(test_path), label_to_idx=labels)
    if not dataset.samples:
        raise ValueError("No test samples found in {}".format(test_path))
    dataset.samples.sort(key=lambda sample: (sample[0].stem, sample[0].parent.name))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collation_fn_sparse,
    )


@torch.inference_mode()
def export_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    classes: Tuple[str, ...],
    output_path: Path,
    device: torch.device,
) -> int:
    model.to(device).eval()
    samples = loader.dataset.samples
    sample_offset = 0
    row_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for coordinates, features, labels in loader:
            batch = ME.SparseTensor(features, coordinates, device=device)
            targets = labels.long().to(device)
            logits = model(batch).float()
            if logits.shape[1] != len(classes):
                raise ValueError(
                    "Model output has {} classes but dataset has {}".format(
                        logits.shape[1], len(classes)
                    )
                )

            probabilities = F.softmax(logits, dim=1)
            predicted = probabilities.argmax(dim=1)
            target_logits = logits.gather(1, targets[:, None])
            class_indices = torch.arange(logits.shape[1], device=device)
            ranks = (
                (logits > target_logits).sum(dim=1)
                + ((logits == target_logits) & (class_indices < targets[:, None])).sum(
                    dim=1
                )
                + 1
            )

            for offset in range(len(targets)):
                sample_path = samples[sample_offset][0]
                true_index = int(targets[offset].item())
                predicted_index = int(predicted[offset].item())
                writer.writerow(
                    {
                        "sample_identifier": sample_path.stem,
                        "true_class": classes[true_index],
                        "predicted_class": classes[predicted_index],
                        "model_certainty": float(
                            probabilities[offset, predicted_index].item()
                        ),
                        "true_class_rank": int(ranks[offset].item()),
                    }
                )
                sample_offset += 1
                row_count += 1

    if sample_offset != len(samples):
        raise ValueError(
            "Predicted {} samples, but test dataset contains {}".format(
                sample_offset, len(samples)
            )
        )
    return row_count


def evaluate_model(
    objective: str,
    dataset_name: str,
    checkpoint_path: Path,
    data_root: Path,
    output_dir: Path,
    batch_size: int,
    device: torch.device,
    loss_metadata_path: Path,
) -> None:
    if not checkpoint_path.is_file():
        raise FileNotFoundError("Missing final checkpoint: {}".format(checkpoint_path))
    dataset_path = data_root / dataset_name.replace("-", "_")
    if not dataset_path.is_dir():
        raise FileNotFoundError("Missing dataset directory: {}".format(dataset_path))

    state_dict = load_state_dict(checkpoint_path)
    overrides = infer_model_overrides(state_dict)
    if objective == "loss":
        validate_loss_metadata(loss_metadata_path, dataset_name, overrides)

    labels = class_mapping(dataset_path)
    loader = build_test_loader(dataset_path, labels, batch_size)
    model = models.create("MinkLoc3D", overrides=overrides)
    model.load_state_dict(state_dict)

    output_path = output_dir / "final-{}-optimized-{}.csv".format(
        dataset_name, objective
    )
    count = export_predictions(
        model,
        loader,
        tuple(sorted(labels, key=labels.get)),
        output_path,
        device,
    )
    print(
        "Wrote {} {} predictions to {}".format(
            count, objective, output_path
        )
    )


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    # MinkLoc's model factory resolves its YAML config relative to scripts/.
    import os

    os.chdir(str(ROOT / "scripts"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for objective, checkpoints_dir in (
        ("accuracy", args.accuracy_checkpoints_dir),
        ("loss", args.loss_checkpoints_dir),
    ):
        for dataset_name in DATASETS:
            evaluate_model(
                objective,
                dataset_name,
                find_checkpoint(checkpoints_dir, dataset_name),
                args.data_root,
                args.output_dir,
                args.batch_size,
                device,
                args.loss_metadata,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
