import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Union, List, OrderedDict

import wandb
import torch
import torchmetrics
import yaml

# Reuse the shared root helper when available (falls back cleanly inside minkloc Docker)
_REPO_ROOT = Path(__file__).resolve().parents[2]
if (_REPO_ROOT / "src" / "utils" / "model_stats.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))
try:
    from src.utils.model_stats import log_model_params as _shared_log_model_params
except Exception:
    _shared_log_model_params = None


def log_model_params(run, model: torch.nn.Module) -> dict:
    """Log total, trainable, non-trainable parameter counts and size (MB) to W&B."""
    if _shared_log_model_params is not None:
        return _shared_log_model_params(run, model)

    seen = set()
    total = 0
    trainable = 0
    total_bytes = 0
    for param in model.parameters():
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        numel = int(param.numel())
        total += numel
        if param.requires_grad:
            trainable += numel
        total_bytes += numel * int(param.element_size())
    stats = {
        "model/total_params": total,
        "model/trainable_params": trainable,
        "model/non_trainable_params": total - trainable,
        "model/params_mb": round(total_bytes / (1024 * 1024), 4),
    }
    if run is not None:
        run.summary.update(stats)
        run.config.update(stats, allow_val_change=True)
    return stats

PROJECT = "ligand-identification"
ENTITY = "agata-bielska"


def get_run(tags: Union[List[str], None] = None):
    run = wandb.init(
        project=PROJECT,
        entity=ENTITY,
        mode="online",
        tags=tags if tags is not None else []
    )
    return run



def compute_metrics(preds: torch.Tensor, target: torch.Tensor) -> dict:
    """Compute classification metrics, including multiclass Brier score."""
    target_idx = target.long().reshape(-1)
    valid_mask = target_idx >= 0
    if not torch.all(valid_mask):
        preds = preds[valid_mask]
        target_idx = target_idx[valid_mask]
    num_classes = preds.shape[1]
    probabilities = torch.softmax(preds.float(), dim=1)
    one_hot_target = torch.nn.functional.one_hot(
        target_idx, num_classes=num_classes
    ).to(dtype=probabilities.dtype)
    brier_score = (probabilities - one_hot_target).square().sum(dim=1).mean()
    ranks = (preds.argsort(dim=1, descending=True) == target_idx.unsqueeze(1)).nonzero(
        as_tuple=False
    )[:, 1] + 1

    top5_acc  = torchmetrics.functional.accuracy(preds, target_idx, top_k=5,  num_classes=num_classes) if num_classes > 5  else 1.0
    top10_acc = torchmetrics.functional.accuracy(preds, target_idx, top_k=10, num_classes=num_classes) if num_classes > 10 else 1.0
    top20_acc = torchmetrics.functional.accuracy(preds, target_idx, top_k=20, num_classes=num_classes) if num_classes > 20 else 1.0

    def to_float(x):
        return x.item() if isinstance(x, torch.Tensor) else float(x)

    return {
        "eval/accuracy":        to_float(torchmetrics.functional.accuracy(preds, target_idx, num_classes=num_classes)),
        "eval/top5_accuracy":   to_float(top5_acc),
        "eval/top10_accuracy":  to_float(top10_acc),
        "eval/top20_accuracy":  to_float(top20_acc),
        "eval/macro_recall":    to_float(torchmetrics.functional.recall(preds, target_idx, average="macro", num_classes=num_classes)),
        "eval/micro_recall":    to_float(torchmetrics.functional.recall(preds, target_idx, average="micro", num_classes=num_classes)),
        "eval/micro_precision": to_float(torchmetrics.functional.precision(preds, target_idx, average="micro", num_classes=num_classes)),
        "eval/micro_f1":        to_float(torchmetrics.functional.f1_score(preds, target_idx, average="micro", num_classes=num_classes)),
        "eval/mean_rank":       to_float(ranks.float().mean()),
        "eval/brier_score":     to_float(brier_score),
    }


def log_epoch_and_model(
        run,
        model: torch.nn.Module,
        epoch: int,
        preds: torch.Tensor,
        target: torch.Tensor,
        model_name: str,
        config_file: str = "../cfg/train.yaml",
        prefix: str = "eval",
        update_summary: bool = True,
) -> dict:
    """Save model checkpoint and log all metrics."""
    with open(config_file) as fp:
        config = yaml.safe_load(fp)

    models_path = os.path.join("logs", "models")
    os.makedirs(models_path, exist_ok=True)
    time_str = str(datetime.now()).replace(" ", "-")
    file_path = os.path.join(models_path, f"{time_str}-epoch-{epoch}.pt")
    torch.save(model.state_dict(), file_path)

    artifact = wandb.Artifact(
        name=f"LIGANDS-{config['model']}".upper(),
        type="model",
        metadata={"run_id": run.id, "epoch": epoch}
    )
    artifact.add_file(file_path)
    run.log_artifact(artifact)

    # reuse log_epoch for the actual metric logging
    metrics = log_epoch(
        run,
        preds,
        target,
        epoch,
        prefix=prefix,
        update_summary=update_summary,
    )

    # local log file
    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", "log.txt")
    if not os.path.isfile(path):
        with open(path, "a") as fp:
            fp.write("time,epoch," + ",".join(k.split("/", 1)[1] for k in metrics.keys()) + "\n")
    time_str = str(datetime.now()).replace(" ", "-")
    with open(path, "a") as fp:
        fp.write(f"{time_str},{epoch}," + ",".join(str(v) for v in metrics.values()) + "\n")
    return metrics


def log_config(
        run,
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        optimizer: torch.nn.Module,
        dataset,
) -> None:
    if hasattr(dataset, 'labels'):
        instances = dataset.labels.shape[0]
        num_labels = dataset.labels.shape[1]
    elif hasattr(dataset, "datasets"):
        instances = sum(len(child) for child in dataset.datasets)
        num_labels = len({
            label
            for child in dataset.datasets
            for _, label in child.samples
        })
    else:
        instances = len(dataset)
        num_labels = len(set(label for _, label in dataset.samples))

    run.config.update({
        "model/class":               type(model).__name__,
        "model/structure":           str(model),
        "dataset/instances":         instances,
        "dataset/labels":            num_labels,
        "criterion/class":           type(criterion).__name__,
        "criterion/label_smoothing": float(getattr(criterion, "label_smoothing", 0.0)),
        "optimizer/class":           type(optimizer).__name__,
        "optimizer/learning_rate":   optimizer.defaults["lr"],
        "optimizer/weight_decay":    optimizer.defaults["weight_decay"],
    })
    log_model_params(run, model)


def log_train_batch(run, loss: float, epoch: int, batch_idx: int) -> None:
    """Log training loss after each optimizer step."""
    run.log({
        "train/loss": loss,
        "train/epoch": epoch,
        "train/batch": batch_idx,
    })


def log_epoch(
        run,
        preds: torch.Tensor,
        target: torch.Tensor,
        epoch: int,
        prefix: str = "eval",
        update_summary: bool = True,
) -> dict:
    """Log all metrics for a given epoch to wandb and return the logged metrics."""
    metrics = compute_metrics(preds, target)
    # Optionally remap prefix if different from 'eval'
    if prefix != "eval":
        metrics = {k.replace("eval/", f"{prefix}/", 1): v for k, v in metrics.items()}
    run.log({**metrics, "epoch": epoch})
    if update_summary:
        run.summary.update(metrics)
    return metrics