"""Shared classification metrics for epoch-level validation and test logging."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn import metrics


@torch.no_grad()
def compute_epoch_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> dict[str, torch.Tensor]:
    """Compute exact epoch-aggregated classification metrics in pure PyTorch.

    ``loss`` is always standard unweighted Cross-Entropy (NLL, ``label_smoothing=0``)
    so architectures and HPO trials with different training losses or label smoothing
    are strictly comparable.
    """
    logits = logits.detach().float()
    targets = targets.detach().long().view(-1)
    if logits.numel() == 0 or targets.numel() == 0:
        raise ValueError("Cannot compute epoch metrics on an empty tensor.")

    loss = F.cross_entropy(logits, targets)
    probs = F.softmax(logits, dim=1)
    preds = logits.argmax(dim=1)
    correct = preds == targets
    acc = correct.float().mean()

    # Exact per-class TP / predicted / support counts for micro & macro precision/recall.
    tp = torch.bincount(targets[correct], minlength=num_classes).float()
    pred_counts = torch.bincount(preds, minlength=num_classes).float()
    true_counts = torch.bincount(targets, minlength=num_classes).float()

    # Micro precision = sum(TP) / sum(TP + FP).
    micro_precision = tp.sum() / pred_counts.sum().clamp_min(1.0)
    # Macro precision & recall with zero_division=0 across all num_classes.
    per_class_precision = torch.where(
        pred_counts > 0, tp / pred_counts.clamp_min(1.0), torch.zeros_like(tp)
    )
    per_class_recall = torch.where(
        true_counts > 0, tp / true_counts.clamp_min(1.0), torch.zeros_like(tp)
    )
    macro_precision = per_class_precision.mean()
    macro_recall = per_class_recall.mean()

    # 1-indexed rank of true class using stable descending sort for deterministic ties.
    sorted_indices = torch.argsort(logits, dim=1, descending=True, stable=True)
    ranks = (sorted_indices == targets.unsqueeze(1)).to(torch.int64).argmax(dim=1) + 1
    mean_rank = ranks.float().mean()

    # Multiclass Brier score: mean over samples of sum_c (p_c - y_c)^2.
    one_hot = F.one_hot(targets, num_classes=num_classes).float()
    brier_score = (probs - one_hot).square().sum(dim=1).mean()

    top_k = min(10, num_classes)
    top10_acc = (
        (logits.topk(top_k, dim=1).indices == targets.unsqueeze(1))
        .any(dim=1)
        .float()
        .mean()
    )

    return {
        "loss": loss,
        "acc": acc,
        "mean_rank": mean_rank,
        "micro_precision": micro_precision,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "brier_score": brier_score,
        "top10_acc": top10_acc,
    }


@torch.no_grad()
def compute_metrics(y_hat, y, n_channels):
    """Legacy numpy/sklearn helper retained for compatibility with older scripts."""
    loss = F.cross_entropy(y_hat, y).cpu().item()
    prob = F.softmax(y_hat, dim=1).cpu().numpy()
    y = y.squeeze().cpu().numpy()
    y_hat = y_hat.cpu().numpy()

    pred = y_hat.argmax(axis=1)
    labels = np.arange(n_channels)

    ranks = []
    for true_label, scores in zip(y, y_hat):
        sorted_idx = np.argsort(-scores)
        rank = np.where(sorted_idx == true_label)[0][0] + 1
        ranks.append(rank)

    return {
        "loss": loss,
        "acc": metrics.accuracy_score(y, pred),
        "top_10_acc": metrics.top_k_accuracy_score(y, prob, k=10, labels=labels),
        "brier_score": metrics.brier_score_loss(y, prob, labels=labels),
        "mean_rank": np.mean(ranks),
        "micro_precision": metrics.precision_score(
            y, pred, average="micro", zero_division=0
        ),
        "macro_precision": metrics.precision_score(
            y, pred, labels=labels, average="macro", zero_division=0
        ),
        "macro_recall": metrics.recall_score(
            y, pred, labels=labels, average="macro", zero_division=0
        ),
    }
