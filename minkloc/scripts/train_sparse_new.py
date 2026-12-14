import gc
import random

import MinkowskiEngine as ME
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

import logger_wandb as log
import models
import os
from cfg import read_config
from data_new import BlobDataset, collation_fn_sparse
from tqdm import tqdm

os.makedirs("checkpoints", exist_ok=True)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0, save_path="checkpoints/best_model_uniform.pth"):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path
        self.counter = 0
        self.best_loss = float('inf')
        self.best_epoch = None
        self.early_stop = False  # Initialize the file

    def __call__(self, val_loss, model, epoch=None):  # Pass the model here
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            if epoch is not None:
                self.best_epoch = epoch + 1
            self.counter = 0
            # Save the best weights
            torch.save(model.state_dict(), self.save_path)
            print(f"Validation loss decreased. Saving model to {self.save_path}")
            return True
        else:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
            return False


if __name__ == "__main__":
    torch.manual_seed(23)
    torch.use_deterministic_algorithms(True)

    cfg = read_config("../cfg/train.yaml")
    label_smoothing = float(cfg.get("label_smoothing", 0.1))

    device = torch.device("cuda" if torch.cuda.is_available() and cfg["device"] != "cpu" else "cpu")
    cpu = torch.device("cpu")

    run = log.get_run()

    # Create a unified label_to_idx mapping from all three splits to ensure consistent label encoding
    from pathlib import Path
    all_classes = set()
    for split in ["train", "val", "test"]:
        split_path = Path(cfg["dataset_dir"] + "/" + split)
        class_dirs = sorted([d.name for d in split_path.iterdir() if d.is_dir()])
        all_classes.update(class_dirs)
    
    all_classes = sorted(all_classes)
    label_to_idx = {cls_name: idx for idx, cls_name in enumerate(all_classes)}
    num_classes = len(label_to_idx)

    run.config.update({
        "dataset/name":    cfg["dataset_dir"].split("/")[-1],
        "batch_accum":     cfg["accum_iter"],
        "batch_size":      cfg["batch_size"],
        "label_smoothing": label_smoothing,
        "output_dim":      num_classes,
    })

    train = BlobDataset(cfg["dataset_dir"] + "/train", label_to_idx=label_to_idx)
    val = BlobDataset(cfg["dataset_dir"] + "/val", label_to_idx=label_to_idx)
    test = BlobDataset(cfg["dataset_dir"] + "/test", label_to_idx=label_to_idx)

    g_train, g_test = torch.Generator(), torch.Generator()
    g_train.manual_seed(42)
    g_test.manual_seed(42)
    train_dataloader = DataLoader(dataset=train, batch_size=cfg["batch_size"], collate_fn=collation_fn_sparse,
                                  num_workers=cfg["no_workers"], worker_init_fn=seed_worker, generator=g_train,
                                  shuffle=True)
    val_dataloader = DataLoader(dataset=val, batch_size=cfg["batch_size"], collate_fn=collation_fn_sparse,
                                 num_workers=cfg["no_workers"], worker_init_fn=seed_worker, generator=g_test,
                                 shuffle=False)
    test_dataloader = DataLoader(dataset=test, batch_size=cfg["batch_size"], collate_fn=collation_fn_sparse,
                                  num_workers=cfg["no_workers"], worker_init_fn=seed_worker, generator=g_test,
                                  shuffle=False)

    model = models.create(cfg["model"], overrides={"output_dim": num_classes})
    print(model)
    model.to(device)
    save_path = "checkpoints/original_sched_best_model_{dataset}.pth".format(dataset=cfg["dataset_dir"].split("/")[-1])

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    
    # important: scheduler changed
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=12, gamma=0.1)
    # scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.3)
    train_criterion = torch.nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=label_smoothing)
    # Validation and test loss always use pure unweighted CE (NLL, label_smoothing=0.0)
    eval_criterion = torch.nn.CrossEntropyLoss(ignore_index=-1)
    # mindelta changed, not checked yet
    early_stopper = EarlyStopping(patience=5, min_delta=0.1, save_path=save_path)

    log.log_config(run=run, model=model, criterion=train_criterion, optimizer=optimizer, dataset=train)

    accum_iter = cfg["accum_iter"]
    for e in tqdm(range(cfg["epochs"]), desc="epoch"):
        # train_dataloader.dataset.sample(e)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_total = 0.0
        train_count = 0
        train_predictions = []
        train_targets = []
        for idx, (coords, feats, labels) in tqdm(enumerate(train_dataloader), desc="batch", total=len(train_dataloader)):
            labels = labels.long().to(device=device)
            batch = ME.SparseTensor(feats, coords, device=device)
            try:
                labels_hat = model(batch)

                batch_loss = train_criterion(labels_hat, labels)
                loss = batch_loss / accum_iter
                loss.backward()
                train_loss_total += batch_loss.item() * labels.numel()
                train_count += labels.numel()
                train_predictions.append(labels_hat.detach().to(cpu))
                train_targets.append(labels.detach().to(cpu))
                del labels_hat

                if (idx + 1) % accum_iter == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    log.log_train_batch(run, loss=loss.item() * accum_iter, epoch=e, batch_idx=idx)
            except Exception as ex:
                print(ex)
                pass

            if device == torch.device("cuda"):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            del (batch, labels)
            gc.collect()
        if len(train_dataloader) % accum_iter:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if train_predictions:
            log.log_epoch(
                run=run,
                preds=torch.cat(train_predictions, 0),
                target=torch.cat(train_targets, 0),
                epoch=e,
                prefix="train",
            )
            run.log({"train/epoch_loss": train_loss_total / max(train_count, 1), "epoch": e})

        model.eval()
        val_loss_accum = 0.0
        val_train_loss_accum = 0.0
        val_count = 0

        with torch.no_grad():
            groundtruth, predictions = None, None
            for idx, (coords, feats, labels) in enumerate(val_dataloader):
                # Removed mid-loop empty_cache for performance

                batch = ME.SparseTensor(feats, coords, device=device)
                preds = model(batch)

                # Validation loss is pure unweighted CE (NLL); also track smoothed loss
                labels_device = labels.long().to(device)
                val_loss = eval_criterion(preds, labels_device)
                val_train_loss = train_criterion(preds, labels_device)
                val_loss_accum += val_loss.item() * labels_device.numel()
                val_train_loss_accum += val_train_loss.item() * labels_device.numel()
                val_count += labels_device.numel()

                labels = labels.long().to(cpu)
                preds = preds.to(cpu)

                if groundtruth is None:
                    groundtruth = labels
                    predictions = preds
                else:
                    try:
                        groundtruth = torch.cat([groundtruth, labels], 0)
                        predictions = torch.cat([predictions, preds], 0)
                    except Exception as ex:
                        print(f"Concatenation error: {ex}")
                        pass

        # Now these variables are correctly populated
        avg_val_loss = val_loss_accum / max(val_count, 1)
        avg_val_train_loss = val_train_loss_accum / max(val_count, 1)
        scheduler.step()

        val_metrics = log.log_epoch_and_model(
            run=run,
            model=model,
            epoch=e,
            preds=predictions,
            target=groundtruth,
            model_name=cfg["model"],
            update_summary=False,
        )
        run.log(
            {
                "eval/loss": avg_val_loss,
                "eval/train_loss": avg_val_train_loss,
                "epoch": e,
            }
        )
        improved = early_stopper(avg_val_loss, model, epoch=e)
        if improved:
            run.summary.update(
                {
                    **val_metrics,
                    "eval/loss": avg_val_loss,
                    "eval/train_loss": avg_val_train_loss,
                    "best_epochs": early_stopper.best_epoch,
                    "best_validation_loss": avg_val_loss,
                    "best_validation_accuracy": val_metrics["eval/accuracy"],
                    "best_validation_brier_score": val_metrics["eval/brier_score"],
                    "best_validation_mean_rank": val_metrics["eval/mean_rank"],
                }
            )
        if early_stopper.early_stop:
            print("Early stopping triggered. Ending training.")
            break

    # evaluate on test set
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()
    test_loss_accum = 0.0
    test_count = 0
    with torch.no_grad():
        groundtruth, predictions = None, None
        for idx, (coords, feats, labels) in enumerate(test_dataloader):
            torch.cuda.empty_cache()

            batch = ME.SparseTensor(feats, coords, device=device)
            preds = model(batch)
            labels_device = labels.long().to(device)
            test_loss = eval_criterion(preds, labels_device)
            test_loss_accum += test_loss.item() * labels_device.numel()
            test_count += labels_device.numel()

            labels = labels.long().to(cpu)
            preds = preds.to(cpu)

            if groundtruth is None:
                groundtruth = labels
                predictions = preds
            else:
                try:
                    groundtruth = torch.cat([groundtruth, labels], 0)
                    predictions = torch.cat([predictions, preds], 0)
                except Exception as ex:
                    print(ex)
                    pass
    avg_test_loss = test_loss_accum / max(test_count, 1)
    test_metrics = log.log_epoch(run=run, preds=predictions, target=groundtruth, epoch=-1, prefix="test")
    run.log({"test/loss": avg_test_loss})
    run.summary.update(
        {
            "test_loss": avg_test_loss,
            "test_accuracy": test_metrics["test/accuracy"],
            "test_brier_score": test_metrics["test/brier_score"],
            "test_mean_rank": test_metrics["test/mean_rank"],
        }
    )

    run.finish()
