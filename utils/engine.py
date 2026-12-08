"""Training and evaluation loops used for the results in the paper.

- Training: fixed number of epochs, constant learning rate (optionally ReduceLROnPlateau and
  early stopping). After every epoch the Tree IoU is computed on the validation set, pooled over
  all validation pixels, and the best checkpoint is saved.
- Evaluation: tree and background IoU / F1 / precision / recall pooled over all test pixels,
  mIoU (mean of tree and background IoU), per-image Tree IoU and F1, and inference time per patch.
- The per-image results are saved to ``{out_prefix}_per_image.csv``. These files are the input of the
  paired spatial block bootstrap in ``notebooks/arganset-analysis.ipynb`` (section 6), which produces
  the significance tests of the paper (Tables 4 and A2).
- Training settings used in the paper: 200 epochs, AdamW (lr 1e-4, weight decay 0.01), batch size 32,
  no scheduler, no early stopping, seeds 42, 1 and 2.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from utils.metrics import SegmentationMetrics, iou_score

TrainingHistory = Dict[str, List[float]]


def _train_epoch(model, dataloader, loss_fn, metrics, optimizer, device):
    model.train()
    epoch_loss, epoch_iou, n = 0.0, 0.0, 0
    for images, masks in dataloader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, masks)
        loss.backward()
        optimizer.step()
        metrics.update(outputs, masks)
        epoch_iou += iou_score(outputs, masks).item()   # batch IoU, only to monitor training
        epoch_loss += loss.item()
        n += 1
    return epoch_loss / n, epoch_iou / n


@torch.no_grad()
def _val_epoch(model, dataloader, loss_fn, metrics, device, threshold=0.5):
    """Validation loss and Tree IoU pooled over all validation pixels."""
    model.eval()
    val_loss, n, inter, union = 0.0, 0, 0, 0
    for images, masks in dataloader:
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        val_loss += loss_fn(outputs, masks).item()
        n += 1
        metrics.update(outputs, masks)
        p, g = torch.sigmoid(outputs) > threshold, masks > 0.5
        inter += (p & g).sum().item()
        union += (p | g).sum().item()
    return val_loss / n, inter / max(union, 1)


def training_loop(
    n_epochs: int,
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    loss_fn: nn.Module,
    train_dataloader: DataLoader,
    validation_dataloader: DataLoader,
    model_name: str = "best_model",
    checkpoint_dir: Union[str, Path] = "checkpoints",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    use_scheduler: bool = False,
    scheduler_patience: int = 5,
    scheduler_factor: float = 0.5,
    min_lr: float = 1e-6,
    early_stopping_patience: Optional[int] = None,
) -> TrainingHistory:
    """Train ``model`` and save the checkpoint with the best pooled validation Tree IoU.

    The paper uses the defaults: fixed epochs, constant learning rate, no early stopping.
    The checkpoint is saved to ``{checkpoint_dir}/{model_name}.pth``.
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    scheduler = (ReduceLROnPlateau(optimizer, mode="max", patience=scheduler_patience,
                                   factor=scheduler_factor, min_lr=min_lr) if use_scheduler else None)

    train_metrics, val_metrics = SegmentationMetrics(device=device), SegmentationMetrics(device=device)
    history: TrainingHistory = {f"{s}_{k}_scores": [] for s in ("train", "val")
                                for k in ("loss", "iou", "f1", "accuracy", "recall", "precision")}
    model.to(device)
    best_iou, epochs_no_improve = -1.0, 0

    for epoch in range(n_epochs):
        train_metrics.reset()
        loss_t, iou_t = _train_epoch(model, train_dataloader, loss_fn, train_metrics, optimizer, device)
        st = train_metrics.compute()
        val_metrics.reset()
        loss_v, iou_v = _val_epoch(model, validation_dataloader, loss_fn, val_metrics, device)
        sv = val_metrics.compute()

        for split, loss, iou, sc in (("train", loss_t, iou_t, st), ("val", loss_v, iou_v, sv)):
            history[f"{split}_loss_scores"].append(loss)
            history[f"{split}_iou_scores"].append(iou)
            for k in ("f1", "accuracy", "recall", "precision"):
                history[f"{split}_{k}_scores"].append(float(sc[k]))

        msg = f"Epoch {epoch + 1}/{n_epochs}  Train loss {loss_t:.4f}  Val loss {loss_v:.4f}  Val IoU {iou_v:.4f}"
        if scheduler is not None:
            scheduler.step(iou_v)
            msg += f"  LR {optimizer.param_groups[0]['lr']:.1e}"
        if iou_v > best_iou:
            best_iou, epochs_no_improve = iou_v, 0
            torch.save(model.state_dict(), checkpoint_dir / f"{model_name}.pth")
            msg += "  <- best, saved"
        else:
            epochs_no_improve += 1
        print(msg)

        if early_stopping_patience is not None and epochs_no_improve >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    print(f"Best validation Tree IoU: {best_iou:.4f}  ({checkpoint_dir / f'{model_name}.pth'})")
    return history


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


@torch.no_grad()
def eval_model(
    model: nn.Module,
    loss_fn: nn.Module,
    test_dataloader: DataLoader,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    threshold: float = 0.5,
    out_prefix: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate ``model`` (load the best checkpoint first) on the test set.

    Returns pooled tree / background / macro metrics, per-image Tree IoU and F1 (patches with no
    tree pixels in either reference or prediction are excluded), a descriptive i.i.d. bootstrap
    interval for each per-image mean (not used in the paper), and inference time per patch
    (forward pass only, after a GPU warm-up).
    If ``out_prefix`` is given, saves ``{out_prefix}_per_image.csv`` and
    ``{out_prefix}_pred.npz`` (bit-packed binary predictions, used by the analysis notebook).
    """
    assert not isinstance(test_dataloader.sampler, torch.utils.data.RandomSampler), \
        "test_dataloader must use shuffle=False so that patch names match the per-image results"
    model.eval()
    model.to(device)
    tp = fp = fn = tn = 0
    loss_sum, n_batches = 0.0, 0
    img_iou, img_f1, preds = [], [], []
    infer_time, n_imgs = 0.0, 0

    warm = next(iter(test_dataloader))[0].to(device)
    for _ in range(3):
        model(warm)
    for images, masks in test_dataloader:
        images, masks = images.to(device), masks.to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs = model(images)
        if device == "cuda":
            torch.cuda.synchronize()
        infer_time += time.perf_counter() - t0
        n_imgs += images.shape[0]
        loss_sum += loss_fn(outputs, masks).item()
        n_batches += 1

        p, g = torch.sigmoid(outputs) > threshold, masks > 0.5
        preds.append(p[:, 0].cpu().numpy())
        tp_i = (p & g).flatten(1).sum(1).double()
        fp_i = (p & ~g).flatten(1).sum(1).double()
        fn_i = (~p & g).flatten(1).sum(1).double()
        tn_i = (~p & ~g).flatten(1).sum(1).double()
        tp += tp_i.sum().item(); fp += fp_i.sum().item(); fn += fn_i.sum().item(); tn += tn_i.sum().item()
        for a, b, c in zip(tp_i.tolist(), fp_i.tolist(), fn_i.tolist()):
            if a + b + c == 0:
                img_iou.append(np.nan); img_f1.append(np.nan)
            else:
                img_iou.append(a / (a + b + c)); img_f1.append(2 * a / (2 * a + b + c))

    r: Dict[str, float] = {}
    for cls, (TP, FP, FN) in {"tree": (tp, fp, fn), "bg": (tn, fn, fp)}.items():
        r[f"{cls}_iou"] = _ratio(TP, TP + FP + FN)
        r[f"{cls}_f1"] = _ratio(2 * TP, 2 * TP + FP + FN)
        r[f"{cls}_precision"] = _ratio(TP, TP + FP)
        r[f"{cls}_recall"] = _ratio(TP, TP + FN)
    for k in ("iou", "f1", "precision", "recall"):
        r[f"global_{k}"] = (r[f"tree_{k}"] + r[f"bg_{k}"]) / 2      # macro average; global_iou = mIoU
    r["accuracy"] = _ratio(tp + tn, tp + tn + fp + fn)
    r["ms_per_patch"] = 1000 * infer_time / max(n_imgs, 1)
    r["loss"] = loss_sum / n_batches

    # Mean per-image scores. The interval below comes from an i.i.d. bootstrap over individual
    # patches for this model alone. It is descriptive only and is NOT used in the paper: the paper's
    # paired tests use a spatial block bootstrap on per-image differences between two models
    # (notebooks/arganset-analysis.ipynb, section 6).
    rng = np.random.default_rng(0)
    for name, v in (("img_tree_iou", np.array(img_iou)), ("img_tree_f1", np.array(img_f1))):
        v = v[~np.isnan(v)]
        r[name] = float(v.mean()) if len(v) else float("nan")
        if len(v):
            boots = rng.choice(v, (10000, len(v))).mean(1)
            r[name + "_iid_ci_low"] = float(np.percentile(boots, 2.5))
            r[name + "_iid_ci_high"] = float(np.percentile(boots, 97.5))
    r["n_images_scored"] = int((~np.isnan(np.array(img_iou))).sum())

    if out_prefix is not None:
        ds = test_dataloader.dataset
        names = (ds.df["image_path"].map(os.path.basename).tolist() if hasattr(ds, "df")
                 else list(range(len(img_iou))))
        pd.DataFrame({"patch": names, "tree_iou": img_iou, "tree_f1": img_f1}).to_csv(
            f"{out_prefix}_per_image.csv", index=False)
        np.savez_compressed(f"{out_prefix}_pred.npz", pred=np.packbits(np.concatenate(preds), axis=-1),
                            names=np.array(names))
    return r
