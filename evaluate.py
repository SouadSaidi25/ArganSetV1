"""Evaluate a trained checkpoint on the ArganSet test set (metrics as in the paper).

    python evaluate.py --model unet --loss dice
    python evaluate.py --model swin_unet --loss dice_focal --run-name swin_unet_dice_focal_pre
    python evaluate.py --model unet --loss dice --visualize

Reports tree / background IoU, F1, precision and recall pooled over all test pixels, mIoU,
per-image Tree IoU and F1 with 95% bootstrap CIs, and inference time per patch. Results are
appended to ``{checkpoint_dir}/all_runs.csv``; per-image scores and binary predictions are saved
for ``notebooks/arganset-analysis.ipynb``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
from dataset import ArganiaDataSet, load_split_dataframes
from models import MODEL_NAMES, get_model
from utils.engine import eval_model
from utils.losses import get_loss
from utils.transforms import normalize_image
from utils.visualization import visualize_random_preds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an ArganSet segmentation model.")
    parser.add_argument("--model", choices=MODEL_NAMES, default="unet")
    parser.add_argument("--loss", choices=["dice", "dice_bce", "dice_focal"], default="dice")
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--focal-gamma", type=float, default=2.0)

    parser.add_argument("--data-dir", type=str, default=config.DEFAULT_DATA_DIR)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--in-channels", type=int, default=config.IN_CHANNELS)
    parser.add_argument("--num-classes", type=int, default=config.NUM_CLASSES)

    parser.add_argument("--run-name", type=str, default=None, help="Default: '{model}_{loss}'.")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--norm-stats", type=str, default=None)

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default=config.DEVICE)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--num-vis-samples", type=int, default=5)
    parser.add_argument("--vis-seed", type=int, default=30)
    parser.add_argument("--plot-dir", type=str, default="plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run_name or f"{args.model}_{args.loss}"
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else ckpt_dir / f"{run_name}.pth"
    stats_path = Path(args.norm_stats) if args.norm_stats else ckpt_dir / f"{run_name}_norm_stats.json"
    print(f"Device: {args.device} | run: {run_name} | checkpoint: {ckpt_path}")

    with open(stats_path) as f:
        stats = json.load(f)
    normalize = normalize_image(mean=stats["mean"], std=stats["std"])
    _, _, test_df = load_split_dataframes(args.data_dir)
    test_dl = DataLoader(ArganiaDataSet(df=test_df, band_config=stats["band_config"], normalize=normalize),
                         batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    extra = {"aspp_rates": tuple(stats["aspp_rates"])} if stats.get("aspp_rates") else {}
    model = get_model(args.model, in_channels=args.in_channels, num_classes=args.num_classes,
                      image_size=args.image_size, **extra)
    model.load_state_dict(torch.load(ckpt_path, map_location=args.device))

    loss_kwargs = {"alpha": args.focal_alpha, "gamma": args.focal_gamma} if args.loss == "dice_focal" else {}
    r = eval_model(model, get_loss(args.loss, **loss_kwargs), test_dl, device=args.device,
                   out_prefix=str(ckpt_dir / run_name))

    pct = lambda k: 100 * r[k]
    print(f"Test patches: {len(test_df)}")
    print(f"Tree  : IoU {pct('tree_iou'):.1f}  F1 {pct('tree_f1'):.1f}  "
          f"P {pct('tree_precision'):.1f}  R {pct('tree_recall'):.1f}")
    print(f"BG    : IoU {pct('bg_iou'):.1f}  F1 {pct('bg_f1'):.1f}")
    print(f"mIoU {pct('global_iou'):.1f}  |  per-image Tree IoU {pct('img_tree_iou'):.1f} "
          f"[{pct('img_tree_iou_ci_low'):.1f}, {pct('img_tree_iou_ci_high'):.1f}] (n = {r['n_images_scored']})")
    print(f"Inference: {r['ms_per_patch']:.1f} ms/patch")

    row = {"run": run_name, "model": args.model, "loss": args.loss, "seed": stats.get("seed"), **r}
    out = ckpt_dir / "all_runs.csv"
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
    print(f"Appended to {out}")

    if args.visualize:
        save_path = Path(args.plot_dir) / run_name / "predictions.png"
        visualize_random_preds(n_samples=args.num_vis_samples, df=test_df, model=model,
                               normalize=normalize, seed=args.vis_seed, save_path=save_path)
        print(f"Saved prediction figure to {save_path}")


if __name__ == "__main__":
    main()
