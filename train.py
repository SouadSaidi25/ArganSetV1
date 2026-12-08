

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import config
from dataset import build_dataloaders, load_split_dataframes
from models import MODEL_NAMES, get_model
from utils.engine import training_loop
from utils.losses import get_loss
from utils.seed import set_seed
from utils.transforms import calculate_tiff_statistics
from utils.visualization import plot_statistics


def default_run_name(model: str, loss: str, seed: int, pretrained: bool = False, aspp: bool = False) -> str:
    return f"{model}_{loss}" + ("_pre" if pretrained else "") + ("_aspp" if aspp else "") + \
        ("" if seed == 42 else f"_s{seed}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an ArganSet segmentation model.")
    parser.add_argument("--model", choices=MODEL_NAMES, default="unet")
    parser.add_argument("--loss", choices=["dice", "dice_bce", "dice_focal"], default="dice")
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--pretrained", action="store_true",
                        help="ImageNet initialisation (swin_unet and segformer only; needs internet).")
    parser.add_argument("--aspp-rates", type=int, nargs=3, default=None,
                        help="DeepLabV3+ only: ASPP dilation rates (default 6 12 18, as in the paper).")

    parser.add_argument("--data-dir", type=str, default=config.DEFAULT_DATA_DIR)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--in-channels", type=int, default=config.IN_CHANNELS)
    parser.add_argument("--num-classes", type=int, default=config.NUM_CLASSES)

    parser.add_argument("--epochs", type=int, default=None,
        help="Default: config.EPOCHS[model] = 200 for every model. "
             "Setting a different value changes the training budget.",)
    parser.add_argument("--transpose-p", type=float, default=None, help="Default: config.TRANSPOSE_P (0.2 or 0.3).")
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)

    parser.add_argument("--use-scheduler", action="store_true", help="ReduceLROnPlateau (not used in the paper).")
    parser.add_argument("--scheduler-patience", type=int, default=5)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--early-stopping-patience", type=int, default=None, help="Not used in the paper.")

    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--plot-dir", type=str, default="plots")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--device", type=str, default=config.DEVICE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.pretrained and args.model not in ("swin_unet", "segformer"):
        raise SystemExit("--pretrained is available for swin_unet and segformer only.")
    if args.aspp_rates and args.model != "deeplabv3plus":
        raise SystemExit("--aspp-rates is for deeplabv3plus only.")
    epochs = args.epochs or config.EPOCHS[args.model]
    transpose_p = args.transpose_p if args.transpose_p is not None else config.TRANSPOSE_P.get(args.model, 0.2)
    run_name = args.run_name or default_run_name(args.model, args.loss, args.seed, args.pretrained,
                                                 args.aspp_rates is not None)

     # Record the settings actually used for this run
    print(
        f"Run {run_name}: model={args.model}, loss={args.loss}, epochs={epochs}, "
        f"seed={args.seed}, lr={args.lr}, weight_decay={args.weight_decay}, "
        f"batch_size={args.train_batch_size}, transpose_p={transpose_p}, "
        f"pretrained={args.pretrained}"
    )
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    print(f"Device: {args.device} | run: {run_name} | epochs: {epochs} | transpose p: {transpose_p}")

    # Data
    train_df, val_df, test_df = load_split_dataframes(args.data_dir)
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    mean, std = calculate_tiff_statistics(df=train_df, band_config=config.BAND_CONFIG)
    print(f"Training-set mean: {mean}  std: {std}")
    with open(checkpoint_dir / f"{run_name}_norm_stats.json", "w") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist(), "band_config": config.BAND_CONFIG,
                   "model": args.model, "loss": args.loss, "seed": args.seed, "pretrained": args.pretrained,
                   "aspp_rates": args.aspp_rates}, f, indent=2)
    train_dl, val_dl, _ = build_dataloaders(
        train_df, val_df, test_df, band_config=config.BAND_CONFIG, mean=mean, std=std,
        train_batch_size=args.train_batch_size, eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers, transpose_p=transpose_p, seed=args.seed,
    )

    # Model
    extra = {"aspp_rates": tuple(args.aspp_rates)} if args.aspp_rates else {}
    model = get_model(args.model, in_channels=args.in_channels, num_classes=args.num_classes,
                      image_size=args.image_size, **extra)
    if args.pretrained:
        from models.pretrained import load_imagenet_segformer, load_imagenet_swin
        roles = ["R", "G", "B", "NIR"]
        (load_imagenet_swin if args.model == "swin_unet" else load_imagenet_segformer)(model, roles)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_kwargs = {"alpha": args.focal_alpha, "gamma": args.focal_gamma} if args.loss == "dice_focal" else {}
    loss_fn = get_loss(args.loss, **loss_kwargs)

    history = training_loop(
        n_epochs=epochs, optimizer=optimizer, model=model, loss_fn=loss_fn,
        train_dataloader=train_dl, validation_dataloader=val_dl, model_name=run_name,
        checkpoint_dir=checkpoint_dir, device=args.device, use_scheduler=args.use_scheduler,
        scheduler_patience=args.scheduler_patience, scheduler_factor=args.scheduler_factor,
        min_lr=args.min_lr, early_stopping_patience=args.early_stopping_patience,
    )
    with open(checkpoint_dir / f"{run_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    plot_statistics(
        save_dir=Path(args.plot_dir) / run_name,
        loss_statistic=[history["train_loss_scores"], history["val_loss_scores"]],
        iou_statistic=[history["train_iou_scores"], history["val_iou_scores"]],
        f1_score_statistic=[history["train_f1_scores"], history["val_f1_scores"]],
        accuracy_statistic=[history["train_accuracy_scores"], history["val_accuracy_scores"]],
        recall_statistic=[history["train_recall_scores"], history["val_recall_scores"]],
        precision_statistic=[history["train_precision_scores"], history["val_precision_scores"]],
    )
    print(f"Done. Evaluate with: python evaluate.py --model {args.model} --loss {args.loss} --run-name {run_name}")


if __name__ == "__main__":
    main()
