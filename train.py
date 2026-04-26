import argparse
import csv
import json
import math
import random
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from data.dataset import DeepfakeFrameDataset, DeepfakeSequenceDataset
from models.deepfake_model import build_model
from utils.config import ensure_dir, load_config, resolve_device
from utils.losses import FocalBCELoss, mixup_batch, mixup_loss
from utils.metrics import compute_binary_metrics, save_confusion_matrix, save_metrics
from utils.seed import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Research-grade training script for hybrid deepfake detection.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--train_manifest", default=None, help="Override config train manifest.")
    parser.add_argument("--val_manifest", default=None, help="Override config val manifest.")
    parser.add_argument("--resume", default=None, help="Resume from a checkpoint path.")
    parser.add_argument("--experiment_name", default=None, help="Optional experiment subfolder name.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation split ratio when train and val manifests are identical.")
    parser.add_argument("--grad_accum_steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Use only the first N training samples for quick smoke runs.")
    parser.add_argument("--max_val_samples", type=int, default=None, help="Use only the first N validation samples for quick smoke runs.")
    parser.add_argument("--balanced_sampling", action="store_true", help="Use weighted random sampling for the training set.")
    parser.add_argument("--disable_amp", action="store_true", help="Disable mixed precision even when CUDA is available.")
    parser.add_argument("--save_every", type=int, default=1, help="Save latest checkpoint every N epochs.")
    return parser.parse_args()


def get_training_cfg(cfg: dict, args) -> dict:
    training_cfg = deepcopy(cfg["training"])
    training_cfg.setdefault("grad_clip_norm", 5.0)
    training_cfg.setdefault("balanced_sampling", False)
    training_cfg.setdefault("accumulation_steps", 1)
    training_cfg.setdefault("save_every", 1)
    training_cfg["epochs"] = args.epochs if args.epochs is not None else training_cfg["epochs"]
    training_cfg["batch_size"] = args.batch_size if args.batch_size is not None else training_cfg["batch_size"]
    training_cfg["lr"] = args.lr if args.lr is not None else training_cfg["lr"]
    training_cfg["accumulation_steps"] = max(1, args.grad_accum_steps)
    training_cfg["balanced_sampling"] = bool(args.balanced_sampling or training_cfg["balanced_sampling"])
    training_cfg["save_every"] = max(1, args.save_every)
    return training_cfg


def make_experiment_dir(base_dir: str, experiment_name: str | None) -> Path:
    ensure_dir(base_dir)
    name = experiment_name or time.strftime("exp_%Y%m%d_%H%M%S")
    exp_dir = Path(base_dir) / name
    ensure_dir(exp_dir)
    return exp_dir


def read_manifest_rows(manifest_path: str) -> list[dict]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Manifest is empty: {manifest_path}")
    return rows


def write_manifest(rows: list[dict], path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(rows: list[dict], name: str) -> dict:
    labels = [int(float(row["label"])) for row in rows]
    counts = Counter(labels)
    summary = {
        "name": name,
        "rows": len(rows),
        "class_counts": dict(sorted(counts.items())),
        "real": counts.get(1, 0),
        "fake": counts.get(0, 0),
        "videos": len({row.get("video_id", row["path"]) for row in rows}),
    }
    return summary


def print_summary(summary: dict) -> None:
    print(
        f"{summary['name']}: rows={summary['rows']} videos={summary['videos']} "
        f"real={summary['real']} fake={summary['fake']}"
    )


def validate_class_coverage(rows: list[dict], split_name: str) -> None:
    labels = {int(float(row["label"])) for row in rows}
    if labels == {0, 1}:
        return
    if labels == {1}:
        raise ValueError(
            f"{split_name} contains only REAL samples. Add fake images and regenerate the manifest before training."
        )
    if labels == {0}:
        raise ValueError(
            f"{split_name} contains only FAKE samples. Add real images and regenerate the manifest before training."
        )
    raise ValueError(f"{split_name} has unexpected labels: {sorted(labels)}")


def stratified_split(rows: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    by_label: dict[int, list[dict]] = {}
    for row in rows:
        label = int(float(row["label"]))
        by_label.setdefault(label, []).append(row)
    rng = random.Random(seed)
    train_rows, val_rows = [], []
    for label, label_rows in by_label.items():
        rng.shuffle(label_rows)
        split_idx = max(1, int(len(label_rows) * val_ratio))
        if len(label_rows) - split_idx < 1:
            split_idx = max(1, len(label_rows) - 1)
        val_rows.extend(label_rows[:split_idx])
        train_rows.extend(label_rows[split_idx:])
        if not train_rows or not val_rows:
            continue
    if not train_rows or not val_rows:
        raise ValueError("Could not create train/val split. You need at least two samples per class.")
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def resolve_manifest_paths(cfg: dict, args, exp_dir: Path) -> tuple[str, str, dict]:
    train_manifest = args.train_manifest or cfg["data"]["train_manifest"]
    val_manifest = args.val_manifest or cfg["data"]["val_manifest"]
    if Path(train_manifest).resolve() != Path(val_manifest).resolve():
        train_rows = read_manifest_rows(train_manifest)
        val_rows = read_manifest_rows(val_manifest)
    else:
        source_rows = read_manifest_rows(train_manifest)
        train_rows, val_rows = stratified_split(source_rows, val_ratio=args.val_ratio, seed=cfg["project"]["seed"])
        train_manifest = str(exp_dir / "derived_train_manifest.csv")
        val_manifest = str(exp_dir / "derived_val_manifest.csv")
        write_manifest(train_rows, Path(train_manifest))
        write_manifest(val_rows, Path(val_manifest))
        print(f"Created derived train/val manifests inside {exp_dir}")

    if args.max_train_samples is not None:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_val_samples is not None:
        val_rows = val_rows[: args.max_val_samples]

    validate_class_coverage(train_rows, "Training split")
    validate_class_coverage(val_rows, "Validation split")

    train_manifest_out = exp_dir / "train_manifest_used.csv"
    val_manifest_out = exp_dir / "val_manifest_used.csv"
    write_manifest(train_rows, train_manifest_out)
    write_manifest(val_rows, val_manifest_out)

    manifest_info = {
        "train_manifest": str(train_manifest_out),
        "val_manifest": str(val_manifest_out),
        "train_summary": summarize_rows(train_rows, "train"),
        "val_summary": summarize_rows(val_rows, "val"),
    }
    return str(train_manifest_out), str(val_manifest_out), manifest_info


def create_dataset(manifest: str, cfg: dict, train: bool):
    dataset_cls = DeepfakeSequenceDataset if cfg["model"]["use_temporal"] else DeepfakeFrameDataset
    kwargs = {"manifest": manifest, "image_size": cfg["data"]["image_size"], "train": train}
    if dataset_cls is DeepfakeSequenceDataset:
        kwargs["sequence_length"] = cfg["data"]["sequence_length"]
    return dataset_cls(**kwargs)


def dataset_labels(dataset) -> list[int]:
    if isinstance(dataset, DeepfakeSequenceDataset):
        return [int(float(rows[0]["label"])) for _, rows in dataset.groups]
    return [int(float(row["label"])) for row in dataset.rows]


def create_loader(dataset, training_cfg: dict, train: bool):
    sampler = None
    shuffle = train
    if train and training_cfg["balanced_sampling"]:
        labels = dataset_labels(dataset)
        counts = Counter(labels)
        weights = [1.0 / counts[label] for label in labels]
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=training_cfg["batch_size"],
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=training_cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )


def create_optimizer(model, training_cfg: dict):
    return torch.optim.AdamW(model.parameters(), lr=training_cfg["lr"], weight_decay=training_cfg["weight_decay"])


def create_scheduler(optimizer, training_cfg: dict):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, training_cfg["epochs"]))


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    cfg,
    train: bool,
    scaler,
    accumulation_steps: int,
    grad_clip_norm: float,
):
    model.train(train)
    losses, y_true, y_prob = [], [], []
    progress = tqdm(loader, leave=False, desc="train" if train else "val")
    optimizer.zero_grad(set_to_none=True)
    use_amp = scaler is not None and scaler.is_enabled()

    for step, batch in enumerate(progress, start=1):
        images = batch["image"].to(device)
        labels = batch["label"].to(device).view(-1, 1)
        metric_labels = labels.detach().clone()
        mix_info = None
        if train:
            images, labels, mix_info = mixup_batch(images, labels, cfg["training"]["mixup_alpha"])

        with torch.set_grad_enabled(train):
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(images)
                loss = mixup_loss(criterion, logits, labels, mix_info)
                scaled_loss = loss / accumulation_steps if train else loss

            if train:
                if use_amp:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                if step % accumulation_steps == 0 or step == len(loader):
                    if use_amp:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                    if use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

        losses.append(loss.item())
        y_true.extend(metric_labels.cpu().view(-1).numpy().round().astype(int).tolist())
        y_prob.extend(torch.sigmoid(logits).detach().cpu().view(-1).numpy().tolist())
        progress.set_postfix(loss=f"{sum(losses) / len(losses):.4f}")

    metrics = compute_binary_metrics(y_true, y_prob, threshold=cfg["evaluation"]["threshold"])
    metrics["loss"] = float(sum(losses) / max(1, len(losses)))
    return metrics


def append_csv_log(csv_path: Path, row: dict) -> None:
    ensure_dir(csv_path.parent)
    fieldnames = list(row.keys())
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def flatten_epoch_row(epoch: int, lr: float, train_metrics: dict, val_metrics: dict, epoch_seconds: float) -> dict:
    row = {"epoch": epoch, "lr": lr, "epoch_seconds": round(epoch_seconds, 3)}
    for prefix, metrics in [("train", train_metrics), ("val", val_metrics)]:
        for key, value in metrics.items():
            if key == "confusion_matrix":
                continue
            row[f"{prefix}_{key}"] = value
    return row


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, best_f1: float, cfg: dict, history: list[dict], exp_dir: Path):
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "best_f1": best_f1,
        "config": cfg,
        "history": history,
        "experiment_dir": str(exp_dir),
    }
    torch.save(payload, path)


def resume_if_requested(resume_path: str | None, model, optimizer, scheduler, device):
    if not resume_path:
        return 1, -1.0, []
    state = torch.load(resume_path, map_location=device)
    model.load_state_dict(state["model"])
    if "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])
    start_epoch = int(state.get("epoch", 0)) + 1
    best_f1 = float(state.get("best_f1", -1.0))
    history = state.get("history", [])
    print(f"Resumed from {resume_path} at epoch {start_epoch}")
    return start_epoch, best_f1, history


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg["training"] = get_training_cfg(cfg, args)
    seed_everything(cfg["project"]["seed"])
    device = resolve_device(cfg["project"]["device"])

    exp_dir = make_experiment_dir(cfg["training"]["checkpoint_dir"], args.experiment_name)
    train_manifest, val_manifest, manifest_info = resolve_manifest_paths(cfg, args, exp_dir)
    cfg["data"]["train_manifest"] = train_manifest
    cfg["data"]["val_manifest"] = val_manifest

    print_summary(manifest_info["train_summary"])
    print_summary(manifest_info["val_summary"])

    config_snapshot = exp_dir / "config_used.json"
    save_metrics(cfg, str(config_snapshot))
    save_metrics(manifest_info, str(exp_dir / "manifest_summary.json"))

    train_dataset = create_dataset(train_manifest, cfg, train=True)
    val_dataset = create_dataset(val_manifest, cfg, train=False)
    train_loader = create_loader(train_dataset, cfg["training"], train=True)
    val_loader = create_loader(val_dataset, cfg["training"], train=False)

    model = build_model(cfg).to(device)
    param_info = count_parameters(model)
    print(f"Model parameters: total={param_info['total']:,} trainable={param_info['trainable']:,}")

    criterion = FocalBCELoss(
        gamma=cfg["training"]["focal_gamma"],
        label_smoothing=cfg["training"]["label_smoothing"],
    )
    optimizer = create_optimizer(model, cfg["training"])
    scheduler = create_scheduler(optimizer, cfg["training"])
    amp_enabled = torch.cuda.is_available() and not args.disable_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    latest_path = exp_dir / "latest_model.pt"
    best_path = exp_dir / "best_model.pt"
    csv_log_path = exp_dir / "history.csv"

    start_epoch, best_f1, history = resume_if_requested(args.resume, model, optimizer, scheduler, device)
    patience = 0

    for epoch in range(start_epoch, cfg["training"]["epochs"] + 1):
        epoch_start = time.time()
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            cfg,
            train=True,
            scaler=scaler,
            accumulation_steps=cfg["training"]["accumulation_steps"],
            grad_clip_norm=cfg["training"]["grad_clip_norm"],
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            device,
            cfg,
            train=False,
            scaler=scaler,
            accumulation_steps=cfg["training"]["accumulation_steps"],
            grad_clip_norm=cfg["training"]["grad_clip_norm"],
        )
        scheduler.step()
        epoch_seconds = time.time() - epoch_start

        epoch_row = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": epoch_seconds,
        }
        history.append(epoch_row)
        print(epoch_row)

        append_csv_log(
            csv_log_path,
            flatten_epoch_row(epoch, optimizer.param_groups[0]["lr"], train_metrics, val_metrics, epoch_seconds),
        )

        if epoch % cfg["training"]["save_every"] == 0:
            save_checkpoint(latest_path, model, optimizer, scheduler, epoch, best_f1, cfg, history, exp_dir)

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            patience = 0
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_f1, cfg, history, exp_dir)
            save_confusion_matrix(val_metrics["confusion_matrix"], str(exp_dir / "best_val_confusion_matrix.png"))
        else:
            patience += 1
            if patience >= cfg["training"]["early_stopping_patience"]:
                print("Early stopping triggered.")
                break

    if history:
        best_epoch = max(history, key=lambda row: row["val"]["f1"])
        summary = {
            "best_f1": best_f1,
            "best_epoch": best_epoch["epoch"],
            "best_val_metrics": best_epoch["val"],
            "experiment_dir": str(exp_dir),
            "parameter_counts": param_info,
            "manifests": manifest_info,
        }
        save_metrics({"history": history, "summary": summary}, str(exp_dir / "training_history.json"))
        save_confusion_matrix(history[-1]["val"]["confusion_matrix"], str(exp_dir / "last_val_confusion_matrix.png"))
        print(f"Finished training. Best F1={best_f1:.4f} at epoch {best_epoch['epoch']}.")
        print(f"Artifacts saved in: {exp_dir}")


if __name__ == "__main__":
    main()
