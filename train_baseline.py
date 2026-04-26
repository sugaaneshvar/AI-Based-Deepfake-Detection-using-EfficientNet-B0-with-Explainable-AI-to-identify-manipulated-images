from pathlib import Path

import torch

from models.baseline import BaselineCNN
from train import make_loader, parse_args, run_epoch
from utils.config import ensure_dir, load_config, resolve_device
from utils.losses import FocalBCELoss
from utils.metrics import save_metrics
from utils.seed import seed_everything


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg["model"]["use_temporal"] = False
    seed_everything(cfg["project"]["seed"])
    device = resolve_device(cfg["project"]["device"])
    ensure_dir(cfg["training"]["checkpoint_dir"])

    train_loader = make_loader(cfg["data"]["train_manifest"], cfg, train=True)
    val_loader = make_loader(cfg["data"]["val_manifest"], cfg, train=False)
    model = BaselineCNN(dropout=cfg["model"]["dropout"]).to(device)
    criterion = FocalBCELoss(gamma=cfg["training"]["focal_gamma"], label_smoothing=cfg["training"]["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])

    best_f1 = -1.0
    history = []
    best_path = Path(cfg["training"]["checkpoint_dir"]) / "baseline_cnn.pt"
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, cfg, train=True)
        val_metrics = run_epoch(model, val_loader, criterion, optimizer, device, cfg, train=False)
        scheduler.step()
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(row)
        print(row)
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            torch.save({"model": model.state_dict(), "config": cfg, "best_f1": best_f1, "model_name": "baseline_cnn"}, best_path)

    save_metrics({"history": history, "best_f1": best_f1}, str(Path(cfg["training"]["checkpoint_dir"]) / "baseline_history.json"))


if __name__ == "__main__":
    main()
