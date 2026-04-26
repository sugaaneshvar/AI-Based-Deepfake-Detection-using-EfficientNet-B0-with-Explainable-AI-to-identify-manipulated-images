import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import DeepfakeFrameDataset, DeepfakeSequenceDataset
from evaluate import evaluate_model
from models.deepfake_model import build_model
from utils.config import ensure_dir, load_config, resolve_device
from utils.metrics import save_metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--manifests",
        nargs="+",
        required=True,
        help="Named manifests in the form DatasetName=path/to/manifest.csv",
    )
    parser.add_argument("--output", default="outputs/cross_dataset_metrics.json")
    return parser.parse_args()


def build_loader(cfg, manifest):
    dataset_cls = DeepfakeSequenceDataset if cfg["model"]["use_temporal"] else DeepfakeFrameDataset
    kwargs = {"manifest": manifest, "image_size": cfg["data"]["image_size"], "train": False}
    if dataset_cls is DeepfakeSequenceDataset:
        kwargs["sequence_length"] = cfg["data"]["sequence_length"]
    dataset = dataset_cls(**kwargs)
    return DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=cfg["training"]["num_workers"])


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = resolve_device(cfg["project"]["device"])
    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)

    results = {}
    for item in args.manifests:
        if "=" not in item:
            raise ValueError(f"Manifest entry must be DatasetName=path.csv, got: {item}")
        name, manifest = item.split("=", 1)
        loader = build_loader(cfg, manifest)
        results[name] = evaluate_model(model, loader, device, cfg["evaluation"]["threshold"])
        print(name, results[name])

    ensure_dir(Path(args.output).parent)
    save_metrics(results, args.output)


if __name__ == "__main__":
    main()
