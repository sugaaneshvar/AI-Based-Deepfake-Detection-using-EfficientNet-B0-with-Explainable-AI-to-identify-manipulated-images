import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import DeepfakeFrameDataset, DeepfakeSequenceDataset
from models.deepfake_model import build_model
from utils.config import load_config, resolve_device
from utils.metrics import compute_binary_metrics, save_confusion_matrix, save_metrics
from utils.robustness import apply_blur, apply_jpeg_compression, apply_noise


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--output", default="outputs/eval_metrics.json")
    parser.add_argument("--robustness", action="store_true", help="Evaluate blur, JPEG compression, and noise on frame manifests.")
    return parser.parse_args()


class PerturbedFrameDataset(DeepfakeFrameDataset):
    def __init__(self, manifest: str, image_size: int, perturbation: str, cfg: dict):
        super().__init__(manifest, image_size=image_size, train=False)
        self.perturbation = perturbation
        self.cfg = cfg

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        image = Image.open(row["path"]).convert("RGB")
        if self.perturbation == "blur":
            image = apply_blur(image)
        elif self.perturbation == "jpeg":
            image = apply_jpeg_compression(image, quality=self.cfg["evaluation"]["robustness"]["jpeg_quality"])
        elif self.perturbation == "noise":
            image = apply_noise(image, std=self.cfg["evaluation"]["robustness"]["noise_std"])
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return {
            "image": self.transform(image),
            "label": label,
            "path": row["path"],
            "video_id": row.get("video_id", Path(row["path"]).stem),
            "frame_idx": int(row.get("frame_idx", idx)),
        }


def make_dataset(cfg, manifest):
    dataset_cls = DeepfakeSequenceDataset if cfg["model"]["use_temporal"] else DeepfakeFrameDataset
    kwargs = {"manifest": manifest, "image_size": cfg["data"]["image_size"], "train": False}
    if dataset_cls is DeepfakeSequenceDataset:
        kwargs["sequence_length"] = cfg["data"]["sequence_length"]
    return dataset_cls(**kwargs)


def evaluate_model(model, loader, device, threshold):
    model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for batch in tqdm(loader, leave=False):
            images = batch["image"].to(device)
            labels = batch["label"].to(device).view(-1)
            logits = model(images).view(-1)
            y_true.extend(labels.cpu().numpy().astype(int).tolist())
            y_prob.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return compute_binary_metrics(y_true, y_prob, threshold=threshold)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = resolve_device(cfg["project"]["device"])
    manifest = args.manifest or cfg["data"]["test_manifest"]
    dataset = make_dataset(cfg, manifest)
    loader = DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=cfg["training"]["num_workers"])
    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)

    metrics = evaluate_model(model, loader, device, cfg["evaluation"]["threshold"])
    if args.robustness and not cfg["model"]["use_temporal"]:
        metrics["robustness"] = {}
        for perturbation in ("blur", "jpeg", "noise"):
            perturbed = PerturbedFrameDataset(manifest, cfg["data"]["image_size"], perturbation, cfg)
            perturbed_loader = DataLoader(
                perturbed,
                batch_size=cfg["training"]["batch_size"],
                shuffle=False,
                num_workers=cfg["training"]["num_workers"],
            )
            metrics["robustness"][perturbation] = evaluate_model(model, perturbed_loader, device, cfg["evaluation"]["threshold"])
    elif args.robustness:
        metrics["robustness_note"] = "Robustness perturbation mode is implemented for frame-level evaluation. Set model.use_temporal=false for this run."
    save_metrics(metrics, args.output)
    save_confusion_matrix(metrics["confusion_matrix"], str(Path(args.output).with_suffix(".png")))
    print(metrics)


if __name__ == "__main__":
    main()
