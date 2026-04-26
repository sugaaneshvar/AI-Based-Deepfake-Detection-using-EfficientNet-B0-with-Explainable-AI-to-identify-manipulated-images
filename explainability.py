import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from data.dataset import IMAGENET_MEAN, IMAGENET_STD, build_transform
from inference import load_detector
from utils.config import ensure_dir, load_config, resolve_device
from utils.face import FaceProcessor


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", default="outputs/explanations")
    return parser.parse_args()


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer = self.model.spatial.features[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inputs, output):
        self.activations = output

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, x):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        score = torch.sigmoid(logits).mean()
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1).relu()
        cam = torch.nn.functional.interpolate(cam.unsqueeze(1), size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, float(score.detach().cpu().item())


def denormalize(tensor):
    arr = tensor.detach().cpu().permute(1, 2, 0).numpy()
    arr = arr * np.asarray(IMAGENET_STD) + np.asarray(IMAGENET_MEAN)
    return np.clip(arr, 0, 1)


def save_explanation(face_tensor, cam, prob_real, output_path):
    image = denormalize(face_tensor)
    heat = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = np.clip(0.55 * image + 0.45 * heat, 0, 1)
    label = "REAL" if prob_real >= 0.5 else "FAKE"

    plt.figure(figsize=(10, 3.2))
    for idx, (title, content) in enumerate(
        [("Face crop", image), ("Grad-CAM attention", cam), (f"Overlay: {label} ({prob_real:.3f})", overlay)],
        start=1,
    ):
        plt.subplot(1, 3, idx)
        plt.imshow(content, cmap="jet" if idx == 2 else None)
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_frequency_map(face_tensor, output_path):
    image = denormalize(face_tensor)
    gray = cv2.cvtColor(np.uint8(image * 255), cv2.COLOR_RGB2GRAY)
    freq = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(freq))
    mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    plt.figure(figsize=(4, 4))
    plt.imshow(mag, cmap="magma")
    plt.title("Frequency-domain artifact map")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = resolve_device(cfg["project"]["device"])
    ensure_dir(args.output_dir)

    model = load_detector(cfg, args.checkpoint, device)
    cam_engine = GradCAM(model)
    transform = build_transform(cfg["data"]["image_size"], train=False)
    face_processor = FaceProcessor(cfg["data"]["face_detector"], cfg["data"]["face_margin"], cfg["data"]["image_size"])

    image = Image.open(args.input).convert("RGB")
    crop = face_processor.crop_largest_face(image)
    x = transform(crop.image).unsqueeze(0).to(device)
    cam, prob_real = cam_engine.generate(x)

    stem = Path(args.input).stem
    save_explanation(x[0], cam, prob_real, Path(args.output_dir) / f"{stem}_gradcam.png")
    save_frequency_map(x[0], Path(args.output_dir) / f"{stem}_frequency.png")
    print(
        {
            "label": "REAL" if prob_real >= 0.5 else "FAKE",
            "prob_real": prob_real,
            "prob_fake": 1 - prob_real,
            "face_found": crop.found,
            "gradcam": str(Path(args.output_dir) / f"{stem}_gradcam.png"),
            "frequency_map": str(Path(args.output_dir) / f"{stem}_frequency.png"),
        }
    )


if __name__ == "__main__":
    main()
