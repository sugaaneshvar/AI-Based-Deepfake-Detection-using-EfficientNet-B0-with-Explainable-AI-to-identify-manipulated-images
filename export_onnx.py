import argparse
from pathlib import Path

import torch

from inference import load_detector
from utils.config import ensure_dir, load_config, resolve_device


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="outputs/deepfake_detector.onnx")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = resolve_device(cfg["project"]["device"])
    model = load_detector(cfg, args.checkpoint, device)
    model.eval()
    ensure_dir(Path(args.output).parent)
    image_size = cfg["data"]["image_size"]
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    torch.onnx.export(
        model,
        dummy,
        args.output,
        input_names=["face"],
        output_names=["logit"],
        dynamic_axes={"face": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=17,
    )
    print({"onnx_model": args.output})


if __name__ == "__main__":
    main()
