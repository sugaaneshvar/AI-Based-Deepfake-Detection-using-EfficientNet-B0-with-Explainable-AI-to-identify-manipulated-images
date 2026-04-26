# AI-Based Deepfake Detection in Images and Videos Using Face-Focused EfficientNet-B0 with Explainable Analysis

This is a research-grade deepfake detection pipeline with spatial, frequency, artifact, and temporal modeling.

## Key Features

- Face-focused preprocessing with optional MTCNN, eye-landmark alignment, and OpenCV fallback
- Video to face-crop extraction with metadata manifests
- Spatial branch using pretrained EfficientNet-B0
- Frequency branch using FFT magnitude maps
- Artifact branch using residual/high-pass cues
- Attention-based feature fusion
- Optional GRU temporal modeling for videos
- Focal loss, label smoothing, AdamW, cosine schedule, early stopping
- Grad-CAM style visual explanations
- Cross-dataset train/test support through CSV manifests
- Robustness evaluation for blur, compression, and noise

## Manifest Format

Each CSV manifest should contain:

```csv
path,label,video_id,frame_idx,dataset,split
data/processed/ffpp/real/video001_000.png,1,video001,0,FaceForensics++,train
data/processed/ffpp/fake/video002_005.png,0,video002,5,FaceForensics++,train
```

Label convention:

- `real = 1`
- `fake = 0`

## Commands

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare face crops from dataset folders:

```bash
python data/prepare_faces.py --source data/raw/FaceForensics++ --output data/processed/ffpp --manifest data/manifests/faceforensics_train.csv --dataset_name FaceForensics++ --split train
python data/prepare_faces.py --source data/raw/Celeb-DF --output data/processed/celebdf --manifest data/manifests/celebdf_test.csv --dataset_name Celeb-DF --split test
python data/prepare_faces.py --source data/raw/DFDC --output data/processed/dfdc --manifest data/manifests/dfdc_test.csv --dataset_name DFDC --split test
```

Train:

```bash
python train.py --config config.yaml
python train_baseline.py --config config.yaml
```

Evaluate:

```bash
python evaluate.py --config config.yaml --checkpoint checkpoints/best_model.pt
python evaluate.py --config config.yaml --checkpoint checkpoints/best_model.pt --robustness
```

Cross-dataset evaluation:

```bash
python cross_dataset_eval.py --config config.yaml --checkpoint checkpoints/best_model.pt --manifests CelebDF=data/manifests/celebdf_test.csv DFDC=data/manifests/dfdc_test.csv
```

Inference:

```bash
python inference.py --config config.yaml --input sample.jpg --checkpoint checkpoints/best_model.pt
python inference.py --config config.yaml --input sample.mp4 --checkpoint checkpoints/best_model.pt
```

Explain:

```bash
python explainability.py --config config.yaml --input sample.jpg --checkpoint checkpoints/best_model.pt
```

Webcam:

```bash
python webcam.py --config config.yaml --checkpoint checkpoints/best_model.pt
```

Streamlit:

```bash
streamlit run streamlit_app.py
```

Export image inference model to ONNX:

```bash
python export_onnx.py --config config.yaml --checkpoint checkpoints/best_model.pt --output outputs/deepfake_detector.onnx
```

## Project Structure

```text
deepfake_project/
  data/
    dataset.py
    prepare_faces.py
  models/
    branches.py
    deepfake_model.py
  utils/
    config.py
    face.py
    losses.py
    metrics.py
    robustness.py
    video.py
  train.py
  evaluate.py
  cross_dataset_eval.py
  inference.py
  explainability.py
  webcam.py
  streamlit_app.py
  export_onnx.py
  config.yaml
  requirements.txt
```

## Dataset Folder Convention

Each raw dataset folder should contain `real` and `fake` subfolders:

```text
data/raw/FaceForensics++/
  real/
  fake/
```

Videos and images are both accepted. Videos are adaptively sampled, face crops are saved, and each saved crop is recorded in the manifest with `video_id` and `frame_idx`.

## Accuracy Note

The framework is designed for robust research experiments, but no detector can guarantee perfect accuracy on every unseen real-world deepfake. Report accuracy, F1-score, ROC-AUC, cross-dataset results, robustness tests, and ablations honestly.
