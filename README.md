
# Traffic Sign Classification (GTSRB)

## What is this project?
---
This project is about classifying traffic signs from the GTSRB dataset (43 classes) using deep learning. The idea is to train a model that can recognize different road signs—such as speed limits, warnings, and directions—despite changes in lighting, rotation, or scale.and this project shows how computer vision can help make driving smarter and safer.


## Features
- **Training** with transfer learning (MobileNetV2 / EfficientNet-B0).
- **Evaluation**: accuracy, macro-F1, per-class metrics, confusion matrix.
- **Inference**: predict a single image from CLI or a web UI.
- **Web Demo** (Streamlit): upload an image → see predicted class + probabilities.
- Clean structure under `Traffic-Sign-Detection/` with data, src, weights ز

---

## What does it do ?
1. Load GTSRB images from `data/train` & `data/val` (43 folders = 43 labels).
2. Fine-tune a pretrained backbone on those images.
3. Save model weights to `Traffic-Sign-Detection/weights/` (ignored from Git).
4. Evaluate and export a confusion matrix + metrics report.
5. Let you upload an image via Streamlit to see the top prediction.

---

## Tools 
- **Python 3.10+**
- **PyTorch** + **TorchVision**
- **NumPy**, **Pillow**
- **scikit-learn**, **matplotlib**
- **Streamlit** (simple local web demo)
- **OpenCV** for any extra image utilities

---

## Requirements (install)
> Create a virtual environment and install from `requirements.txt`.

```bash
# Windows (CMD/PowerShell)
python -m venv .venv
.\.venv\Scripts\activate
pip install -r Traffic-Sign-Detection/requirements.txt

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r Traffic-Sign-Detection/requirements.txt
