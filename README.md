
# Traffic Sign Classification (GTSRB)

## What is this project?
A compact pipeline to **classify traffic signs** from the **GTSRB** dataset (43 classes).  
It lets you train a transfer-learning model, evaluate it (accuracy, macro-F1, confusion matrix), and run a tiny web demo to test single images.

---

## Features
- **Training** with transfer learning (MobileNetV2 / EfficientNet-B0).
- **Evaluation**: accuracy, macro-F1, per-class metrics, confusion matrix.
- **Inference**: predict a single image from CLI or a web UI.
- **Web Demo** (Streamlit): upload an image → see predicted class + probabilities.
- Clean structure under `Traffic-Sign-Detection/` with data, src, weights (ignored).

---

## What does it do (in short)?
1. Load GTSRB images from `data/train` & `data/val` (43 folders = 43 labels).
2. Fine-tune a pretrained backbone on those images.
3. Save model weights to `Traffic-Sign-Detection/weights/` (ignored from Git).
4. Evaluate and export a confusion matrix + metrics report.
5. Let you upload an image via Streamlit to see the top prediction.

---

## Tools We Used
- **Python 3.10+**
- **PyTorch** + **TorchVision**
- **NumPy**, **Pillow**
- **scikit-learn**, **matplotlib**
- **Streamlit** (simple local web demo)
- *(optional)* **OpenCV** for any extra image utilities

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
