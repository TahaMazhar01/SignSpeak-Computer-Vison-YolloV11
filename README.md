<div align="center">

# 🤟 SignSpeak

### Real-time American Sign Language detection with fine-tuned **YOLOv11**

*Point a camera at a hand sign → it detects the letter/digit and spells out words, live.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv11](https://img.shields.io/badge/Ultralytics-YOLOv11-00C4CC?logo=yolo&logoColor=white)](https://docs.ultralytics.com/)
[![Gradio](https://img.shields.io/badge/Gradio-Demo-F97316?logo=gradio&logoColor=white)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)

[**🚀 Live Demo**](#-live-demo) · [**🧠 How it works**](#-how-it-works) · [**📊 Results**](#-results) · [**⚡ Quickstart**](#-quickstart)

</div>

---

> **TL;DR** — A YOLOv11-nano detector fine-tuned on **6,527** labeled images to recognize **36 ASL signs** (`A–Z`, `0–9`). Ships with a **real-time webcam app** (with live word-building) and a **one-click web demo**. Full pipeline: data → training → evaluation → dual deployment.

<!-- Replace with a screen recording of webcam.py once you have one -->
<div align="center">
  <em>📹 Demo GIF coming soon — record `webcam.py` and drop it here.</em>
</div>

## ✨ Why this stands out

| | |
|---|---|
| 🎥 **Real-time** | Live webcam detection with temporal smoothing → stable letters, no jitter |
| 🔤 **36 classes** | Full ASL alphabet **A–Z** + digits **0–9** |
| 🪶 **Tiny & fast** | YOLOv11-**nano**, ~6 MB weights, runs on a plain CPU |
| 🔁 **Full pipeline** | Dataset → GPU training → mAP evaluation → **local + web** deployment |
| 🧩 **Word builder** | Hold a sign steady and it commits the letter into a sentence |

## 🧠 How it works

```mermaid
flowchart LR
    A([📷 Webcam / Image]) --> B[YOLOv11-nano<br/>fine-tuned]
    B --> C[Detect sign<br/>box + class + confidence]
    C --> D[Temporal smoothing<br/>stable for N frames]
    D --> E([✍️ Letter → Word])
```

A COCO-pretrained YOLOv11-nano is **fine-tuned** on an ASL detection dataset (YOLO format, bounding-box labels). For every frame it predicts a box + class for each hand sign. The webcam app only **commits** a letter to the sentence once it stays stable across several frames — so the output reads cleanly instead of flickering.

## 🚀 Live Demo

| Mode | Where | Link |
|------|-------|------|
| 🌐 Web (upload / webcam snapshot) | Hugging Face Spaces | _deploying…_ |
| 💻 Real-time (continuous webcam) | Local | `python webcam.py` |

## 📊 Results

<div align="center">

| Metric | Score |
|:------:|:-----:|
| **mAP@50** | _training…_ |
| **mAP@50-95** | _training…_ |

*Evaluated on the held-out validation split (YOLOv11-nano, 40 epochs, 416px).*

</div>

## ⚡ Quickstart

<details>
<summary><b>1️⃣ Train the model (Kaggle — free GPU)</b></summary>

1. Open [`notebooks/SignSpeak_Kaggle_train.ipynb`](notebooks/SignSpeak_Kaggle_train.ipynb) on Kaggle
2. **Add Data** → `tasnimdima/datazip`
3. **Settings → Accelerator → GPU**
4. **Run All** → download `best.pt` → place it at `models/best.pt`

</details>

<details>
<summary><b>2️⃣ Real-time webcam (local)</b></summary>

```bash
pip install ultralytics opencv-python
python webcam.py        # keys:  space = space   ·   c = clear   ·   q = quit
```

</details>

<details>
<summary><b>3️⃣ Web demo (Hugging Face Spaces)</b></summary>

Create a **Gradio** Space, upload the repo + `models/best.pt` → `app.py` runs automatically and gives you a public link.

</details>

## 🗂️ Project structure

```
SignSpeak/
├── app.py            # Gradio web demo (HF Spaces entry point)
├── webcam.py         # local real-time detector + word builder
├── requirements.txt
├── notebooks/
│   └── SignSpeak_Kaggle_train.ipynb
└── models/
    └── best.pt       # fine-tuned weights (~6 MB)
```

## 🛠️ Tech stack

**Model** Ultralytics YOLOv11-nano · **Training** PyTorch on Kaggle GPU · **Demo** Gradio + OpenCV · **Data** Roboflow-exported YOLO dataset (6,527 imgs, 36 classes)

## 📚 Dataset

[ASL Benchmark (YOLO format)](https://www.kaggle.com/datasets/tasnimdima/datazip) — 6,527 annotated images across 36 classes (`A–Z`, `0–9`).

## ⚠️ Limitations

- **Motion signs** (`J`, `Z`) involve movement and are hard for a single-frame detector.
- Best results with **good lighting** and an uncluttered background.
- The base dataset includes flip/rotation augmentation that isn't ideal for signs — for production accuracy, retrain on a cleaner natural-scene set.

## 📝 License

Released under the MIT License.

<div align="center">
<sub>Built by <b>Taha Mazhar</b> · Computer Vision portfolio project</sub>
</div>
