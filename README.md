# FER2013 Emotion Recognition 🎭

[![Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)

A deep learning web app that recognizes **7 facial emotions** from any uploaded image, using a fine-tuned ResNet18 model trained on the FER2013 dataset. Built with **Streamlit** — upload an image and get instant predictions with a downloadable PDF report.

---

## 🎯 Features

| Feature | Description |
|---|---|
| 📤 **Image Upload** | Supports JPG, PNG, BMP, GIF, WebP — any resolution auto-resized |
| 🧠 **AI Prediction** | ResNet18 transfer learning, 7-class emotion classification |
| 📊 **Bar Chart** | Live probability distribution visualization |
| 📄 **PDF Report** | One-click download with image + results + chart |
| 🚀 **Cloud Deploy** | Free hosting on Streamlit Community Cloud |

## 😊 Emotion Classes

| Class | Emoji | Description |
|---|---|---|
| **Angry** | 😠 | Furrowed brows, tightened lips |
| **Disgust** | 🤢 | Wrinkled nose, raised upper lip |
| **Fear** | 😨 | Widened eyes, raised eyebrows |
| **Happy** | 😊 | Smile, raised cheeks |
| **Neutral** | 😐 | Relaxed face, no strong expression |
| **Sad** | 😢 | Downturned mouth, drooping eyelids |
| **Surprise** | 😲 | Raised eyebrows, open mouth |

## 📈 Model Performance

| Metric | Value |
|---|---|
| **Architecture** | ResNet18 (ImageNet pre-trained) |
| **Test Accuracy** | **69.11%** |
| **Macro F1** | 0.6817 |
| **Training Epochs** | 36 (early stop at epoch 29) |
| **Training Time** | ~118 minutes (NVIDIA RTX 4060 8GB) |

### Per-Class F1 Scores

```
Happy     ████████████████████ 0.879
Surprise  ██████████████████   0.802
Disgust   ████████████████     0.731
Neutral   ██████████████       0.638
Angry     ██████████████       0.630
Sad       █████████████        0.579
Fear      ███████████          0.514
```

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### Training Curves

![Training Curves](results/training_curves.png)

---

## 🔧 Local Installation

### Prerequisites
- Python 3.10+
- Git LFS (for model file download)

### Step 1: Clone

```bash
git clone https://github.com/lgd970/fer2013-emotion.git
cd fer2013-emotion
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Launch

```bash
streamlit run app.py
```

Or double-click **`start_app.bat`** (Windows).

Open **http://localhost:8501** in your browser.

---

## ☁️ Free Cloud Deployment

### Deploy on Streamlit Community Cloud (2 minutes)

1. Fork this repo to your GitHub
2. Visit [**share.streamlit.io**](https://share.streamlit.io)
3. Sign in with GitHub → Click **"New app"**
4. Fill in:
   - **Repository**: `your-username/fer2013-emotion`
   - **Branch**: `main`
   - **Main file path**: `app.py`
5. Click **"Deploy!"**

Your app goes live at `https://your-app-name.streamlit.app` — **permanently free**.

---

## 📂 Project Structure

```
fer2013-emotion/
├── app.py                          # Streamlit web application
├── train_fer2013.py                # Training script (transfer learning + custom CNN)
├── requirements.txt                # Python dependencies
├── start_app.bat                   # Windows one-click launcher
├── README.md                       # This documentation
├── .gitignore
├── .gitattributes                  # Git LFS tracking config
├── checkpoints/
│   └── best_model.pth              # Trained ResNet18 weights (130 MB, LFS)
└── results/                        # Evaluation charts & reports
    ├── confusion_matrix.png
    ├── training_curves.png
    ├── per_class_f1.png
    ├── sample_predictions.png
    └── classification_report.txt
```

---

## 🏋️ Training Your Own Model

### Dataset Format

```
fer2013/
├── train/
│   ├── angry/  (3,995 images)
│   ├── disgust/(~436 images)
│   ├── fear/   (~4,097 images)
│   ├── happy/  (~7,215 images)
│   ├── neutral/(~4,982 images)
│   ├── sad/    (~4,830 images)
│   └── surprise/(~3,154 images)
└── test/
    └── (same structure, ~7,181 total)
```

### Training Commands

```bash
# ResNet18 transfer learning (recommended)
python train_fer2013.py --model resnet18 --epochs 50 --batch-size 64

# Custom CNN from scratch
python train_fer2013.py --model cnn --epochs 50

# Resume interrupted training
python train_fer2013.py --resume

# Force fresh start (ignore checkpoints)
python train_fer2013.py --no-resume
```

### Training Features

| Feature | Description |
|---|---|
| **Auto-resume** | Detects checkpoints and continues from last epoch |
| **GPU Support** | CUDA / MPS / CPU auto-detection |
| **Progressive Unfreezing** | Gradual layer unfreezing (epoch 5/10/15) |
| **Class Weights** | Automatic inverse-frequency weighting |
| **Early Stopping** | Patience=10 to prevent overfitting |
| **Full Evaluation** | Confusion matrix, F1, curves, sample predictions |

---

## 📊 Output Files

After training completes, `results/` contains:

| File | Content |
|---|---|
| `classification_report.txt` | Per-class precision, recall, F1 |
| `confusion_matrix.png` | Count + normalized heatmaps |
| `training_curves.png` | Loss & accuracy over epochs |
| `per_class_f1.png` | Bar chart of per-class F1 |
| `sample_predictions.png` | 8 correct vs 8 wrong examples |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| [PyTorch](https://pytorch.org) + torchvision | Deep learning framework |
| [Streamlit](https://streamlit.io) | Web UI framework |
| [ReportLab](https://www.reportlab.com) | PDF report generation |
| [scikit-learn](https://scikit-learn.org) | Metrics & evaluation |
| [Matplotlib](https://matplotlib.org) + Seaborn | Data visualization |
| [Git LFS](https://git-lfs.com) | Large model file hosting |

---

## 📝 References

- **Dataset**: FER2013 — [Challenges in Representation Learning](https://www.kaggle.com/datasets/msambare/fer2013) (Goodfellow et al., ICML 2013)
- **Model**: ResNet18 — [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (He et al., 2015)
- **Tutorial**: [FER2013 from scratch](tutorial_FER2013_从零开始的表情识别教程.md) (Chinese)

---

*Built with ❤️ using PyTorch & Streamlit*
