# ♻️ Smart Bin — AI-Powered Waste Classification

**A computer vision project for classifying everyday waste into five material categories, with an interactive Streamlit interface and explainable predictions.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
![Categories](https://img.shields.io/badge/Classes-5-16856A)

> Developed as part of the **Deep Learning for Image Analysis** course at **Université Paris Dauphine–PSL**. This repository documents the implementation, experiments, evaluation, and deployment of the project.

## Overview

Sorting waste correctly can be difficult when material types look similar. **Smart Bin** demonstrates an image-based approach to identifying the main material of a photographed object. It combines transfer learning, a lightweight prediction interface, and human-readable recycling guidance.

The application supports **image upload or camera capture** and predicts one of five categories:

| 📦 Cardboard | 🫙 Glass | 🥫 Metal | 📄 Paper | 🧴 Plastic |
|---|---|---|---|---|

Recycling instructions are informative and **not a substitute for local sorting regulations**.

## Key features

- **Five-class image recognition** with an ImageNet-pretrained EfficientNet-B0 checkpoint.
- **Interactive Streamlit app** for uploading or photographing an item.
- **Per-class softmax scores** and a warning for low-confidence predictions.
- **Optional Grad-CAM visualization** highlighting image regions associated with the predicted class.
- **Experimental benchmarking** across MobileNetV3-Small, ResNet18, and EfficientNet-B0.
- **Reproducibility artifacts**, including the fixed data split, evaluation reports, confusion matrix, and experiment results.
- **Challenge submission interface**, protected by a team PIN and requiring a private API token.

## Results

The app currently loads the **EXP-401 EfficientNet-B0 checkpoint** from `model.pt`. Its reported performance on the fixed, stratified validation split is:

| Metric | Result |
|---|---:|
| Validation accuracy | **83.0% (83 / 100)** |
| Macro F1-score | **0.8298** |
| Training images | 400 |
| Validation images | 100 |
| Classes | 5 |
| Best checkpoint | EXP-401, epoch 7 |

These results are from a **small validation set (20 images per category)** used during model selection, **not** a held-out independent test. Differences between closely ranked configurations should not be treated as established generalization gains.

In the project's separate challenge leaderboard, the best live submission observed during development scored **0.776** (77.6%). This is a competition score on a different evaluation set and is **not directly comparable** to the validation accuracy above.

### Evaluation artifacts

- [Evaluation report](evaluation_results/report.md) — methodology, limitations, and error analysis.
- [Per-class metrics](evaluation_results/per_class.csv) and [confusion matrix](evaluation_results/confusion_matrix.csv).
- [Grad-CAM examples](evaluation_results/gradcam.jpg) and [misclassification gallery](evaluation_results/misclassifications.jpg).
- [Optimization comparison](optimization_results/report.md) — ensembles and test-time augmentation explored separately from the deployed model.

![Grad-CAM validation examples](evaluation_results/gradcam.jpg)

## Model and approach

```text
Waste image (upload / camera)
          │
          ▼
Resize to 224 × 224 + ImageNet normalization
          │
          ▼
EfficientNet-B0 (transfer learning)
          │
          ▼
5-class classifier + softmax scores
          │
          ├──► Predicted material + sorting tips
          └──► Optional Grad-CAM explanation
```

The workflow uses 500 labeled training-source images (100 per material), a fixed **80/20 split**, and augmentation during training. The experiments compare supported pretrained backbones, training settings, and additional inference strategies. The deployed checkpoint is the **single-model EXP-401 configuration**, not the experimental multi-model ensemble.

## Run locally

### 1. Clone and install

```bash
git clone https://github.com/SoumayaRomdhani/smart-bin-challenge.git
cd smart-bin-challenge
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Launch the application

The repository includes the model checkpoint `model.pt`, used by the app:

```bash
streamlit run app.py
```

Open the local address provided by Streamlit, then choose **Classify** to upload an image or use your camera. The **About** tab presents the validation results and explainability artifacts.

**Note:** The **Submit** tab is a separate classroom competition feature. It requires authorized credentials, a PIN, the provided test images, and an available leaderboard service. **The public classifier does not require a team token.**

### 3. Optional: challenge credentials

To use the competition submission feature locally, copy `.env.example` to `.env` and fill in the corresponding values:

```dotenv
API_URL=https://smart-bin-j11f.onrender.com
TEAM_TOKEN=your_private_team_token
APP_PIN=your_private_pin
```

**Never commit `.env`, `.streamlit/secrets.toml`, or real credentials to GitHub.** For Streamlit Community Cloud, configure these through the app's Secrets settings instead.

## Project structure

```text
smart-bin-challenge/
├── app.py                  # Streamlit user interface
├── model.py                # Architecture, preprocessing, inference
├── train.py                # Training and experiment configuration
├── api.py                  # Challenge leaderboard API client
├── check.py                # Project checks
├── benchmark.py            # Model comparisons
├── eda.py                  # Dataset exploration
├── model.pt                # Deployed checkpoint
├── data/                   # Course-provided image datasets
├── eda_results/            # Split manifest and exploratory results
├── baseline_results/       # Baseline training artifacts
├── benchmark_results/      # Architecture benchmarks
├── sprint4_results/        # Optimized training runs
├── evaluation_results/     # Metrics and visual explanations
├── optimization_results/   # TTA/ensemble analysis
├── requirements.txt
├── .env.example            # Placeholder configuration (no secrets)
└── CREDITS.md              # Dataset sources and attribution
```

## Deployment

This project is designed for **Streamlit Community Cloud**:

1. Connect your GitHub account at [share.streamlit.io](https://share.streamlit.io/).
2. Select this repository and the **main** branch.
3. Set the main file path to **`app.py`** and deploy.
4. Only if you need the challenge submission feature, add `API_URL`, `TEAM_TOKEN`, and `APP_PIN` in **Advanced settings → Secrets**.

The classifier can be demonstrated without exposing competition credentials.

## Limitations and next steps

This is a course-scale prototype, not an industrial sorting system. The validation dataset is small, the five labels describe **material classes rather than recyclability**, the softmax scores are **not calibrated probabilities**, and the model may fail on mixed-material, dirty, or unusual objects. Future work could evaluate on a separate unseen dataset, calibrate confidence, and benchmark robustness on real-world phone photos.

## Acknowledgments and dataset attribution

Created for **Deep Learning for Image Analysis**, Université Paris Dauphine–PSL. Course images were adapted from **RealWaste**, **TACO**, and **TrashNet**; see [CREDITS.md](CREDITS.md) for the original sources, papers, and applicable licenses.

---

**Project by [Soumaya Romdhani](https://github.com/SoumayaRomdhani)** · Computer Vision · Transfer Learning · Explainable AI · Streamlit
