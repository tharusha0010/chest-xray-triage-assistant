# 🫁 Chest X-Ray Triage Assistant

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20EfficientNetB0-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-gemma3%3A4b-000000?logo=ollama&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end, locally executed AI educational prototype that classifies chest X-ray images as **NORMAL** or **PNEUMONIA** using a fine-tuned **EfficientNetB0** convolutional neural network and generates structured, grounded **Radiology Triage Incident Reports** via **Ollama (`gemma3:4b`)** inside an interactive **Streamlit** web interface.

> **⚠️ Medical & Educational Disclaimer:** This application is developed strictly for **educational, research, and demonstration purposes**. It is **not** a certified medical device and must **not** be used for clinical diagnosis, treatment planning, or patient care. Always consult a qualified healthcare professional or radiologist for medical evaluation.

---

## 📋 Table of Contents

- [Overview & Architecture](#-overview--architecture)
- [Key Features](#-key-features)
- [Demo Screenshots](#-demo-screenshots)
- [Project Structure](#-project-structure)
- [Triage Priority Logic](#-triage-priority-logic)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Sample Evaluation Results](#-sample-evaluation-results)
- [Model Training Summary](#-model-training-summary)
- [Future Improvements](#-future-improvements)
- [Author](#-author)
- [License](#-license)

---

## 🏗️ Overview & Architecture

```text
User Uploads X-Ray (JPG/JPEG/PNG)
        │
        ▼
Image Preprocessing (RGB, 224×224, float32)
        │
        ▼
EfficientNetB0 Classifier (pneumonia_tf_best.keras)
        │
        ├──► Probability Score & Adjustable Threshold (Default: 0.65)
        │
        ▼
Rule-Based Triage Assignment (LOW / MEDIUM / HIGH)
        │
        ▼
Ollama Local LLM (gemma3:4b, temp=0.2, strict grounding prompt)
        │
        ▼
Structured Educational Radiology Triage Report
```

---

## ✨ Key Features

- **Deep Learning Classification:** Leverages a two-stage fine-tuned **EfficientNetB0** model (`pneumonia_tf_best.keras`) trained on the Kaggle Chest X-Ray Pneumonia dataset.
- **Adjustable Decision Threshold:** Interactive sidebar slider (`0.30` – `0.90`, default `0.65`) allowing users to balance sensitivity and specificity to reduce false positives on `NORMAL` X-rays.
- **Automated Triage Stratification:** Maps model predictions and confidence scores into clear `HIGH`, `MEDIUM`, and `LOW` triage priority tiers.
- **Grounded Local LLM Reporting:** Uses **Ollama (`gemma3:4b`)** with strict prompt constraints and low temperature (`0.2`) to produce concise, hallucination-free triage reports without inventing patient demographics, labs, or unrelated findings.
- **Graceful Fallback Handling:** Automatically falls back to a deterministic rule-based summary if the local Ollama service is unreachable.
- **Privacy-First Local Inference:** All image inference and report generation run locally on the host machine—no medical imagery is sent to external cloud APIs.

---

## 📸 Demo Screenshots

### 1. `NORMAL` Case (`LOW` Triage Priority)

| Prediction Interface | Generated Triage Report |
| :---: | :---: |
| ![NORMAL Prediction](assets/normal_prediction.png) | ![NORMAL Report](assets/normal_report.png) |

### 2. `PNEUMONIA` Case (`HIGH` Triage Priority)

| Prediction Interface | Generated Triage Report |
| :---: | :---: |
| ![PNEUMONIA Prediction](assets/pneumonia_prediction.png) | ![PNEUMONIA Report](assets/pneumonia_report.png) |

---

## 📁 Project Structure

```text
chest-xray-triage-assistant/
├── assets/
│   ├── normal_prediction.png       # UI screenshot for NORMAL classification
│   ├── normal_report.png           # Generated Ollama report for NORMAL case
│   ├── pneumonia_prediction.png    # UI screenshot for PNEUMONIA classification
│   └── pneumonia_report.png        # Generated Ollama report for PNEUMONIA case
├── models/
│   └── pneumonia_tf_best.keras     # Trained EfficientNetB0 model weights
├── notebooks/
│   └── pNeumonia_NLP.ipynb         # Google Colab training & baseline notebook
├── app.py                          # Streamlit frontend & inference pipeline
├── report_generator.py             # Triage logic & Ollama LLM report generator
├── requirements.txt                # Python package dependencies
├── .gitignore
└── README.md
```

---

## 🚦 Triage Priority Logic

| Predicted Class | Confidence Score | Triage Priority | Guidance Note |
| :--- | :--- | :--- | :--- |
| `PNEUMONIA` | `>= 85%` | **HIGH** | Prompt clinical review recommended. |
| `PNEUMONIA` | `60% – 84.99%` | **MEDIUM** | Standard priority review advised. |
| `PNEUMONIA` | `< 60%` | **LOW** | Low confidence; manual radiologist review required. |
| `NORMAL` | Any | **LOW** | Likely normal X-ray; routine review as indicated. |

---

## 🛠️ Tech Stack

- **Deep Learning:** TensorFlow / Keras (`EfficientNetB0`)
- **Local LLM Engine:** Ollama (`gemma3:4b`)
- **Frontend / UI:** Streamlit
- **Data & Image Processing:** NumPy, Pillow (PIL)
- **Training Environment:** Google Colab (NVIDIA T4 GPU)

---

## 🚀 Getting Started

### 1. Prerequisites

- **Python** `3.10+`
- **[Ollama](https://ollama.com/)** installed and running locally
- Pull the `gemma3:4b` model:
  ```bash
  ollama pull gemma3:4b
  ```

### 2. Clone the Repository & Create a Virtual Environment

```bash
git clone https://github.com/tharusha0010/chest-xray-triage-assistant.git
cd chest-xray-triage-assistant

python -m venv venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Trained Model

Place the trained Keras model file inside the `models/` directory:

```text
models/pneumonia_tf_best.keras
```

### 5. Launch the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`) and upload a chest X-ray image.

---

## 📊 Sample Evaluation Results

Tested with classification threshold set to **`0.65`** and local report generation via **`gemma3:4b`**:

| Sample Image | Ground Truth | Predicted Class | Confidence | Pneumonia Probability | Triage Priority |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `IM-0036-0001.jpeg` | `NORMAL` | `NORMAL` | `62.32%` | `37.68%` | `LOW` |
| `person...ia_491.jpeg` | `PNEUMONIA` | `PNEUMONIA` | `93.41%` | `93.41%` | `HIGH` |

---

## 📝 Model Training Summary

- **Dataset:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) on Kaggle (5,216 training, 16 validation, 624 test images).
- **Input Size:** `224 × 224` RGB.
- **Stage 1 (Warm-up):** 3 epochs with frozen `EfficientNetB0` base layers.
- **Stage 2 (Fine-tuning):** 2 epochs with unfrozen base layers using a low learning rate (`1e-5`).
- **Baseline Test Accuracy:** `~88.78%`.
- **Report Generation Upgrade:** Replaced the baseline Colab `TinyLlama-1.1B` pipeline with a strictly prompted local `Ollama (gemma3:4b)` workflow to eliminate hallucinations and produce structured clinical-style educational summaries.

---

## 🔮 Future Improvements

- Add **Grad-CAM heatmap overlays** to visualize the regions influencing the model's prediction.
- Export generated triage reports as downloadable **PDF / Markdown** files.
- Perform class-weighted training and ROC curve threshold optimization to further reduce false positives.
- Support batch X-ray uploads for multi-image triage queueing.

---

## 👤 Author

**Tharusha Ariyarathna**  
- GitHub: [@tharusha0010](https://github.com/tharusha0010)
- LinkedIn: [Tharusha Ariyarathna](https://www.linkedin.com/in/tharusha-ariyarathna-b0710134a/)

---
