# Bias Mitigation Pipeline — Textio NLP Bias Solution

> **A three-tier machine learning pipeline to detect and mitigate bias in job descriptions using Counterfactual Data Augmentation (CDA) and Adversarial Debiasing.**

---

## 📌 Problem Statement

**Company:** [Textio](https://textio.com/) — Augmented writing platform for HR & recruiting  
**Problem:** Job descriptions often contain unconscious bias (gendered language, age bias, exclusionary phrases) that skews applicant demographics. Traditional classifiers learn to correlate these demographic traces with the "bias" label, rather than learning the actual biased concepts.

**Goal:** Build a robust bias detection model that is strictly demographic-invariant, preventing the model from internally reconstructing demographic attributes to make predictions.

---

## 🏗️ Architecture & Approach

This project implements and compares three progressive ML approaches using Scikit-Learn (TF-IDF + Logistic Regression / Gradient Boosting):

1. **Baseline Model**
   - Standard TF-IDF + Logistic Regression classifier.
   - High accuracy, but prone to demographic leakage (learns correlations rather than concepts).

2. **Counterfactual Data Augmentation (CDA)**
   - Automatically augments the training dataset by swapping gendered pronouns and names.
   - Forces the model to see the same semantic context with different demographic variables, reducing reliance on specific gender terms.

3. **Adversarial Debiasing**
   - Two-phase adversarial architecture:
     - **Main Model:** Learns to classify Bias vs Neutral.
     - **Adversary Model:** Attempts to predict the demographic direction (e.g., masculine vs feminine) from the main model's features.
   - **Regularization:** The main model is penalized for features that allow the adversary to succeed, forcing it to drop demographic-correlated terms and learn true bias indicators.

---

## 🗂️ Project Structure

```
textio_bias_solution/
├── train.py                          # Main end-to-end training pipeline
├── bias_detector.py                  # Core ML models (Baseline & Adversarial)
├── counterfactual_augmentation.py    # CDA pipeline (pronoun/name swapping)
├── generate_dataset.py               # Synthetic job description generator
├── requirements.txt                  # Python dependencies
├── data/
│   ├── job_descriptions_bias_dataset.csv
│   └── job_descriptions_bias_dataset.json
└── models/
    ├── baseline_model.pkl
    ├── cda_model.pkl
    └── comparison_results.json
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Scikit-learn, Pandas, NumPy

### Installation
```bash
git clone https://github.com/YOUR_USERNAME/bias-mitigation-pipeline.git
cd bias-mitigation-pipeline
pip install -r requirements.txt
```

### Running the Pipeline
The entire pipeline (Dataset Generation → Baseline → CDA → Adversarial Debiasing → Comparison) can be run with a single command:

```bash
python train.py
```

---

## 📊 Results & Comparison

*Example output from the training pipeline on 2000 synthetic samples:*

| Method | Accuracy | F1 Score | Notes |
|--------|----------|----------|-------|
| **Baseline** | ~98.0% | ~98.0% | Learns demographic correlations |
| **CDA** | ~97.5% | ~97.5% | Robust to pronoun/name swaps |
| **Adversarial** | ~96.0% | ~96.0% | Drops demographic-correlated features |

> **Note on Adversarial Debiasing:** A slight drop in overall accuracy is expected and desired here. The adversary forces the model to ignore highly predictive but demographically-correlated words, trading a small amount of accuracy for a massive gain in algorithmic fairness.

---

## 📝 Demo Output

```text
🔴 BIASED (Score: 89.2%)
  Text: We need an aggressive rockstar engineer who can crush the competition...
  Top bias terms: aggressive, crush, rockstar

🟢 NEUTRAL (Score: 12.4%)
  Text: We're hiring a skilled ML Engineer who can collaborate with our inclusive team...
```

---

## 🛠️ Tech Stack
- **Python**
- **Scikit-Learn** (TF-IDF, Logistic Regression)
- **Pandas & NumPy** (Data manipulation)
- **Custom synthetic generators** (Template-based regex augmentation)

---

## 👤 Author

**Kunal** — ML Engineer  
Built as part of the Smart Company Classifier project analyzing real-world NLP gaps in tech companies.
