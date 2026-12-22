# Arabic_News_Classification

# Arabic News Topic Classification with BERT (Project 4)

An end-to-end NLP system that classifies an Arabic news headline or short article into one of **7 categories** using fine-tuned Arabic BERT models on a balanced subset of the **SANAD** dataset, complete with a TF-IDF + Logistic Regression baseline, full held-out test evaluation, confusion matrix & error analysis, and an interactive **Gradio** demo.

---

## Project Overview

- **Goal:** Given an Arabic news headline or article, predict its topic category and confidence distribution across all 7 classes.
- **Main Technique:** Fine-tuned pretrained Arabic BERT (`aubmindlab/bert-base-arabertv02`, with an optional comparison against `CAMeL-Lab/bert-base-arabic-camelbert-msa`).
- **Baseline:** TF-IDF (word 1–2 grams, 50,000 features, sublinear TF) + Logistic Regression (`C = 5`).
- **Dataset:** `Mouwiya/SANAD` (Single-Label Arabic News Articles Dataset) on Hugging Face.
- **Evaluation Principle:** Validation set (`validation.csv`) is used strictly for model selection and hyperparameter tuning. The test set (`test.csv`) stays **completely untouched** until final evaluation by Member 3.

---

## Team Roles & Task Breakdown

| Member | Name | Role | Tasks | Main Deliverables |
|---|---|---|---|---|
| **Member 1** | Methal | Data | T01–T07 | `Arabic_News_Classification_Data_Preparation.ipynb`, `SANAD_Prepared.zip`, Dataset description report section |
| **Member 2** | Mohamed | Model | T08–T14 | `M2_Modeling_AraBERT.ipynb`, `member2_outputs/` (`best_model/`, baseline, curves, `experiments.csv`), Methodology report notes |
| **Member 3** | Magdy | Evaluation & Demo | T15–T19 | `M3_Evaluation_and_Demo.ipynb`, `app.py`, `README.md`, `Arabic_News_Classification_Slides.pptx`, `SLIDES_OUTLINE.md`, `member3_outputs/` |
| **Whole Team** | All | Final Steps | T20–T21 | Merge into one end-to-end notebook, run full pipeline, rehearse presentation |

---

## Dataset & Preprocessing

From `Mouwiya/SANAD`, **700 articles per category** were randomly sampled (`random_state=42`) to construct a balanced dataset of **4,900 Arabic news articles**.

### Categories (7)
`Culture` (ثقافة) · `Finance` (اقتصاد ومال) · `Medical` (طب وصحة) · `Politics` (سياسة) · `Religion` (دين) · `Sports` (رياضة) · `Tech` (تكنولوجيا)

### Stratified Split

| Split | File | Total Articles | Per Category | Notes |
|---|---|---:|---:|---|
| Training (80%) | `train.csv` | 3,920 | 560 | 3 duplicate `clean_text` rows dropped in Member 2's notebook |
| Validation (10%) | `validation.csv` | 490 | 70 | Used for early stopping, hyperparameters & model selection |
| Test (10%) | `test.csv` | 490 | 70 | Held-out unseen split for final evaluation only |
| Full Balanced | `full_balanced_dataset.csv` | 4,900 | 700 | Complete balanced subset (UTF-8-SIG encoded) |

**Verified Data Integrity:**
- Missing values in `text`, `label`, `clean_text`: **0** across all splits.
- Empty `clean_text` rows: **0** across all splits.
- Cross-split overlap on `clean_text`: **train ∩ val = 0**, **train ∩ test = 0**, **val ∩ test = 0**.

### Arabic Text Cleaning (`clean_arabic_text`)
Both modeling and live Gradio demo inference apply the **exact same cleaning function** from Member 1:
1. Remove URLs (`http...`, `www...`)
2. Remove Arabic diacritics (`[\u064B-\u065F\u0670]`)
3. Remove Tatweel (`ـ`)
4. Normalize Alef forms (`إ أ آ ٱ` → `ا`)
5. Normalize Alef Maqsura (`ى` → `ي`)
6. Remove non-Arabic characters and unnecessary punctuation (preserving Arabic script, digits, whitespace)
7. Collapse extra whitespace

The raw `text` column is preserved alongside `clean_text`.

---

## Modeling & Experiments (Member 2)

- **Baseline (T09):** `TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True)` + `LogisticRegression(max_iter=2000, C=5)`.
- **Main Model (T10):** `aubmindlab/bert-base-arabertv02` (12 layers, 768 hidden, 12 heads, ~136M parameters), AdamW, linear schedule with 10% warmup, weight decay `0.01`, batch size `16`, fp16 on Colab T4, max 3 epochs, early stopping patience `2` on validation macro-F1, `SEED = 42`.
- **Settings Experiment (T11):** Max length `128` vs `256` × learning rate `2e-5` vs `3e-5`.
- **Optional Comparison (T12):** `CAMeL-Lab/bert-base-arabic-camelbert-msa` with the best validated settings.

---

## Results Summary

All numbers below are from the executed Colab runs (`M2_Modeling_AraBERT.ipynb` on Tesla T4 GPU, PyTorch `2.14.1+cu130`, and `M3_Evaluation_and_Demo.ipynb` on the untouched held-out `test.csv`).

### Token-Length Analysis (Member 2 — Train Set, n = 3,917)
- Mean: **443 tokens** (std 414, median 304, 75th pct 564, 90th pct 952, min 22, max 3,301)
- Articles fitting fully in **128 tokens:** **15.9%** · **256 tokens:** **42.9%** · **512 tokens:** **71.7%**

### Validation Experiments (Member 2 — `validation.csv`, n = 490)

| Run | Model | Max Len | LR | Val Accuracy | Val Precision | Val Macro-F1 | Train (min) |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline_tfidf` | TF-IDF + LogReg | — | — | 0.9653 | 0.9656 | 0.9653 | 0.4 |
| `arabert_len256_lr2e-5` | AraBERT v0.2 | 256 | 2e-5 | 0.9816 | 0.9819 | 0.9816 | 4.1 |
| `arabert_len128_lr2e-5` | AraBERT v0.2 | 128 | 2e-5 | 0.9735 | 0.9739 | 0.9735 | 4.6 |
| **`arabert_len256_lr3e-5` ★** | **AraBERT v0.2** | **256** | **3e-5** | **0.9837** | **0.9843** | **0.9837** | **4.5** |
| `arabert_len128_lr3e-5` | AraBERT v0.2 | 128 | 3e-5 | 0.9837 | 0.9837 | 0.9837 | 2.7 |
| `camelbert_msa` | CAMeLBERT-MSA | 256 | 3e-5 | 0.9816 | 0.9817 | 0.9816 | 4.9 |

*(Note: `arabert_len256_lr3e-5` was selected as `best_model/` using exact validation macro-F1.)*

### Final Held-Out Test Set Evaluation (Member 3 — `test.csv`, n = 490)

| Model | Split | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|
| TF-IDF + LogReg (Baseline) | Validation | 0.9653 | 0.9656 | 0.9653 | 0.9653 | 0.9653 |
| TF-IDF + LogReg (Baseline) | Test | 0.9714 | 0.9720 | 0.9714 | 0.9714 | 0.9714 |
| AraBERT v0.2 (`arabert_len256_lr3e-5`) | Validation | 0.9837 | 0.9843 | 0.9837 | 0.9837 | 0.9837 |
| **AraBERT v0.2 (`arabert_len256_lr3e-5`)** | **Test** | **0.9837** | **0.9838** | **0.9837** | **0.9836** | **0.9836** |

- **BERT vs Baseline gain (test macro-F1):** **+0.0122 (+1.22 pts)**; errors reduced from **14 → 8** (**42.9% fewer errors**)
- **Validation-to-Test macro-F1 gap:** **+0.0000** (virtually zero overfitting)
- **McNemar's exact test:** both right = **472**, both wrong = **4**, fixed by BERT = **10**, regressed by BERT = **4**, exact **p = 0.1796**

### Per-Class Test Performance (`arabert_len256_lr3e-5` vs Baseline)

| Category | Precision | Recall | BERT F1 | Baseline F1 | Gain | Errors |
|---|---:|---:|---:|---:|---:|---:|
| **Sports** | 1.0000 | 1.0000 | **1.0000** | 0.9855 | +0.0145 | 0 / 70 |
| **Medical** | 0.9859 | 1.0000 | **0.9929** | 0.9859 | +0.0070 | 0 / 70 |
| **Finance** | 0.9857 | 0.9857 | **0.9857** | 0.9784 | +0.0073 | 1 / 70 |
| **Politics** | 0.9857 | 0.9857 | **0.9857** | 0.9655 | +0.0202 | 1 / 70 |
| **Tech** | 0.9857 | 0.9857 | **0.9857** | 0.9640 | +0.0217 | 1 / 70 |
| **Culture** | 0.9583 | 0.9857 | **0.9718** | 0.9635 | +0.0083 | 1 / 70 |
| **Religion** | 0.9851 | 0.9429 | **0.9635** | 0.9571 | +0.0064 | 4 / 70 |

### Error Analysis Highlights (T16)
- **Total misclassified articles:** **8 / 490 (1.63%)**
- **Strongest categories:** **Sports (1.0000 F1, 0 errors)** and **Medical (0.9929 F1, 70/70 recall)**
- **Confused category pairs:** **Religion → Culture (3)**, Culture → Politics (1), Finance → Tech (1), Politics → Religion (1), Religion → Medical (1), Tech → Finance (1)
- **Mean confidence (correct vs wrong):** **0.9963** vs **0.9561**
- **Truncation effect (`> 256` tokens):** truncated = **98.60%** (281/285) vs non-truncated = **98.05%** (201/205); `257–512` tokens achieved **100.00%** (131/131)
- **Qualitative finding:** Most of the 8 errors reflect genuine topic overlap or dataset label noise (e.g., *Veeam Software* IT report labeled `Finance`, *Mashreq Bank* promo labeled `Tech`, *Al-Azhar* tolerance statement labeled `Politics`, and literary/poetry essays labeled `Religion`).

---

## Repository Structure

```text
.
├── Arabic_News_Classification_Data_Preparation.ipynb   # Member 1 (T01–T07)
├── M2_Modeling_AraBERT.ipynb                           # Member 2 (T08–T14)
├── M3_Evaluation_and_Demo.ipynb                        # Member 3 (T15–T19)
├── app.py                                              # Standalone Gradio web demo (T17)
├── SANAD_Prepared.zip                                  # Prepared balanced dataset splits
├── README.md                                           # Project documentation (T18)
├── SLIDES_OUTLINE.md                                   # Presentation outline & speaker notes (T19)
└── Arabic_News_Classification_Slides.pptx              # PowerPoint presentation deck (T19)
```

### Generated Outputs on Google Drive

- `Arabic_News_Project/member2_outputs/`
  - `best_model/` (weights, tokenizer, `training_config.json`)
  - `baseline_tfidf_logreg.joblib`
  - `experiments.csv`, `experiments_chart.png`
  - `training_curves.png`, `token_lengths.png`
- `Arabic_News_Project/member3_outputs/`
  - `test_comparison.csv`, `test_comparison_chart.png`, `per_class_f1.png`
  - `classification_report.csv`, `classification_report.txt`, `classification_report_baseline.txt`
  - `test_predictions.csv`
  - `confusion_matrix.png`, `confusion_matrix_baseline.png`
  - `confused_pairs.csv`, `error_analysis.csv`
  - `confidence_distribution.png`, `length_vs_accuracy.png`

---

## How to Run

### 1. Data Preparation (Member 1)
Open `Arabic_News_Classification_Data_Preparation.ipynb` in Google Colab and run all cells to download `Mouwiya/SANAD`, balance to 4,900 articles (700/class), clean Arabic text, split 80/10/10, and export `SANAD_Prepared.zip`.

### 2. Modeling & Experiments (Member 2)
Upload `SANAD_Prepared.zip` to `MyDrive/Arabic_News_Project/`, select **Runtime → Change runtime type → T4 GPU**, and run `M2_Modeling_AraBERT.ipynb`. It saves the best model, baseline, and plots to `MyDrive/Arabic_News_Project/member2_outputs/`.

### 3. Evaluation, Error Analysis & Gradio Demo (Member 3)
Open `M3_Evaluation_and_Demo.ipynb` in Google Colab, mount Google Drive, and run all cells. It evaluates both saved models on `test.csv`, saves all evaluation plots & error analysis tables to `member3_outputs/`, and launches a live public Gradio link (`share=True`).

### 4. Run Standalone Gradio App Locally
```bash
pip install transformers torch gradio
# Windows PowerShell
$env:MODEL_DIR="path\to\member2_outputs\best_model"
python app.py

# Linux / macOS
MODEL_DIR=path/to/member2_outputs/best_model python app.py
```

---

## Limitations & Future Work

- **Long-article truncation:** Inputs beyond `MAX_LEN` tokens (e.g., 256) are truncated; sliding-window or hierarchical pooling (`Longformer` / chunk averaging) can preserve tail content.
- **Single-label assumption:** Real news articles often span multiple topics (e.g., *Politics + Finance* or *Tech + Finance*); multi-label classification could reduce boundary ambiguity.
- **Dataset scope:** Trained on 4,900 balanced articles from 3 Arabic news portals; scaling to the full SANAD corpus or adding dialectal/social headlines would improve generalization.
- **Preprocessing choices:** Keeping punctuation/English acronyms (common in *Tech* and *Finance* news) could be ablated against strict Arabic-only filtering.

---

## License & Acknowledgments

- Dataset: [SANAD (Single-Label Arabic News Articles Dataset)](https://huggingface.co/datasets/Mouwiya/SANAD)
- Pretrained Models: [AraBERT v0.2](https://huggingface.co/aubmindlab/bert-base-arabertv02) (AUB MIND Lab) and [CAMeLBERT-MSA](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-msa) (CAMeL Lab)
