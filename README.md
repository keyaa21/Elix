# ✨ Elix — A 3 Layer Hybrid ML Skincare Routine & Product Recommendation Engine

**Elix** is an end-to-end, **3-layer hybrid machine learning system** designed to curate clinically safe, personalized AM/PM skincare routines, audit existing user shelves for active-ingredient conflicts, and recommend real-world products filtered by **INR budget**, **skin-type review ratings**, and **medical contraindications**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-ETL%20%26%20Analytics-150458?logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/ML%20Pipeline-Complete-brightgreen)

---

## 📌 Executive Summary & Key Highlights

* **Hybrid AI Architecture:** Combines **Supervised Multi-Label Classification** (`Random Forest`), **NLP Content-Based Filtering** (`TF-IDF + Cosine Similarity`), and a **Deterministic Clinical Rule Engine** to balance personalization with 100% medical safety.
* **Solved Extreme Class Sparsity:** Transformed a 480-class multi-class string target into a **23-label binary classification problem** using `MultiLabelBinarizer`, enabling probability-based ranking (`predict_proba`) and automatic safe fallbacks.
* **Memory-Efficient ETL Pipeline:** Engineered a one-time batch preprocessing pipeline (`usecols` + `groupby`) that compresses multi-part Sephora review datasets into a lightweight `skin_type_ratings.csv` lookup table for sub-second inference.
* **Multi-Currency Catalog Standardization:** Merged and normalized **3,424+ skincare products** across US (Sephora) and UK (LookFantastic) datasets into 4 standardized routine slots (`Cleanser`, `Serum / Treatment`, `Moisturizer`, `Sunscreen`) with unified **INR (₹)** pricing.
* **Zero-Tolerance Safety Guardrails:** Enforces hard blocks on teratogenic/irritating actives (e.g., blocking `Retinol`, `Salicylic Acid`, and `Benzoyl Peroxide` during pregnancy/nursing or `Fragrance` for sensitive skin) at both the **active-prediction** and **product-ingredient** levels.

---

## 🎯 Problem Statement

Commercial skincare recommenders typically fail in one of two ways:
1. **Static Decision Trees:** Rigid rule-based quizzes that cannot generalize across nuanced combinations of age, skin subtype, sensitivity, and concern subtype.
2. **Unconstrained ML Models:** Pure statistical models that occasionally hallucinate dermatologically unsafe routines—such as recommending Retinol to pregnant users, pairing conflicting exfoliants (AHA/BHA + Retinol), or ignoring a user's existing routine.

**Elix** bridges this gap by using ML for **what works best statistically**, NLP for **matching real formulations**, and deterministic rules for **what is strictly safe clinically**.

---

## 🏗️ System Architecture

```text
                [10-Question Lifestyle, Health & Budget Quiz]
                                      │
          ┌───────────────────────────┴───────────────────────────┐
          ▼                                                       ▼
┌──────────────────────────────────────────┐   ┌──────────────────────────────────────────┐
│  LAYER 1: Active Predictor (ML Model)    │   │  Safety & Context Extraction             │
│  • 6 structured quiz features (One-Hot)  │   │  • Pregnancy / Nursing / Skin Illness    │
│  • MultiOutput Random Forest (100 trees) │   │  • Current Actives on Shelf (AM/PM)      │
│  • Ranks all 23 actives via              │   │  • Max Budget in INR (₹) & Lifestyle     │
│    predict_proba() confidence scores     │   └────────────────────┬─────────────────────┘
└────────────────────┬─────────────────────┘                        │
                     └───────────────────────┬──────────────────────┘
                                             ▼
                  ┌────────────────────────────────────────────────────┐
                  │  LAYER 3: Clinical Safety & Rule Engine            │
                  │  • Cross-checks ranked actives vs. rules table     │
                  │  • Blocks unsafe actives & slides to next safe top │
                  │  • Audits existing products for AM/PM conflicts    │
                  │  • Splits routine into AM (Protect) & PM (Repair)  │
                  └──────────────────────────┬─────────────────────────┘
                                             │ (Top 3 Approved Safe Actives)
                                             ▼
                  ┌────────────────────────────────────────────────────┐
                  │  LAYER 2: Product Recommender (NLP + Filtering)    │
                  │  • INCI Alias Expansion (e.g., sodium hyaluronate) │
                  │  • TF-IDF (ngram_range=(1,2)) + Cosine Similarity  │
                  │  • Product-level hidden-ingredient safety filter   │
                  │  • INR budget filter + smart affordable fallback   │
                  │  • Ranked by Ingredient Match + Skin-Type Ratings  │
                  └──────────────────────────┬─────────────────────────┘
                                             ▼
        [Personalized AM/PM Routine + Product Cards + Safety Audit + Holistic Remedies]
```

---

## 🧠 Engineering Decisions & Technical Deep Dive

### 1. Why Multi-Label Random Forest Instead of Deep Learning?
* **Tabular Data Fit:** The clinical training dataset (`CELESTIA_SKINCARE_DATASET_FINAL.csv`, 1,120 rows) consists of low-dimensional categorical features. Ensemble tree models (`RandomForestClassifier`) outperform neural networks on medium-sized tabular data, resist overfitting, and require minimal compute.
* **Multi-Label Decomposition:** Predicting raw ingredient combinations (`"Zinc PCA + Benzoyl Peroxide + Salicylic Acid"`) would create **480 sparse classes**. Splitting on `+` and applying `MultiLabelBinarizer` reduces the target space to **23 independent binary classifiers** wrapped in `MultiOutputClassifier`.
* **Probability Ranking (`predict_proba`):** Rather than relying on hard `0/1` thresholds (which can occasionally return 0 actives), Elix extracts confidence probabilities for all 23 actives, sorts them descending, and iterates through the ranked list until **3 clinically safe actives** pass Layer 3.

### 2. Why TF-IDF (`ngram_range=(1, 2)`) + INCI Alias Expansion?
* **Down-weighting Base Fillers:** Almost every skincare product contains `water`, `glycerin`, and `phenoxyethanol`. **TF-IDF** naturally penalizes ubiquitous base ingredients and assigns high weight to rare, targeted actives.
* **Bigram Matching:** Setting `ngram_range=(1, 2)` ensures multi-word actives like `"hyaluronic acid"`, `"salicylic acid"`, and `"benzoyl peroxide"` are vectorized as intact phrases rather than fragmented tokens.
* **INCI Label Bridging:** Real product labels frequently use chemical (INCI) names instead of consumer names. Elix automatically expands queries (e.g., `hyaluronic acid` $\rightarrow$ `sodium hyaluronate`, `vitamin c` $\rightarrow$ `ascorbic acid`) to dramatically improve product recall.

### 3. Memory-Efficient Review Aggregation (Offline ETL)
* Raw review datasets span hundreds of thousands of rows with heavy free-text columns. Loading them at inference time would cause high latency and memory spikes.
* Elix runs a one-time preprocessing script using `pd.read_csv(..., usecols=['product_id', 'skin_type', 'rating', 'is_recommended'])` and `groupby(['product_id', 'skin_type'])` to pre-compute `avg_rating`, `recommend_rate`, and `total_reviews`—shrinking the data into a fast, lightweight CSV lookup table.

---

## 📊 Datasets Used

| Dataset | Role in Pipeline | Key Transformations |
| :--- | :--- | :--- |
| **`CELESTIA_SKINCARE_DATASET_FINAL.csv`** | Layer 1 Training Data (1,120 rows) | One-Hot Encoded 6 input features; split `+`-delimited `Ingredients` into 23 multi-label targets. |
| **`product_info.csv`** (Sephora) | Layer 2 Product Catalog (8,494 raw $\rightarrow$ Skincare subset) | Filtered `primary_category == 'Skincare'`; converted `price_usd` to `price_inr` ($\times 92$). |
| **`skincare_products_clean.csv`** (LookFantastic UK) | Layer 2 Product Catalog (1,138 products) | Stripped `£` symbols; converted GBP to `price_inr` ($\times 116$); standardized UK/US spellings (`Moisturiser` $\rightarrow$ `Moisturizer`). |
| **`reviews_*.csv`** (5-Part Sephora Reviews) | Layer 2 Ranking Boost | Aggregated by `(product_id, skin_type)` into `skin_type_ratings.csv`. *(Raw multi-part files excluded due to GitHub's 100 MB limit.)* |
| **`ingredients_rules.csv`** | Layer 3 Safety
