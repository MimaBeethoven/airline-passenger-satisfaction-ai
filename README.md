# Proactive Airline Service Recovery: Passenger Dissatisfaction Prediction

**Course:** Artificial Intelligence  
**Instructor:** Dr. Rrezart Prebreza  
**Assessment:** Final Project (Applied AI Mini Solution for Business Decision Support)

## 1. Project Overview & Business Decision
This project builds a reproducible machine learning decision-support system to predict the risk of **airline passenger dissatisfaction** (`dissatisfied` vs. `satisfied`). 
* **Intended User:** Airline Customer Experience & Operations Manager.
* **Business Action:** Passengers flagged with high dissatisfaction risk receive proactive post-flight service recovery (e.g., apology vouchers, bonus loyalty miles) to prevent customer churn.
* **Human Oversight:** The model serves strictly as a decision-support tool; high-impact customer actions require human review.

## 2. Dataset & License
* **Source:** OpenML (`data_id=46920` — Airline Passenger Satisfaction Dataset, originally derived from US Airline Passenger Satisfaction survey data).
* **License:** Public Domain (CC0 1.0 Universal).
* **Size:** 129,880 passenger records and 22 features.

## 3. Methodology & Models
* **Leakage-Safe Preprocessing:** Data is split into 80% training and 20% held-out test sets *before* fitting median imputation, standard scaling, and one-hot encoding via `scikit-learn` Pipelines.
* **Feature Engineering:** Created `Service_Comfort_Score` (mean rating across key in-flight service touchpoints) and `Delay_Change` (arrival delay minus departure delay).
* **Models Compared:** 
  1. Baseline (`DummyClassifier` - Most Frequent)
  2. Logistic Regression
  3. Random Forest Classifier (best performer, ~95% accuracy)

## 4. How to Reproduce
1. Open `Airline_Passenger_Satisfaction_AI.ipynb` in [Google Colab](https://google.com).
2. Run all cells sequentially (`Runtime -> Run all`). The dataset is fetched automatically via `sklearn.datasets.fetch_openml`.

### Dependencies & Versions
* Python 3.10+
* `pandas` >= 2.0
* `numpy` >= 1.24
* `scikit-learn` >= 1.3
* `matplotlib` >= 3.7
* `seaborn` >= 0.12
