# 📡 Telco Customer Churn Prediction (End-to-End ML Project)

**English** | [简体中文](README_zh.md)

An end-to-end machine learning project that predicts customer churn for a telecommunications company, featuring exploratory data analysis (EDA), class-imbalance handling, model comparison, hyperparameter tuning, and an interactive **Streamlit** web application.

---

## 🎯 Business Problem
Customer acquisition costs significantly more than customer retention. In this dataset, **26.6%** of customers churned. The goal is to build a predictive model that maximizes **Recall** (catching as many at-risk customers as possible) while maintaining strong overall discrimination (**ROC-AUC**), enabling targeted retention campaigns.

---

## 🔍 Key EDA Insights
- **Contract Type**: Month-to-month customers have a drastically higher churn rate compared to 1-year and 2-year contract holders.
- **Tenure**: Churn is heavily concentrated within the **first 10 months** of service; long-term customers are significantly more loyal.
- **Monthly Charges**: Churned customers cluster in the **$70–$100/month** range, particularly among Fiber Optic internet users.
- **Payment Method**: Customers paying via Electronic Check exhibit higher churn than those using automatic payment methods.

---

## 📊 Model Performance & Optimization
Three baseline models were evaluated on an 80/20 stratified split. Because default tree models overfit on medium-sized tabular data and suffered from low Recall (~52%–57%), we applied **cost-sensitive learning** (`scale_pos_weight` / `class_weight='balanced'`) and **regularized hyperparameter tuning**.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.8038 | 0.6476 | 0.5749 | 0.6091 | 0.8357 |
| Random Forest (Baseline) | 0.7896 | 0.6258 | 0.5187 | 0.5673 | 0.8165 |
| XGBoost (Baseline) | 0.7783 | 0.5891 | 0.5481 | 0.5679 | 0.8197 |
| Logistic Regression (Balanced) | 0.7264 | 0.4909 | 0.7968 | 0.6075 | 0.8350 |
| **XGBoost (Tuned & Balanced)** | **0.7257** | **0.4902** | **0.8021** | **0.6085** | **0.8391** |

- **Final Model Selection**: **Tuned & Balanced XGBoost** achieved the highest **ROC-AUC (0.8391)** and boosted **Recall from 54.8% to 80.2%**, successfully identifying **300 out of 374** churned customers in the test set.

---

## 📂 Project Structure
```text
telco-churn-prediction/
├── data/
│   ├── telco_churn.csv              # Raw dataset
│   └── telco_churn_cleaned.csv      # Cleaned dataset
├── models/
│   ├── xgb_churn_model.pkl          # Trained & tuned XGBoost model
│   └── feature_columns.pkl          # Feature alignment schema
├── notebooks/
│   ├── 01_eda.ipynb                 # Data cleaning & visual EDA
│   └── 02_modeling.ipynb            # Feature encoding, modeling & evaluation
├── app.py                           # Streamlit web application
├── requirements.txt                 # Python dependencies
├── README.md                        # English documentation
└── README_zh.md                     # Chinese documentation
```

---

## 🚀 How to Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/momingaaaaaa/telco-churn-prediction.git](https://github.com/momingaaaaaa/telco-churn-prediction.git)
   cd telco-churn-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```