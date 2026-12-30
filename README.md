# Customer Churn Prediction Using Machine Learning

An end-to-end **classification and predictive analytics project** that explores customer churn, compares machine-learning models, and provides an interactive Streamlit application for individual predictions.

> **Project scope:** This educational demonstration uses a dataset of 1,000 records and two predictive features. Model output is not a guarantee of customer behaviour and is not validated for production decisions.

## Quick links

- [Source code](https://github.com/baddulayogeshwar/Predictive_Analytics_Project)
- [Dataset](Dataset/customer_churn.csv)
- [Trained model artifacts](models/)
- [Exploratory analysis charts](images/)
- [Dashboard output PDF](streamlitoutput.pdf)
- [Automated quality checks](.github/workflows/ci.yml)

## Project at a glance

| Item | Details |
|---|---|
| Problem | Binary customer churn classification |
| Dataset size | 1,000 records |
| Input features | Subscription length, monthly spend |
| Target | Churn (Yes / No) |
| Algorithms | Logistic Regression, Decision Tree, Random Forest, KNN |
| Model selection | Hyperparameter tuning with F1-score |
| Interface | Streamlit |
| Libraries | Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, Joblib |

## Dashboard

The Streamlit application provides dataset summary metrics, a churn prediction form, probability output when supported by the model, dataset charts, and sample records.

A captured dashboard output is available as [streamlitoutput.pdf](streamlitoutput.pdf).

## Exploratory data analysis

### Target distribution
![Customer churn distribution](images/customer_churn_distribution.png)

### Feature distributions
| Subscription length | Monthly spend |
|---|---|
| ![Subscription length](images/subscription_length_distribution.png) | ![Monthly spend](images/monthly_spending_distribution.png) |

### Relationships and correlation
| Subscription length vs churn | Monthly spend vs churn |
|---|---|
| ![Subscription vs churn](images/subscription_vs_churn.png) | ![Spend vs churn](images/spending_vs_churn.png) |

![Correlation heatmap](images/correlation_heatmap.png)

## Model comparison

The project evaluates Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors (KNN).

The workflow includes a stratified train/test split, feature scaling for algorithms that require it, model comparison, and hyperparameter tuning. Review the saved charts for the recorded comparisons:

![Model accuracy comparison](images/model_accuracy_comparison.png)

![Tuned model comparison](images/tuned_model_comparison.png)

Evaluation should consider **precision, recall, F1-score, and the confusion matrix**, not accuracy alone. No performance score is claimed here; use the actual executed evaluation results as the source of truth.

## Machine-learning workflow

1. Load the CSV and inspect its structure.
2. Check missing values, duplicate records, data types, and distributions.
3. Exclude `Customer_ID` from predictive features because it is an identifier.
4. Encode the target label (No = 0, Yes = 1).
5. Create a stratified training/test split.
6. Fit preprocessing only on training data to avoid data leakage.
7. Train and compare Logistic Regression, Decision Tree, Random Forest, and KNN.
8. Tune candidate models using cross-validation and F1-score.
9. Save the selected model, scaler, and model name in `models/`.
10. Load those artifacts in the Streamlit dashboard to generate predictions.

## Repository structure

```text
Predictive_Analytics_Project/
├── Dataset/
│   ├── customer_churn.csv
│   └── splits/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
├── images/
│   ├── confusion_matrix_decision_tree.png
│   ├── confusion_matrix_knn.png
│   ├── confusion_matrix_logistic_regression.png
│   ├── confusion_matrix_random_forest.png
│   ├── correlation_heatmap.png
│   ├── customer_churn_distribution.png
│   ├── model_accuracy_comparison.png
│   ├── monthly_spending_distribution.png
│   ├── spending_vs_churn.png
│   ├── subscription_length_distribution.png
│   ├── subscription_vs_churn.png
│   └── tuned_model_comparison.png
├── models/
│   ├── best_churn_model.pkl
│   ├── model_name.txt
│   └── scaler.pkl
├── tests/
│   └── test_data_validation.py
├── .github/
│   └── workflows/
│       └── ci.yml
├── app.py
├── requirements.txt
├── streamlitoutput.pdf
└── README.md
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/baddulayogeshwar/Predictive_Analytics_Project.git
cd Predictive_Analytics_Project
```

### 2. Create a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Git Bash**
```bash
python -m venv .venv
source .venv/Scripts/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch Streamlit

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501). If that port is occupied, Streamlit may select another port.

### 5. Run data validation tests

```bash
python -m unittest discover -s tests -v
```

## Automated quality checks

GitHub Actions runs dependency installation, Python compilation, and dataset validation tests on pushes and pull requests to `main`. Check the [Actions tab](https://github.com/baddulayogeshwar/Predictive_Analytics_Project/actions) for the latest run result.

## Limitations and responsible use

- The dataset is small (1,000 records) and may not represent real customer populations.
- Only two input features are used; real churn decisions can depend on many additional factors.
- A predicted probability is a model estimate, not a certainty or causal explanation.
- Model performance on a held-out split does not establish performance in production.
- Validate with larger, representative, time-aware and independent data before business use.
- Review class-wise precision/recall, calibration, false positives, false negatives, and potential data drift before deployment.

## Author

**Baddula Yogeshwar**  
[GitHub Profile](https://github.com/baddulayogeshwar)
