# Customer Churn Prediction Using Machine Learning

A Python machine learning project that explores customer churn data, compares classification models, and provides an interactive Streamlit dashboard for churn predictions.

## Project Overview

The goal is to predict whether a customer is likely to churn using two input features:
- **Subscription Length** — duration of the customer's subscription.
- **Monthly Spend** — the customer's monthly spending.

The supplied dataset contains 1,000 records. The project is intended for learning and demonstration; its results should not be treated as validated business predictions.

## Machine Learning Workflow

1. Load and inspect the customer churn dataset.
2. Check data quality, missing values, duplicates, and distributions.
3. Explore relationships between customer features and churn.
4. Encode the target and split the data into training and test sets.
5. Scale numeric features for models that require scaling.
6. Train and compare classification algorithms.
7. Tune model hyperparameters and select a model using the evaluation results.
8. Save the selected model and preprocessing scaler.
9. Use the Streamlit dashboard to generate predictions.

## Models

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)

Model performance should be evaluated using accuracy, precision, recall, F1-score, and confusion matrices. No performance score is claimed here because results depend on the executed training and test split.

## Technology Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Repository Structure

```text
Predictive_Analytics_Project/
├── Dataset/
├── images/
├── PA_IMAGES/
├── models/
│   ├── best_churn_model.pkl
│   ├── scaler.pkl
│   └── model_name.txt
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

The folders may contain additional generated files. Add the notebook and dashboard screenshots when they are ready and committed.

## Setup and Run

### 1. Clone the repository

```bash
git clone https://github.com/baddulayogeshwar/Predictive_Analytics_Project.git
cd Predictive_Analytics_Project
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

Ensure the trained model files are present in the `models/` directory before launching the dashboard.

## Streamlit Dashboard Output

The Streamlit application provides an interactive **Customer Churn Prediction System**. Users can enter a customer's subscription length and monthly spend, then select **Predict Customer Churn** to view the model result.

### Example prediction

| Input / Output | Example value |
|---|---:|
| Subscription Length | 12 months |
| Monthly Spend | ₹100.00 |
| Prediction | Customer is predicted to churn |
| Estimated Churn Probability | 50.08% |
| Model Used | Logistic Regression |

This is an example run captured from the dashboard, not a guarantee of future customer behavior. The probability is produced by the trained model and should be interpreted in the context of the dataset and its limitations.

The dashboard also identifies the four algorithms evaluated in this project: Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors.

## Notes and Limitations

- `Customer_ID` is an identifier and should not be used as a predictive feature.
- The model uses only subscription length and monthly spending.
- A small, limited dataset may not represent real customer populations.
- Validate the model on independent, representative data before considering any real-world use.

## Author

**Baddula Yogeshwar**

- GitHub: [@baddulayogeshwar](https://github.com/baddulayogeshwar)
