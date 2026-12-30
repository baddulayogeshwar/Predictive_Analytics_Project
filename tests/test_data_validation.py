import unittest
from pathlib import Path

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Dataset" / "customer_churn.csv"
MODEL_PATH = ROOT / "models" / "best_churn_model.pkl"
SCALER_PATH = ROOT / "models" / "scaler.pkl"
MODEL_NAME_PATH = ROOT / "models" / "model_name.txt"
APP_PATH = ROOT / "app.py"
FEATURES = ["Subscription_Length", "Monthly_Spend"]


class ModelArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(DATA_PATH)
        cls.model = joblib.load(MODEL_PATH)
        cls.scaler = joblib.load(SCALER_PATH)

    def test_artifacts_exist_and_model_name_is_present(self):
        for path in (MODEL_PATH, SCALER_PATH, MODEL_NAME_PATH):
            self.assertTrue(path.is_file(), f"Missing artifact: {path}")
        self.assertTrue(MODEL_NAME_PATH.read_text(encoding="utf-8").strip())

    def test_model_predicts_one_result_for_one_customer(self):
        sample = self.data[FEATURES].iloc[[0]]
        transformed = self.scaler.transform(sample)
        prediction = self.model.predict(transformed)
        self.assertEqual(len(prediction), 1)
        self.assertIn(str(prediction[0]).lower(), {"0", "1", "no", "yes"})

    def test_model_probability_is_valid_when_available(self):
        if not hasattr(self.model, "predict_proba"):
            self.skipTest("Selected estimator does not expose predict_proba")
        sample = self.data[FEATURES].iloc[[0]]
        probabilities = self.model.predict_proba(self.scaler.transform(sample))
        self.assertEqual(probabilities.shape[0], 1)
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())


class StreamlitApplicationTests(unittest.TestCase):
    def test_dashboard_loads_without_exceptions(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        self.assertTrue(any("Customer Churn Prediction" in title.value for title in app.title))

    def test_prediction_button_returns_a_result(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        messages = [item.value for item in app.warning] + [item.value for item in app.success]
        self.assertTrue(
            any("predicts that this customer" in message for message in messages),
            f"No prediction result found. Warnings={app.warning}, successes={app.success}",
        )


if __name__ == "__main__":
    unittest.main()


class CustomerChurnDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(DATA_PATH)

    def test_dataset_is_not_empty(self):
        self.assertGreater(len(self.data), 0)

    def test_required_columns_exist(self):
        required = {"Customer_ID", "Subscription_Length", "Monthly_Spend", "Churn"}
        self.assertTrue(required.issubset(self.data.columns))

    def test_required_columns_have_no_missing_values(self):
        required = ["Customer_ID", "Subscription_Length", "Monthly_Spend", "Churn"]
        self.assertFalse(self.data[required].isna().any().any())

    def test_customer_id_is_unique(self):
        self.assertTrue(self.data["Customer_ID"].is_unique)

    def test_churn_has_expected_labels(self):
        self.assertEqual(set(self.data["Churn"].astype(str).str.strip()), {"Yes", "No"})

    def test_numeric_features_are_non_negative(self):
        for column in FEATURES:
            self.assertTrue((self.data[column] >= 0).all())
