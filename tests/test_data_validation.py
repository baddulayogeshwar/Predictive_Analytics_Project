import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Dataset" / "customer_churn.csv"


class CustomerChurnDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(DATA_PATH)

    def test_dataset_is_not_empty(self):
        self.assertGreater(len(self.data), 0)

    def test_required_columns_exist(self):
        self.assertTrue(
            {"Customer_ID", "Subscription_Length", "Monthly_Spend", "Churn"}.issubset(
                self.data.columns
            )
        )

    def test_required_columns_have_no_missing_values(self):
        required = ["Customer_ID", "Subscription_Length", "Monthly_Spend", "Churn"]
        self.assertFalse(self.data[required].isna().any().any())

    def test_customer_id_is_unique(self):
        self.assertTrue(self.data["Customer_ID"].is_unique)

    def test_churn_has_expected_labels(self):
        self.assertEqual(set(self.data["Churn"].astype(str).str.strip()), {"Yes", "No"})

    def test_numeric_features_are_non_negative(self):
        for column in ["Subscription_Length", "Monthly_Spend"]:
            self.assertTrue((self.data[column] >= 0).all())


if __name__ == "__main__":
    unittest.main()
