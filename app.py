from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Dataset" / "customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
MODEL_NAME_PATH = BASE_DIR / "models" / "model_name.txt"
IMAGE_DIR = BASE_DIR / "images"

FEATURES = ["Subscription_Length", "Monthly_Spend"]
TARGET = "Churn"


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_artifacts():
    missing = [p.name for p in (MODEL_PATH, SCALER_PATH, MODEL_NAME_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing model artifact(s): " + ", ".join(missing))
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    model_name = MODEL_NAME_PATH.read_text(encoding="utf-8").strip()
    return model, scaler, model_name


def main():
    st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")
    st.title("📊 Customer Churn Prediction")
    st.caption("An interactive machine-learning demonstration using subscription length and monthly spend.")

    try:
        data = load_dataset()
        model, scaler, model_name = load_artifacts()
    except Exception as exc:
        st.error(f"Unable to load project files: {exc}")
        st.info("Check that Dataset/customer_churn.csv and all three files in models/ are present.")
        st.stop()

    if not set(FEATURES + [TARGET]).issubset(data.columns):
        st.error(f"Dataset must contain: {', '.join(FEATURES + [TARGET])}")
        st.stop()

    total = len(data)
    churn_rate = (data[TARGET].astype(str).str.lower() == "yes").mean() * 100
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers in dataset", f"{total:,}")
    c2.metric("Churn rate", f"{churn_rate:.1f}%")
    c3.metric("Selected model", model_name)

    st.divider()
    st.subheader("Make a prediction")
    st.write("Enter the customer's subscription details below.")
    left, right = st.columns([1, 1])
    with left:
        subscription_length = st.number_input(
            "Subscription length (months)", min_value=1, max_value=120, value=12, step=1
        )
        monthly_spend = st.number_input(
            "Monthly spend (₹)", min_value=0.0, max_value=100000.0, value=100.0, step=5.0
        )
        predict_clicked = st.button("Predict customer churn", type="primary", use_container_width=True)

    with right:
        st.info(
            "**Model inputs**\n\n"
            "- Subscription length\n"
            "- Monthly spend\n\n"
            "The model was trained on a limited dataset. Treat the result as a demonstration, "
            "not as a confirmed business decision."
        )

    if predict_clicked:
        input_frame = pd.DataFrame(
            [[subscription_length, monthly_spend]], columns=FEATURES
        )
        try:
            transformed = scaler.transform(input_frame)
            prediction = int(model.predict(transformed)[0])
            label = "Yes" if str(prediction) == "1" else str(prediction)
            # The training workflow encodes No=0 and Yes=1.
            is_churn = prediction == 1 or str(prediction).strip().lower() == "yes"
            st.subheader("Prediction result")
            if is_churn:
                st.warning("The model predicts that this customer may churn.")
            else:
                st.success("The model predicts that this customer may stay.")
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(transformed)[0]
                classes = list(getattr(model, "classes_", range(len(probabilities))))
                churn_index = next(
                    (i for i, value in enumerate(classes) if str(value).strip().lower() in {"1", "yes"}),
                    None,
                )
                if churn_index is not None:
                    st.metric("Estimated churn probability", f"{probabilities[churn_index] * 100:.2f}%")
            st.caption(f"Model used: {model_name}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.caption("Confirm that the saved scaler and model match the two training features.")

    st.divider()
    st.subheader("Dataset overview")
    a, b = st.columns(2)
    with a:
        st.write("**Churn distribution**")
        st.bar_chart(data[TARGET].astype(str).value_counts())
    with b:
        st.write("**Average monthly spend by churn status**")
        spend_summary = data.groupby(TARGET)["Monthly_Spend"].mean()
        st.bar_chart(spend_summary)

    st.subheader("Exploratory analysis")
    chart_files = [
        ("Customer churn distribution", "customer_churn_distribution.png"),
        ("Subscription length distribution", "subscription_length_distribution.png"),
        ("Monthly spending distribution", "monthly_spending_distribution.png"),
        ("Correlation heatmap", "correlation_heatmap.png"),
        ("Subscription length vs churn", "subscription_vs_churn.png"),
        ("Monthly spend vs churn", "spending_vs_churn.png"),
        ("Model accuracy comparison", "model_accuracy_comparison.png"),
        ("Tuned model comparison", "tuned_model_comparison.png"),
    ]
    for start in range(0, len(chart_files), 2):
        cols = st.columns(2)
        for col, (caption, filename) in zip(cols, chart_files[start : start + 2]):
            image_path = IMAGE_DIR / filename
            with col:
                if image_path.exists():
                    st.image(str(image_path), caption=caption, use_container_width=True)
                else:
                    st.caption(f"Chart not found: images/{filename}")

    with st.expander("View sample dataset records"):
        st.dataframe(data.head(20), use_container_width=True)

    st.caption("Educational project • Validate on representative, independent data before real-world use.")


if __name__ == "__main__":
    main()
