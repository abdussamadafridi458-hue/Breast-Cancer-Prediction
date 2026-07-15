import streamlit as st
import pandas as pd
import joblib
from sklearn.datasets import load_breast_cancer

# ---------------------------------------------------
# Page Configuration


st.set_page_config(
    page_title="Breast Cancer Prediction",
    layout="wide"
)


# Load Model
# ---------------------------------------------------

model = joblib.load("breast_cancer_model.pkl")

# Load dataset to get feature names
cancer = load_breast_cancer()
features = cancer.feature_names


# Sidebar
# ---------------------------------------------------

st.sidebar.title("Breast Cancer Prediction")

st.sidebar.info(
    """
    ### Machine Learning Project

    **Dataset**
    - Breast Cancer Wisconsin

    **Best Model**
    - Logistic Regression

    **Prediction**
    - Benign
    - Malignant
    """
)

# ---------------------------------------------------
# Main Title


st.title("Breast Cancer Prediction System")

st.write(
    "Enter patient information below and click **Predict**."
)

st.divider()

# ---------------------------------------------------
# Input Section


col1, col2 = st.columns(2)

user_data = {}

for i, feature in enumerate(features):

    default = float(cancer.data[:, i].mean())

    if i % 2 == 0:
        with col1:
            user_data[feature] = st.number_input(
                feature,
                value=default,
                format="%.4f"
            )

    else:
        with col2:
            user_data[feature] = st.number_input(
                feature,
                value=default,
                format="%.4f"
            )


# Prediction
# ---------------------------------------------------

if st.button("Predict", use_container_width=True):

    input_df = pd.DataFrame([user_data])

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0]

    st.divider()

    st.subheader("Prediction")

    if prediction == 1:

        st.success("Benign Tumor")

        st.metric(
            "Confidence",
            f"{probability[1]*100:.2f}%"
        )

    else:

        st.error("Malignant Tumor")

        st.metric(
            "Confidence",
            f"{probability[0]*100:.2f}%"
        )

    st.subheader("Prediction Probabilities")

    result = pd.DataFrame({
        "Class": ["Malignant", "Benign"],
        "Probability (%)": [
            probability[0] * 100,
            probability[1] * 100
        ]
    })

    st.dataframe(
        result,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        result.set_index("Class")
    )