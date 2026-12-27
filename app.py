
# ============================================================
# EV PURCHASE INTELLIGENCE
# Machine Learning Project - Streamlit Dashboard
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EV Purchase Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROJECT PATHS AND MODEL LOADING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_ev_model.pkl"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    best_model = load_model()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# ============================================================
# 3. MODEL PERFORMANCE RESULTS
# ============================================================

TEST_METRICS = {
    "Accuracy": 0.8533,
    "Precision": 0.5481,
    "Recall": 0.9121,
    "F1 Score": 0.6847,
    "ROC AUC": 0.9416,
    "PR AUC": 0.7570
}

VALIDATION_RESULTS = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],
    "Validation ROC AUC": [
        0.938690,
        0.938811,
        0.941921
    ]
})


# ============================================================
# 4. CUSTOMER INPUT FEATURES
# ============================================================

NUMERICAL_FEATURES = [
    "Age",
    "Annual_Income_USD",
    "Daily_Commute_km",
    "Number_of_Cars_Owned",
    "Charging_Stations_Near_Home",
    "Charging_Stations_Near_Work",
    "Environmental_Concern_Level"
]

CATEGORICAL_FEATURES = [
    "Gender",
    "City_Type",
    "Current_Car_Type",
    "Home_Charging_Possible",
    "Subsidy_Available",
    "Range_Anxiety_Level"
]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("⚡ EV Intelligence")

    st.caption("Machine Learning Project")

    st.divider()

    st.subheader("Navigation")

    st.write("📊 Model Performance")
    st.write("🤖 Model Comparison")
    st.write("👤 Customer Prediction")
    st.write("📈 Feature Importance")
    st.write("ℹ️ About Project")

    st.divider()

    st.caption("Final Selected Model")

    st.success("XGBoost")

    st.caption("Binary Classification")


# ============================================================
# 6. HERO SECTION
# ============================================================

st.title("⚡ EV Purchase Intelligence")

st.subheader(
    "Electric Vehicle Purchase Prediction System"
)

st.write(
    """
    A machine-learning-powered prediction system designed
    to estimate Electric Vehicle purchase interest using
    customer demographics, financial information,
    transportation behaviour and charging infrastructure.
    """
)

st.caption(
    "XGBOOST  |  BINARY CLASSIFICATION  |  PREDICTIVE ANALYTICS"
)

st.divider()


# ============================================================
# 7. MODEL PERFORMANCE DASHBOARD
# ============================================================

st.header("📊 Model Performance")

st.caption(
    "Final evaluation results from the held-out test dataset."
)

st.info("Selected Machine Learning Algorithm: XGBoost")

metric_columns = st.columns(3)

metric_items = list(TEST_METRICS.items())

for index, (metric_name, metric_value) in enumerate(metric_items):

    with metric_columns[index % 3]:

        if metric_name == "Accuracy":
            display_value = f"{metric_value * 100:.2f}%"
        elif metric_name in ["Precision", "Recall"]:
            display_value = f"{metric_value * 100:.2f}%"
        else:
            display_value = f"{metric_value:.4f}"

        st.metric(
            label=metric_name,
            value=display_value
        )

st.divider()


# ============================================================
# 8. MODEL COMPARISON
# ============================================================

st.header("🤖 Model Selection Analysis")

st.write(
    """
    Three machine-learning algorithms were trained using
    the same dataset. Their validation ROC AUC scores were
    compared to select the final model.
    """
)

st.dataframe(
    VALIDATION_RESULTS.sort_values(
        by="Validation ROC AUC",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

st.subheader("Validation ROC AUC Comparison")

comparison_chart = VALIDATION_RESULTS.set_index("Model")

st.bar_chart(
    comparison_chart,
    y="Validation ROC AUC"
)

st.success(
    "XGBoost was selected because it achieved the highest "
    "validation ROC AUC of 0.941921."
)

st.divider()


# ============================================================
# 9. CUSTOMER INFORMATION FORM
# ============================================================

st.header("👤 Customer Profile")

st.write(
    "Enter the customer's information below to predict "
    "the likelihood of purchasing an Electric Vehicle."
)

with st.form("ev_prediction_form"):

    st.subheader("01. Personal and Financial Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age",
            min_value=25,
            max_value=69,
            value=47,
            step=1
        )

    with col2:
        income = st.number_input(
            "Annual Income (USD)",
            min_value=30000,
            max_value=188549,
            value=84870,
            step=1000
        )

    with col3:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male", "Other"]
        )

    st.divider()

    st.subheader("02. Transportation and Vehicle Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        commute = st.number_input(
            "Daily Commute (km)",
            min_value=5.0,
            max_value=98.7,
            value=33.6,
            step=0.1
        )

    with col2:
        cars = st.number_input(
            "Number of Cars Owned",
            min_value=1,
            max_value=4,
            value=2,
            step=1
        )

    with col3:
        car_type = st.selectbox(
            "Current Car Type",
            ["Hatchback", "SUV", "Sedan", "Truck"]
        )

    st.divider()

    st.subheader("03. Charging Infrastructure")

    col1, col2, col3 = st.columns(3)

    with col1:
        stations_home = st.number_input(
            "Charging Stations Near Home",
            min_value=0,
            max_value=14,
            value=4,
            step=1
        )

    with col2:
        stations_work = st.number_input(
            "Charging Stations Near Work",
            min_value=0,
            max_value=19,
            value=6,
            step=1
        )

    with col3:
        home_charging = st.selectbox(
            "Home Charging Possible",
            ["No", "Yes"]
        )

    st.divider()

    st.subheader("04. Environmental and Market Factors")

    col1, col2, col3 = st.columns(3)

    with col1:
        environmental_concern = st.number_input(
            "Environmental Concern Level",
            min_value=1.0,
            max_value=5.0,
            value=3.0,
            step=1.0
        )

    with col2:
        subsidy = st.selectbox(
            "Subsidy Available",
            ["No", "Yes"]
        )

    with col3:
        city_type = st.selectbox(
            "City Type",
            ["Rural", "Suburban", "Urban"]
        )

    range_anxiety = st.selectbox(
        "Range Anxiety Level",
        ["High", "Low", "Medium"]
    )

    st.divider()

    submitted = st.form_submit_button(
        "⚡ Predict EV Purchase",
        use_container_width=True
    )


# ============================================================
# 10. PREDICTION
# ============================================================

if submitted:

    customer_data = pd.DataFrame([{

        "Age": age,
        "Annual_Income_USD": income,
        "Daily_Commute_km": commute,
        "Number_of_Cars_Owned": cars,
        "Charging_Stations_Near_Home": stations_home,
        "Charging_Stations_Near_Work": stations_work,
        "Environmental_Concern_Level": environmental_concern,

        "Gender": gender,
        "City_Type": city_type,
        "Current_Car_Type": car_type,
        "Home_Charging_Possible": home_charging,
        "Subsidy_Available": subsidy,
        "Range_Anxiety_Level": range_anxiety

    }])

    try:

        # Ensure the exact training feature order
        customer_data = customer_data[ALL_FEATURES]

        prediction = best_model.predict(customer_data)

        probabilities = best_model.predict_proba(customer_data)

        # Probability of class 1 (EV Purchase)
        positive_class_index = list(
            best_model.classes_
        ).index(1)

        ev_probability = float(
            probabilities[0][positive_class_index]
        )

        no_ev_probability = 1 - ev_probability

        st.divider()

        st.header("🎯 Prediction Result")

        if int(prediction[0]) == 1:

            st.success(
                "The model predicts that this customer "
                "is likely to purchase an Electric Vehicle."
            )

        else:

            st.warning(
                "The model predicts that this customer "
                "is unlikely to purchase an Electric Vehicle."
            )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "EV Purchase Probability",
                f"{ev_probability * 100:.2f}%"
            )

            st.progress(ev_probability)

        with col2:
            st.metric(
                "No EV Purchase Probability",
                f"{no_ev_probability * 100:.2f}%"
            )

            st.progress(no_ev_probability)

        st.caption(
            "These percentages represent model-estimated "
            "probabilities, not guaranteed customer behaviour."
        )

        with st.expander("View Customer Information"):

            st.dataframe(
                customer_data,
                use_container_width=True,
                hide_index=True
            )

    except Exception as error:

        st.error(f"Prediction error: {error}")


# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================

st.divider()

st.header("📈 Feature Importance Analysis")

st.write(
    """
    This section displays the relative importance of customer
    features used by the trained XGBoost model.
    """
)

try:

    xgb_classifier = best_model.named_steps["classifier"]

    preprocessor = best_model.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    importance_scores = xgb_classifier.feature_importances_

    importance_df = pd.DataFrame({

        "Encoded Feature": feature_names,
        "Importance": importance_scores

    })

    grouped_importance = {}

    for _, row in importance_df.iterrows():

        feature = row["Encoded Feature"]
        score = row["Importance"]

        original_feature = feature

        if feature.startswith("num__"):

            original_feature = feature.replace(
                "num__", "", 1
            )

        elif feature.startswith("cat__"):

            encoded_name = feature.replace(
                "cat__", "", 1
            )

            for column in CATEGORICAL_FEATURES:

                if encoded_name.startswith(column + "_"):

                    original_feature = column
                    break

        grouped_importance[original_feature] = (
            grouped_importance.get(original_feature, 0)
            + score
        )

    grouped_importance_df = pd.DataFrame({

        "Feature": list(grouped_importance.keys()),
        "Importance": list(grouped_importance.values())

    })

    grouped_importance_df = grouped_importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    chart_data = grouped_importance_df.head(10).set_index(
        "Feature"
    )

    st.subheader("Top 10 Important Features")

    st.bar_chart(
        chart_data,
        y="Importance"
    )

    with st.expander("View Feature Importance Scores"):

        st.dataframe(
            grouped_importance_df,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Feature importance represents how the trained model "
        "uses input features. It does not establish causation."
    )

except Exception as error:

    st.error(
        f"Unable to display feature importance: {error}"
    )


# ============================================================
# 12. ABOUT THE PROJECT
# ============================================================

st.divider()

st.header("ℹ️ About This Project")

with st.expander("Project Overview"):

    st.write(
        """
        EV Purchase Intelligence is a binary classification
        machine learning project designed to predict whether
        a customer is likely to purchase an Electric Vehicle.
        """
    )

    st.subheader("Machine Learning Algorithms")

    st.write("1. Logistic Regression - Baseline Model")
    st.write("2. Random Forest - Ensemble Learning Model")
    st.write("3. XGBoost - Final Selected Model")

    st.subheader("Methodology")

    st.write(
        """
        - Dataset preprocessing and cleaning
        - Training, validation and test splitting
        - Categorical feature encoding
        - Numerical feature preprocessing
        - Model training and comparison
        - ROC AUC-based model selection
        - Final held-out test evaluation
        - Model deployment using Streamlit
        """
    )

    st.subheader("Technologies Used")

    st.write(
        "Python, Pandas, NumPy, Scikit-learn, "
        "XGBoost, Matplotlib, Seaborn and Streamlit."
    )

    st.subheader("Final Model Results")

    st.write("Selected Model: XGBoost")
    st.write("Validation ROC AUC: 0.941921")
    st.write("Test ROC AUC: 0.9416")
    st.write("Test Accuracy: 85.33%")


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.caption(
    "EV PURCHASE INTELLIGENCE | MACHINE LEARNING PROJECT"
)

st.caption(
    "Powered by Python, Scikit-learn, XGBoost and Streamlit."
)
