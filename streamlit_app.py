import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import streamlit.components.v1 as components

# -------------------------------------------------
# HR Employee Attrition Prediction
# Keep HR_model.pkl in the same folder as this file.
# The saved object should ideally be the FULL pipeline
# (preprocessing + estimator), not only the estimator.
# -------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "HR_model.pkl"
HTML_PATH = APP_DIR / "templates" / "index.html"

st.set_page_config(
    page_title="HR Attrition Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

# Render the static HTML header from templates/index.html.
# Streamlit widgets below remain interactive and handle prediction.
if HTML_PATH.exists():
    components.html(HTML_PATH.read_text(encoding="utf-8"), height=190, scrolling=False)
else:
    st.title("HR Employee Attrition Predictor")
    st.caption("Predict employee attrition using your trained machine-learning model.")

if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Put **HR_model.pkl** in the same folder as "
        "**streamlit_app.py**."
    )
    st.code("HR_Attrition_Streamlit_App/\\n"
            "├── streamlit_app.py\\n"
            "├── HR_model.pkl\\n"
            "├── requirements.txt\\n"
            "└── templates/\\n    └── index.html")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error("Could not load HR_model.pkl.")
    st.exception(exc)
    st.info(
        "Use the same Python and scikit-learn versions that were used when "
        "the model was trained and saved."
    )
    st.stop()

st.markdown("### Employee details")
st.write("Enter the employee information below, then select **Predict attrition**.")

# The dropdown choices below match the common IBM HR Attrition dataset.
# If your training data used different category spellings, change these options
# to exactly match the original training values.
with st.form("employee_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
        monthly_income = st.number_input(
            "Monthly Income", min_value=0, max_value=1_000_000,
            value=5000, step=500
        )
        overtime = st.selectbox("OverTime", ["No", "Yes"])

    with col2:
        business_travel = st.selectbox(
            "BusinessTravel",
            ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]
        )
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox(
            "MaritalStatus", ["Married", "Single", "Divorced"]
        )

    submitted = st.form_submit_button(
        "Predict attrition",
        type="primary",
        use_container_width=True
    )

if submitted:
    input_df = pd.DataFrame([{
        "Age": age,
        "MonthlyIncome": monthly_income,
        "OverTime": overtime,
        "BusinessTravel": business_travel,
        "Gender": gender,
        "MaritalStatus": marital_status
    }])

    try:
        prediction = model.predict(input_df)[0]

        st.markdown("---")
        st.subheader("Prediction")

        # Display the returned class without assuming its exact encoding.
        prediction_text = str(prediction)
        normalized = prediction_text.strip().lower()

        if normalized in {"1", "yes", "true"}:
            st.error("Prediction: Employee likely to leave (Attrition = Yes)")
        elif normalized in {"0", "no", "false"}:
            st.success("Prediction: Employee likely to stay (Attrition = No)")
        else:
            st.info(f"Model prediction: **{prediction_text}**")

        # Show confidence when the saved model/pipeline supports probabilities.
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            classes = getattr(model, "classes_", None)

            # For a Pipeline, classes_ is normally exposed by the final estimator.
            if classes is not None and len(classes) == len(probabilities):
                probability_df = pd.DataFrame({
                    "Class": [str(c) for c in classes],
                    "Probability": [float(p) for p in probabilities]
                })
                st.markdown("#### Prediction probabilities")
                st.dataframe(
                    probability_df.style.format({"Probability": "{:.1%}"}),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.caption("Prediction probabilities are available, but class labels could not be read.")

        st.caption(
            "This is a model prediction, not a definitive HR decision. "
            "Use it alongside appropriate human review."
        )

    except Exception as exc:
        st.error("Prediction failed. Check that the saved model accepts these six raw input columns.")
        st.exception(exc)
        st.warning(
            "If your encoder is in a preprocessing pipeline, save the complete "
            "preprocessor + model pipeline as HR_model.pkl. If only the classifier "
            "was saved, it will not know how to encode text categories such as "
            "'No', 'Travel_Rarely', 'Male' and 'Married'. Also make sure dropdown "
            "category names exactly match the values used during training."
        )

with st.expander("Model and input information"):
    st.write("Input columns sent to the model:")
    st.code(
        "['Age', 'MonthlyIncome', 'OverTime', 'BusinessTravel', 'Gender', 'MaritalStatus']"
    )
    st.write("Loaded object type:")
    st.code(f"{type(model).__module__}.{type(model).__name__}")
    st.write(
        "For automatic categorical encoding, HR_model.pkl should contain the "
        "complete scikit-learn Pipeline, including the ColumnTransformer/encoder "
        "and the final estimator."
    )
