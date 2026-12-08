import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Thyroid Cancer Recurrence Predictor", layout="centered")
st.title("Thyroid Cancer Recurrence Prediction")
st.write("Enter patient clinical details below to predict recurrence risk.")


# 1. Load the saved dictionary containing model, OHE, and LE
@st.cache_resource
def load_artifacts():
    return joblib.load("model_prod.pkl")


artifacts = load_artifacts()
model = artifacts["model"]
ohe = artifacts["OHE"]
le = artifacts["LE"]

# 2. Input Form matching exact OneHotEncoder categories
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=35)
        gender = st.selectbox("Gender", ["F", "M"])
        smoking = st.selectbox("Current Smoker?", ["No", "Yes"])
        hx_smoking = st.selectbox("History of Smoking?", ["No", "Yes"])
        hx_radiotherapy = st.selectbox("History of Radiotherapy?", ["No", "Yes"])
        thyroid_function = st.selectbox(
            "Thyroid Function",
            [
                "Euthyroid",
                "Clinical Hyperthyroidism",
                "Clinical Hypothyroidism",
                "Subclinical Hyperthyroidism",
                "Subclinical Hypothyroidism",
            ],
        )

    with col2:
        physical_exam = st.selectbox(
            "Physical Examination",
            [
                "Normal",
                "Diffuse goiter",
                "Multinodular goiter",
                "Single nodular goiter-left",
                "Single nodular goiter-right",
            ],
        )
        adenopathy = st.selectbox(
            "Adenopathy",
            ["No", "Bilateral", "Extensive", "Left", "Posterior", "Right"],
        )
        pathology = st.selectbox(
            "Pathology",
            ["Papillary", "Micropapillary", "Follicular", "Hurthel cell"],
        )
        focality = st.selectbox("Focality", ["Uni-Focal", "Multi-Focal"])
        stage = st.selectbox("Stage", ["I", "II", "III", "IVA", "IVB"])
        response = st.selectbox(
            "Treatment Response",
            [
                "Excellent",
                "Indeterminate",
                "Biochemical Incomplete",
                "Structural Incomplete",
            ],
        )

    submitted = st.form_submit_button("Predict Recurrence", use_container_width=True)

# 3. Preprocess & Predict
if submitted:
    # Categorical columns in the exact order OHE expects
    cat_cols = [
        "gender",
        "smoking",
        "hx_smoking",
        "hx_radiothreapy",  # Exact spelling from your trained OHE
        "thyroid_function",
        "physical_examination",
        "adenopathy",
        "pathology",
        "focality",
        "stage",
        "response",
    ]

    cat_df = pd.DataFrame(
        [
            [
                gender,
                smoking,
                hx_smoking,
                hx_radiotherapy,
                thyroid_function,
                physical_exam,
                adenopathy,
                pathology,
                focality,
                stage,
                response,
            ]
        ],
        columns=cat_cols,
    )

    # Transform categorical features using your saved OHE
    encoded_cats = ohe.transform(cat_df)
    if not isinstance(encoded_cats, pd.DataFrame):
        encoded_cats = pd.DataFrame(
            encoded_cats, columns=ohe.get_feature_names_out(cat_cols)
        )

    # Combine 'age' with encoded categorical columns in the exact feature order
    # Note: Based on your model's internal arrays, age was scaled to [0, 1] (likely age / 100 or MinMax).
    # If your training notebook used raw age, change (age / 100.0) to float(age).
    input_df = pd.concat(
        [pd.DataFrame({"age": [age / 100.0]}), encoded_cats],
        axis=1,
    )

    # Ensure column order matches model.feature_names_in_
    input_df = input_df[model.feature_names_in_]

    # Run prediction and decode label
    pred_encoded = model.predict(input_df)
    pred_label = le.inverse_transform(pred_encoded)[0]
    pred_proba = model.predict_proba(input_df)[0]

    st.divider()
    if pred_label == "Yes":
        st.error(f"**Prediction: Recurrence Likely ({pred_label})**")
    else:
        st.success(f"**Prediction: No Recurrence ({pred_label})**")

    st.write(
        f"**Confidence:** No: `{pred_proba[0]:.1%}` | Yes: `{pred_proba[1]:.1%}`"
    )