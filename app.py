import streamlit as st
import numpy as np
import joblib
import sklearn
import os

# Absolute path to the model — same folder as app.py
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wine_model.pkl")

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except AttributeError:
    st.cache_resource.clear()
    st.error(
        f"❌ Model version mismatch!\n\n"
        f"Your `wine_model.pkl` was saved with a different scikit-learn version.\n\n"
        f"**Fix:** Re-run your notebook top-to-bottom with sklearn **{sklearn.__version__}** "
        f"to regenerate the model, then restart Streamlit."
    )
    st.stop()
except FileNotFoundError:
    st.error(
        f"❌ `wine_model.pkl` not found!\n\n"
        f"Expected at: `{MODEL_PATH}`\n\n"
        f"**Fix:** Re-run your notebook to generate and save the model, then restart Streamlit."
    )
    st.stop()

st.title("🍷 Wine Quality Predictor")
st.write("Adjust the chemical properties below to predict wine quality.")

# Input sliders
fixed_acidity        = st.slider("Fixed Acidity",          4.0,   16.0,  8.0,   step=0.1)
volatile_acidity     = st.slider("Volatile Acidity",       0.1,    1.6,  0.5,   step=0.01)
citric_acid          = st.slider("Citric Acid",            0.0,    1.0,  0.3,   step=0.01)
residual_sugar       = st.slider("Residual Sugar",         1.0,   16.0,  2.5,   step=0.1)
chlorides            = st.slider("Chlorides",              0.01,   0.2,  0.08,  step=0.001)
free_sulfur_dioxide  = st.slider("Free Sulfur Dioxide",    1.0,   72.0, 15.0,   step=1.0)
total_sulfur_dioxide = st.slider("Total Sulfur Dioxide",   6.0,  290.0, 46.0,   step=1.0)
density              = st.slider("Density",                0.990, 1.005, 0.997, step=0.0001, format="%.4f")
pH                   = st.slider("pH",                     2.7,    4.0,  3.3,   step=0.01)
sulphates            = st.slider("Sulphates",              0.3,    2.0,  0.65,  step=0.01)
alcohol              = st.slider("Alcohol (%)",            8.0,   15.0, 10.5,   step=0.1)

# Predict button
if st.button("Predict Quality"):
    features = np.array([[
        fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
        chlorides, free_sulfur_dioxide, total_sulfur_dioxide,
        density, pH, sulphates, alcohol
    ]])

    prediction = model.predict(features)[0]
    proba      = model.predict_proba(features)[0]
    confidence = round(max(proba) * 100, 1)

    st.markdown("---")
    st.subheader("Prediction Result")
    st.metric(label="Predicted Wine Quality", value=f"{prediction} / 10")
    st.write(f"**Confidence:** {confidence}%")

    if prediction <= 4:
        st.error("🔴 Low Quality Wine")
    elif prediction <= 6:
        st.warning("🟡 Average Quality Wine")
    else:
        st.success("🟢 High Quality Wine")
