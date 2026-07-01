import streamlit as st
import pandas as pd
import pickle
import traceback

st.set_page_config(
    page_title="🍇 Raisin Variety Classifier",
    layout="centered"
)

st.title("🍇 Raisin Variety Classifier")
st.write("Enter the raisin features below to predict the variety.")

# -------------------------
# Load Model
# -------------------------
@st.cache_resource
def load_model():
    with open("raisin_datasets_01.pkl", "rb") as file:
        return pickle.load(file)

try:
    model = load_model()
    st.success("✅ Model Loaded Successfully")
except Exception as e:
    st.error("❌ Model Loading Failed")
    st.write("Error:")
    st.code(str(e))
    st.write("Full Traceback:")
    st.code(traceback.format_exc())
    st.stop()

# -------------------------
# Input Fields
# -------------------------
Area = st.number_input("Area", value=0.0)
MajorAxisLength = st.number_input("MajorAxisLength", value=0.0)
MinorAxisLength = st.number_input("MinorAxisLength", value=0.0)
Eccentricity = st.number_input("Eccentricity", value=0.0)
ConvexArea = st.number_input("ConvexArea", value=0.0)
Extent = st.number_input("Extent", value=0.0)
Perimeter = st.number_input("Perimeter", value=0.0)

# -------------------------
# Prediction
# -------------------------
if st.button("Predict"):

    input_df = pd.DataFrame({
        "Area":[Area],
        "MajorAxisLength":[MajorAxisLength],
        "MinorAxisLength":[MinorAxisLength],
        "Eccentricity":[Eccentricity],
        "ConvexArea":[ConvexArea],
        "Extent":[Extent],
        "Perimeter":[Perimeter]
    })

    try:
        prediction = model.predict(input_df)[0]

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_df)[0]
        else:
            probability = None

        if prediction == 1:
            st.success("🎉 Predicted Variety: Kecimen")
            if probability is not None:
                st.write(f"Confidence: {probability[1]*100:.2f}%")
        else:
            st.success("🎉 Predicted Variety: Besni")
            if probability is not None:
                st.write(f"Confidence: {probability[0]*100:.2f}%")

    except Exception as e:
        st.error("Prediction Failed")
        st.code(str(e))