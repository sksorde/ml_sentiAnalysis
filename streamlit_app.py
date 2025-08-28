import streamlit as st
from transformers import pipeline
import json

# Load model (cached so it doesn’t reload every run)
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis")

classifier = load_model()

st.title("🚀 AI Hackathon Demo (Streamlit Cloud)")

text = st.text_input("Enter text:")

if st.button("Analyze"):
    try:
        result = classifier(text)[0]
        st.success(f"Label: {result['label']} | Score: {result['score']:.2f}")
    except:
        st.warning("⚠️ Model failed, using fallback.")

        with open("data/sample_inputs.json", "r") as f:
            fallback_data = json.load(f)

        if text in fallback_data:
            result = fallback_data[text]
            st.info(f"[Fallback] Label: {result['label']} | Score: {result['score']:.2f}")
        else:
            st.info("No fallback available.")
