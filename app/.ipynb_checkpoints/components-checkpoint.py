import streamlit as st


def show_prediction(result):
    st.subheader("Prediction Result")
    st.write(f"Class: {result['label']}")
    st.write(f"Confidence: {result['confidence']:.2f}")