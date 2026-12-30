import streamlit as st
from transformers import pipeline


@st.cache_resource  # load the model once, not on every click
def load_model():
    return pipeline("text-classification", model="model")


st.title("Customer Sentiment")
message = st.text_area("Type your message")

if st.button("Check sentiment"):
    if message.strip():
        result = load_model()(message, truncation=True, max_length=128)[0]
        st.subheader(result["label"])
        st.write(f"Confidence: {result['score']:.1%}")
    else:
        st.warning("Please type a message.")
