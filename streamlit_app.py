import streamlit as st
from hybrid_classifier import hybrid_classify

st.set_page_config(
    page_title="Department Auto Classifier",
    page_icon="🏢",
    layout="centered"
)

st.title("🏢 AI Department Auto Classifier")

st.markdown("Ask any company related query and AI will route it to the correct department.")

question = st.text_input("Enter your Question")

if st.button("Classify"):

    if question:
        with st.spinner("Classifying..."):
            dept, source = hybrid_classify(question)

        st.success(f"Department: {dept}")
        st.info(f"Decision Made By: {source}")