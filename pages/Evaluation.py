
import streamlit as st
import pandas as pd
from evaluation import run_evaluation
import os

st.set_page_config(page_title="Evaluation", page_icon="📊")

st.title("📊 Evaluation")

if not os.path.exists("data/faq_index.faiss"):
    st.warning("The FAQ index has not been created yet. Please go to the Upload page to upload a CSV file and build the index.")
    st.page_link("pages/Upload.py", label="**Go to Upload**", icon="📤")
else:
    st.write("Upload a validation CSV file to evaluate the performance of the RAG pipeline.")

    validation_file = st.file_uploader("Choose a validation CSV file", type="csv")

    if validation_file is not None:
        try:
            validation_df = pd.read_csv(validation_file)
            if 'questions' in validation_df.columns and 'answers' in validation_df.columns:
                with st.spinner("Running evaluation..."):
                    metrics = run_evaluation(validation_df)
                st.success("Evaluation complete!")
                st.write("### Evaluation Metrics")
                st.json({k: v for k, v in metrics.items() if k != 'wrong_answers'})

                if metrics['wrong_answers']:
                    st.write("### Incorrect Answers")
                    with st.expander("Click to see the details of the incorrect answers"):
                        for item in metrics['wrong_answers']:
                            st.write(f"**Question:** {item['question']}")
                            st.write(f"**Expected Answer:** {item['ground_truth_answer']}")
                            st.write(f"**Generated Answer:** {item['generated_answer']}")
                            st.divider()

            else:
                st.error("Invalid CSV format. Please ensure the file has 'questions' and 'answers' columns.")
        except Exception as e:
            st.error(f"An error occurred: {e}")
