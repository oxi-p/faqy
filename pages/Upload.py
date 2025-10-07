import streamlit as st
import pandas as pd
from ingestion import validate_csv
import os
import json
import subprocess
import time
import shutil

st.set_page_config(page_title="Upload FAQ Data", page_icon="📤")

st.title("📤 Upload FAQ Data")

status_file = "data/indexing_status.json"

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

def get_indexing_status():
    if os.path.exists(status_file):
        with open(status_file, "r") as f:
            try:
                return json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                return {"status": "none"}
    return {"status": "none"}

def process_upload(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file)
        if validate_csv(df):
            data_dir = "data"
            os.makedirs(data_dir, exist_ok=True)
            file_path = os.path.join(data_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            with open(status_file, "w") as f:
                json.dump({"status": "pending", "file_path": file_path}, f)

            # Run indexing in the background
            subprocess.Popen(["python", "run_indexing.py", file_path])
            st.session_state.uploaded_file = None # Clear after processing
            st.rerun()

        else:
            st.error("Invalid CSV format. Please ensure the file has 'questions' and 'answers' columns.")
    except Exception as e:
        st.error(f"An error occurred: {e}")

# Determine the status
status = "no_index" # default
indexing_status = get_indexing_status()

if indexing_status["status"] in ["pending", "indexing"]:
    status = "indexing"
elif indexing_status["status"] == "failed":
    status = "failed"
elif os.path.exists("data/faq_index.faiss"):
    status = "ready"

# Render UI based on status
from retrieval import reload_index

# ... (rest of the file)

if status == "indexing":
    st.info("Indexing is currently in progress. Please wait.")
    with st.spinner("Indexing... This may take a moment."):
        while get_indexing_status()["status"] in ["pending", "indexing"]:
            time.sleep(1)
    reload_index()
    st.rerun()

elif status == "failed":
    st.error(f"Last indexing failed: {indexing_status.get('error')}. You can restart the indexing by uploading a new CSV file.")
    if os.path.exists(status_file):
        os.remove(status_file)
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv", key=f"uploader_{st.session_state.uploader_key}")
    if uploaded_file:
        process_upload(uploaded_file)

elif status == "ready":
    st.success("An index is already present.")
    st.page_link("pages/Chat.py", label="**Go to Chat**", icon="💬")
    
    st.write("---")
    st.write("Or upload a new CSV file to create a new index.")
    
    if "uploaded_file" not in st.session_state:
        st.session_state.uploaded_file = None

    uploaded_file = st.file_uploader("Choose a new CSV file", type="csv", key=f"uploader_{st.session_state.uploader_key}")

    if uploaded_file:
        st.session_state.uploaded_file = uploaded_file

    if st.session_state.uploaded_file:
        st.warning("Uploading a new file will overwrite the existing index. Are you sure you want to continue?")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Yes, overwrite"):
                st.info("Overwriting existing index...")
                # Delete contents of data directory
                data_dir = "data"
                for filename in os.listdir(data_dir):
                    file_path = os.path.join(data_dir, filename)
                    try:
                        if os.path.isfile(file_path) or os.path.islink(file_path):
                            os.unlink(file_path)
                        elif os.path.isdir(file_path):
                            shutil.rmtree(file_path)
                    except Exception as e:
                        st.error(f'Failed to delete {file_path}. Reason: {e}')
                
                process_upload(st.session_state.uploaded_file)
        with col2:
            if st.button("No, cancel"):
                st.info("Upload cancelled.")
                st.session_state.uploaded_file = None
                st.session_state.uploader_key += 1
                st.rerun()

else: # status == "no_index"
    st.info("No index found. Please upload a CSV file to begin.")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv", key=f"uploader_{st.session_state.uploader_key}")
    if uploaded_file:
        process_upload(uploaded_file)
