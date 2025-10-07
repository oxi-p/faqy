
import streamlit as st
from chat import get_answer
import os

st.set_page_config(page_title="Chat", page_icon="💬")

st.title("💬 Chat")

# Check if the index file exists
if not os.path.exists("data/faq_index.faiss"):
    st.warning("The FAQ index has not been created yet. Please go to the Upload page to upload a CSV file and build the index.")
    st.page_link("pages/Upload.py", label="**Go to Upload**", icon="📤")
else:
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Sidebar options
    st.sidebar.title("Options")
    show_context = st.sidebar.checkbox("Show retrieved context (confidence score)")

    # React to user input
    if prompt := st.chat_input("Ask a question"):
        # Display user message in chat message container
        st.chat_message("user").markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.spinner("Thinking..."):
            result = get_answer(prompt)

        if result:
            answer, score = result
            response = f"{answer}"
            if show_context:
                response += f"\n\n*(Confidence: {score:.2f})*"
        else:
            response = "I couldn't find an answer to your question."

        # Display assistant response in chat message container
        with st.chat_message("assistant"):
            st.markdown(response)
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

