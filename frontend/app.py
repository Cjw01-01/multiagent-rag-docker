"""
Streamlit chat frontend for the Multi-Agent RAG Supervisor.
Talks to the FastAPI backend over the Docker network.
"""

import os
import requests
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://backend:8000")

st.set_page_config(page_title="Multi-Agent RAG Chat", page_icon="🤖", layout="centered")
st.title("Multi-Agent RAG Supervisor")
st.caption("Israel–Gaza conflict Q&A powered by a multi-agent system (supervisor → research / math / db / writer)")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question about the Israel–Gaza conflict…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent is thinking…"):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/chat",
                    json={"message": prompt, "reset": True},
                    timeout=120,
                )
                resp.raise_for_status()
                answer = resp.json().get("answer", "No answer received.")
            except requests.exceptions.ConnectionError:
                answer = f"Cannot reach the backend at `{BACKEND_URL}`. Is the backend container running?"
            except Exception as e:
                answer = f"Error: {e}"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

with st.sidebar:
    st.header("About")
    st.markdown(
        "This app sends your question to a **FastAPI backend** running the "
        "LangGraph multi-agent RAG system. Both services run in separate "
        "**Docker containers** connected via a **Docker network**."
    )
    st.markdown("---")
    st.markdown("**Backend:** FastAPI + LangGraph + Gemini")
    st.markdown("**Frontend:** Streamlit")
    if st.button("Check backend health"):
        try:
            r = requests.get(f"{BACKEND_URL}/health", timeout=10)
            st.json(r.json())
        except Exception as e:
            st.error(f"Backend unreachable: {e}")
