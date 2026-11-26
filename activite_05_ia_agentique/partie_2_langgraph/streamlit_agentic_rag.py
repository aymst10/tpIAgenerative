"""Interface du RAG agentique. Lancement : uv run streamlit run streamlit_agentic_rag.py --server.port 8501"""

import streamlit as st

from agentic_rag import poser

st.set_page_config(page_title="Thèse — RAG agentique")
st.title("Thèse de doctorat")
question = st.text_input("Question", "Qui est l'auteur et qui est la directrice de la thèse ?")
if st.button("Demander") and question:
    st.write(poser(question))
