"""Guichet SAV. Lancement : uv run streamlit run streamlit_sav.py --server.port 8502"""

import streamlit as st

from sav_graph import poser

st.set_page_config(page_title="SAV PX200")
st.title("Service après-vente")
demande = st.text_area(
    "Demande",
    "La photo img_px200_01 montre un voyant orange qui clignote.",
)
if st.button("Envoyer") and demande.strip():
    resultat = poser(demande)
    st.write(" → ".join(resultat["trace"]))
    st.write(resultat["reponse"])
