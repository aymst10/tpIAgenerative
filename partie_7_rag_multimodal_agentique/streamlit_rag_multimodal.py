from pathlib import Path
import tempfile

import streamlit as st

from rag_multimodal_core import OLLAMA_MODEL, rag


st.set_page_config(page_title="RAG multimodal agentique", layout="wide")
st.title("RAG multimodal agentique")

st.write(
    "Cette interface interroge l'index Chroma construit dans le notebook, "
    "puis génère une réponse avec un modèle open source local via Ollama."
)

question = st.text_area(
    "Question",
    value="Explique l'architecture du Transformer en citant les sources.",
)
type_resultat = st.selectbox(
    "Type de sources",
    options=["tous", "texte", "image"],
    index=0,
)
k = st.slider("Nombre de sources", min_value=1, max_value=12, value=6)
model = st.text_input("Modèle Ollama", value=OLLAMA_MODEL)
image = st.file_uploader(
    "Image de requête optionnelle",
    type=["png", "jpg", "jpeg", "webp"],
)

if st.button("Lancer le RAG"):
    image_path = None
    tmp_path = None

    try:
        if image is not None:
            suffix = Path(image.name).suffix or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(image.read())
                tmp_path = Path(tmp.name)
                image_path = tmp_path

        filtre = None if type_resultat == "tous" else type_resultat
        sortie = rag(
            question=question,
            k=k,
            type_resultat=filtre,
            image_requete=image_path,
            model=model,
        )

        st.subheader("Réponse")
        st.write(sortie["reponse"])

        st.subheader("Sources")
        for source in sortie["sources"]:
            st.markdown(
                f"**[{source['reference']}]** {source['pdf']} "
                f"- page {source['page']} - {source['type']} "
                f"- similarité {source['similarite']:.3f}"
            )
            if source["type"] == "texte":
                st.write(source["contenu"])
            else:
                path = Path(source["source"])
                if path.is_file():
                    st.image(str(path), caption=path.name)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
