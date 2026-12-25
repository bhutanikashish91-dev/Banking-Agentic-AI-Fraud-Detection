
import streamlit as st

from src.rag_engine import (
    build_database,
    get_database,
    ask_question
)

st.set_page_config(
    page_title="Banking AI Research",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Banking Research Intelligence")

st.write(
    "Local RAG chatbot powered by "
    "LangChain, Ollama and FAISS."
)

if "vector_db" not in st.session_state:

    st.session_state.vector_db = None


if st.button("Process Banking Documents"):

    try:

        with st.spinner("Processing PDFs..."):

            st.session_state.vector_db = build_database()

        st.success("Knowledge base created!")

    except Exception as e:

        st.error(str(e))


question = st.text_input(
    "Ask your banking research question"
)

if st.button("Ask AI"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:

            if st.session_state.vector_db is None:

                st.session_state.vector_db = get_database()

            with st.spinner("Generating answer..."):

                result = ask_question(
                    question,
                    st.session_state.vector_db
                )

            st.subheader("AI Answer")

            st.write(result["answer"])

            st.subheader("Supporting Sources")

            for source in result["sources"]:

                st.markdown(
                    f"**Document:** {source['document']}"
                )

                st.write(
                    f"**Page:** {source['page']}"
                )

                st.caption(source["content"])

        except Exception as e:

            st.error(str(e))
