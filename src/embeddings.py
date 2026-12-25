
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS


def get_embeddings():

    return OllamaEmbeddings(
        model="nomic-embed-text"
    )


def create_vector_store(chunks):

    embeddings = get_embeddings()

    vector_db = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    vector_db.save_local(
        "vectorstore/banking_faiss"
    )

    print("Vector database created successfully")

    return vector_db


def load_vector_store():

    embeddings = get_embeddings()

    vector_db = FAISS.load_local(
        "vectorstore/banking_faiss",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_db
