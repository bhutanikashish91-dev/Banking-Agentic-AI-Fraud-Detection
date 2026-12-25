from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate

from src.document_processor import load_documents, split_documents


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

# Run Streamlit from the project root so these paths resolve correctly.
DOCUMENT_FOLDER = Path("data/banking_documents")
VECTORSTORE_FOLDER = Path("vectorstore/banking_faiss")

# These names must match models installed in your local Ollama instance.
EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen2.5:1.5b"

RETRIEVAL_K = 4


# ---------------------------------------------------------------------
# Model initialisation
# ---------------------------------------------------------------------

def get_embeddings() -> OllamaEmbeddings:
    """Create the local embedding model used by FAISS."""
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def get_llm() -> ChatOllama:
    """Create the local Qwen chat model."""
    return ChatOllama(
        model=CHAT_MODEL,
        temperature=0
    )


# ---------------------------------------------------------------------
# Build and save the FAISS knowledge base
# ---------------------------------------------------------------------

def build_database():
    """
    Read all supported files from DOCUMENT_FOLDER, split their content,
    create embeddings, and save a new FAISS index.

    Returns:
        FAISS: The in-memory vector database, ready for retrieval.
    """
    documents = load_documents(str(DOCUMENT_FOLDER))

    if not documents:
        raise ValueError(
            "No documents were extracted. Upload readable files first."
        )

    chunks = split_documents(documents)

    if not chunks:
        raise ValueError(
            "Document extraction succeeded, but no text chunks were generated."
        )

    embeddings = get_embeddings()

    # Create a fresh index from all files currently in the document folder.
    vector_db = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    VECTORSTORE_FOLDER.mkdir(parents=True, exist_ok=True)

    vector_db.save_local(str(VECTORSTORE_FOLDER))

    return vector_db


# ---------------------------------------------------------------------
# Load an existing FAISS knowledge base
# ---------------------------------------------------------------------

def get_database():
    """
    Load the previously saved FAISS index.

    Only load an index created by this application or another trusted source.
    """
    index_file = VECTORSTORE_FOLDER / "index.faiss"
    metadata_file = VECTORSTORE_FOLDER / "index.pkl"

    if not index_file.exists() or not metadata_file.exists():
        raise FileNotFoundError(
            "FAISS knowledge base was not found. "
            "Go to Banking Research and click 'Process Banking Documents' first."
        )

    embeddings = get_embeddings()

    # FAISS uses pickle for its docstore metadata. Enable this only for an
    # index created by this trusted application; never load an untrusted index.
    return FAISS.load_local(
        str(VECTORSTORE_FOLDER),
        embeddings,
        allow_dangerous_deserialization=True
    )


# ---------------------------------------------------------------------
# Source formatting
# ---------------------------------------------------------------------

def _format_source(document: Any) -> dict:
    """Convert LangChain metadata into the structure expected by app.py."""
    metadata = document.metadata or {}

    source_path = str(metadata.get("source", "Unknown source"))
    source_name = Path(source_path).name

    file_type = str(metadata.get("file_type", "")).upper()
    page_value = metadata.get("page")

    # PyPDFLoader commonly stores page numbers as zero-based integers.
    # Convert them to human-readable page numbers for the UI.
    if page_value is not None:
        try:
            page_label = int(page_value) + 1
        except (TypeError, ValueError):
            page_label = page_value
    else:
        page_label = metadata.get("row", "N/A")

    location_parts = []
    if metadata.get("sheet"):
        location_parts.append(f"Sheet: {metadata['sheet']}")
    if metadata.get("row") is not None:
        location_parts.append(f"Row: {metadata['row']}")
    if page_value is not None:
        location_parts.append(f"Page: {page_label}")

    location = " | ".join(location_parts) if location_parts else file_type or "Document"

    return {
        "document": source_name,
        "page": location,
        "content": document.page_content,
        "source": source_path,
        "file_type": file_type
    }


# ---------------------------------------------------------------------
# RAG question answering
# ---------------------------------------------------------------------

def ask_question(question: str, vector_db=None) -> dict:
    """
    Retrieve relevant chunks from FAISS and ask Qwen to answer using
    only the retrieved context.

    Args:
        question: User's banking research question.
        vector_db: Optional already-loaded FAISS database.

    Returns:
        A dictionary containing:
            answer: Generated response.
            sources: List of retrieved source records for Streamlit.
    """
    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    if vector_db is None:
        vector_db = get_database()

    # Retrieve the most relevant document chunks.
    retrieved_documents = vector_db.similarity_search(
        question.strip(),
        k=RETRIEVAL_K
    )

    if not retrieved_documents:
        return {
            "answer": (
                "I could not find relevant information in the uploaded "
                "banking documents. Please upload or process relevant sources."
            ),
            "sources": []
        }

    context_sections = []
    for index, document in enumerate(retrieved_documents, start=1):
        source = _format_source(document)
        context_sections.append(
            f"[Source {index}: {source['document']} | {source['page']}]\n"
            f"{document.page_content}"
        )

    context = "\n\n".join(context_sections)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a banking research assistant for an academic prototype.

Answer the user's question using only the supplied document context.
Do not invent RBI rules, banking policies, statistics, dates, or facts.
If the context does not contain enough information, clearly say so.
Distinguish facts stated in the documents from any interpretation.
When useful, refer to the source names and page, sheet, or row details
included in the context.

This system is for research and education, not for actual lending,
compliance, or fraud decisions.
"""
            ),
            (
                "human",
                """
Document context:
{context}

User question:
{question}

Provide a clear, structured answer. Mention the supporting source
names and available page, sheet, or row references.
"""
            )
        ]
    )

    llm = get_llm()
    chain = prompt | llm

    response = chain.invoke(
        {
            "context": context,
            "question": question.strip()
        }
    )

    answer = response.content
    if isinstance(answer, list):
        # Handle chat models that return content blocks.
        answer = "\n".join(
            str(block.get("text", block)) if isinstance(block, dict)
            else str(block)
            for block in answer
        )

    return {
        "answer": str(answer),
        "sources": [
            _format_source(document)
            for document in retrieved_documents
        ]
    }
