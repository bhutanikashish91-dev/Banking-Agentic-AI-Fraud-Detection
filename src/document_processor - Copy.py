
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(folder="data/banking_documents"):

    documents = []

    pdf_files = list(Path(folder).glob("*.pdf"))

    if not pdf_files:
        raise ValueError(
            "No PDF files found in banking_documents folder"
        )

    for pdf in pdf_files:

        print(f"Reading: {pdf.name}")

        loader = PyPDFLoader(str(pdf))

        pages = loader.load()

        documents.extend(pages)

    print("Total pages:", len(documents))

    return documents


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=75
    )

    chunks = splitter.split_documents(documents)

    print("Total chunks:", len(chunks))

    return chunks
