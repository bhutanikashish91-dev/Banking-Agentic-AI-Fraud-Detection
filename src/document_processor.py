import json
import logging
from pathlib import Path

import pandas as pd
import pytesseract
from PIL import Image
from docx import Document as DocxDocument

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

# Update this path if Tesseract is installed in a different location.
# Tesseract must be installed separately; pip install pytesseract is not enough.
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".xlsx",
    ".xls",
    ".csv",
    ".json",
    ".png",
    ".jpg",
    ".jpeg",
    ".txt",
    ".docx",
}


# ---------------------------------------------------------------------
# 2. PDF loader
# ---------------------------------------------------------------------

def load_pdf(file_path: Path) -> list[Document]:
    """Extract PDF pages as separate LangChain documents."""
    loader = PyPDFLoader(str(file_path))
    documents = loader.load()

    for document in documents:
        document.metadata["file_type"] = "PDF"
        document.metadata["source"] = str(file_path)

    return documents


# ---------------------------------------------------------------------
# 3. Excel loader
# ---------------------------------------------------------------------

def load_excel(file_path: Path) -> list[Document]:
    """Extract each worksheet row as a separate LangChain document."""
    documents = []

    # Reads every worksheet. dtype=str preserves values as text.
    sheets = pd.read_excel(
        file_path,
        sheet_name=None,
        dtype=str
    )

    for sheet_name, dataframe in sheets.items():
        dataframe = dataframe.fillna("")

        for index, row in dataframe.iterrows():
            row_data = [
                f"{column}: {value}"
                for column, value in row.items()
            ]

            # Assumes the first Excel row contains column headers.
            excel_row_number = int(index) + 2

            content = (
                f"Excel File: {file_path.name}\n"
                f"Sheet: {sheet_name}\n"
                f"Row: {excel_row_number}\n"
                + "\n".join(row_data)
            )

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": str(file_path),
                        "file_type": "EXCEL",
                        "sheet": str(sheet_name),
                        "row": excel_row_number,
                    },
                )
            )

    return documents


# ---------------------------------------------------------------------
# 4. CSV loader
# ---------------------------------------------------------------------

def load_csv(file_path: Path) -> list[Document]:
    """Extract each CSV data row as a separate LangChain document."""
    documents = []

    dataframe = pd.read_csv(
        file_path,
        dtype=str,
        keep_default_na=False
    )

    for index, row in dataframe.iterrows():
        row_data = [
            f"{column}: {value}"
            for column, value in row.items()
        ]

        # Assumes the first CSV row contains column headers.
        csv_row_number = int(index) + 2

        content = (
            f"CSV File: {file_path.name}\n"
            f"Row: {csv_row_number}\n"
            + "\n".join(row_data)
        )

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": str(file_path),
                    "file_type": "CSV",
                    "row": csv_row_number,
                },
            )
        )

    return documents


# ---------------------------------------------------------------------
# 5. JSON loader
# ---------------------------------------------------------------------

def load_json(file_path: Path) -> list[Document]:
    """Load a JSON file as one formatted text document."""
    with file_path.open("r", encoding="utf-8") as file:
        json_data = json.load(file)

    content = json.dumps(
        json_data,
        indent=2,
        ensure_ascii=False
    )

    return [
        Document(
            page_content=content,
            metadata={
                "source": str(file_path),
                "file_type": "JSON",
            },
        )
    ]


# ---------------------------------------------------------------------
# 6. Image loader using OCR
# ---------------------------------------------------------------------

def load_image(file_path: Path) -> list[Document]:
    """Extract visible text from an image using Tesseract OCR."""
    with Image.open(file_path) as image:
        extracted_text = pytesseract.image_to_string(image)

    if not extracted_text.strip():
        logger.warning(
            "No readable text found in image: %s",
            file_path.name
        )
        return []

    return [
        Document(
            page_content=extracted_text.strip(),
            metadata={
                "source": str(file_path),
                "file_type": "IMAGE",
                "image_name": file_path.name,
                "ocr_engine": "Tesseract",
            },
        )
    ]


# ---------------------------------------------------------------------
# 7. TXT loader
# ---------------------------------------------------------------------

def load_txt(file_path: Path) -> list[Document]:
    """Read a UTF-8 text file."""
    content = file_path.read_text(encoding="utf-8")

    if not content.strip():
        logger.warning("Text file is empty: %s", file_path.name)
        return []

    return [
        Document(
            page_content=content,
            metadata={
                "source": str(file_path),
                "file_type": "TXT",
            },
        )
    ]


# ---------------------------------------------------------------------
# 8. DOCX loader
# ---------------------------------------------------------------------

def load_docx(file_path: Path) -> list[Document]:
    """Extract paragraphs and tables from a Word document."""
    word_document = DocxDocument(str(file_path))
    content = []

    for paragraph in word_document.paragraphs:
        if paragraph.text.strip():
            content.append(paragraph.text)

    for table_number, table in enumerate(
        word_document.tables,
        start=1
    ):
        content.append(f"\nTable {table_number}")

        for row in table.rows:
            values = [cell.text for cell in row.cells]
            content.append(" | ".join(values))

    extracted_content = "\n".join(content).strip()

    if not extracted_content:
        logger.warning("No readable text found in DOCX: %s", file_path.name)
        return []

    return [
        Document(
            page_content=extracted_content,
            metadata={
                "source": str(file_path),
                "file_type": "DOCX",
            },
        )
    ]


# ---------------------------------------------------------------------
# 9. Universal single-file loader
# ---------------------------------------------------------------------

def load_single_file(file_path: Path) -> list[Document]:
    """Select the correct loader based on the file extension."""
    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    if extension in {".xlsx", ".xls"}:
        return load_excel(file_path)

    if extension == ".csv":
        return load_csv(file_path)

    if extension == ".json":
        return load_json(file_path)

    if extension in {".png", ".jpg", ".jpeg"}:
        return load_image(file_path)

    if extension == ".txt":
        return load_txt(file_path)

    if extension == ".docx":
        return load_docx(file_path)

    logger.warning("Unsupported file: %s", file_path.name)
    return []


# ---------------------------------------------------------------------
# 10. Load all supported documents from a folder
# ---------------------------------------------------------------------

def load_documents(folder="data/banking_documents") -> list[Document]:
    """
    Recursively load supported files from a folder.

    Returns a list of LangChain Document objects. Each document contains
    extracted text in page_content and source details in metadata.
    """
    folder_path = Path(folder)

    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    if not folder_path.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder_path}")

    files = sorted(
        file_path
        for file_path in folder_path.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        raise ValueError(
            f"No supported documents found in: {folder_path}"
        )

    documents = []
    failed_files = []

    for file_path in files:
        try:
            logger.info("Processing: %s", file_path.name)
            extracted_documents = load_single_file(file_path)
            documents.extend(extracted_documents)

            if not extracted_documents:
                logger.warning(
                    "No text extracted from: %s",
                    file_path.name
                )

        except Exception as error:
            failed_files.append(file_path.name)
            logger.exception(
                "Failed to process %s: %s",
                file_path.name,
                error
            )

    if not documents:
        raise ValueError(
            "No readable content was extracted from the supported files. "
            "Check the file formats, file contents and required dependencies."
        )

    logger.info("Files discovered: %s", len(files))
    logger.info("Files that failed: %s", len(failed_files))
    logger.info("Total extracted document records: %s", len(documents))

    return documents


# ---------------------------------------------------------------------
# 11. Split documents into chunks for embedding and retrieval
# ---------------------------------------------------------------------

def split_documents(documents: list[Document]) -> list[Document]:
    """Split extracted documents into overlapping text chunks."""
    if not documents:
        raise ValueError("No documents were supplied for splitting.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index

    logger.info("Total generated chunks: %s", len(chunks))
    return chunks


# ---------------------------------------------------------------------
# 12. Optional standalone test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    extracted_documents = load_documents()
    document_chunks = split_documents(extracted_documents)

    print("\nExtracted document records:", len(extracted_documents))
    print("Generated chunks:", len(document_chunks))

    if document_chunks:
        print("\nFirst chunk:")
        print(document_chunks[0].page_content)
        print("\nFirst chunk metadata:")
        print(document_chunks[0].metadata)
     