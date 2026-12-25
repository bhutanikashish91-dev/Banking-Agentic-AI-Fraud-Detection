from document_loader import (
    load_documents,
    split_documents
)

# Load all supported files

documents = load_documents(
    "data/banking_documents"
)

print("\nTotal extracted records:", len(documents))

# Split documents into chunks

chunks = split_documents(documents)

print("\nTotal chunks:", len(chunks))

# Display first extracted document

print("\nFIRST DOCUMENT")

print(documents[0].page_content)

print("\nFIRST DOCUMENT METADATA")

print(documents[0].metadata)

# Display first chunk

print("\nFIRST CHUNK")

print(chunks[0].page_content)

print("\nFIRST CHUNK METADATA")

print(chunks[0].metadata)