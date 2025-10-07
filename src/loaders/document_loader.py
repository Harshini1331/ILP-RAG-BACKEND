import os
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain.docstore.document import Document

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_all_documents():
    documents = []

    for root, _, files in os.walk(DATA_DIR):
        for file in files:
            path = os.path.join(root, file)
            print(f"📄 Loading file: {path}")

            if file.endswith(".pdf"):
                loader = PyPDFLoader(path)
                loaded_docs = loader.load()
                print(f"✅ Loaded {len(loaded_docs)} pages from PDF.")
                documents.extend(loaded_docs)

            elif file.endswith(".docx"):
                loader = Docx2txtLoader(path)
                loaded_docs = loader.load()
                print(f"✅ Loaded DOCX: {len(loaded_docs)} sections.")
                documents.extend(loaded_docs)

            elif file.endswith(".xlsx"):
                df = pd.read_excel(path)
                text = df.to_string()
                documents.append(Document(page_content=text, metadata={"source": file}))
                print(f"✅ Loaded XLSX: {len(df)} rows.")

            else:
                print(f"⚠️ Skipping unsupported file: {file}")

    print(f"📚 Total documents loaded: {len(documents)}")
    return documents
