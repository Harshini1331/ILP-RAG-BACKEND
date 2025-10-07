def build_vector_store():
    print("🔍 Loading documents...")
    docs = load_all_documents()
    print(f"📚 Loaded {len(docs)} documents.")

    print("🧠 Generating embeddings...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=API_KEY)

    print("🧠 Generating embeddings...")
    vector_store = FAISS.from_documents(docs, embeddings)

    # ✅ Save FAISS index safely (don’t pickle the grpc channel)
    # ensure target dir exists
    os.makedirs(os.path.dirname(VECTOR_STORE_DIR), exist_ok=True)
    vector_store.save_local(VECTOR_STORE_DIR)
    print(f"✅ Vector store saved to {VECTOR_STORE_DIR}")

if __name__ == "__main__":
    build_vector_store()
import os
import sys
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from src.loaders.document_loader import load_all_documents

load_dotenv()
import os
import sys
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from src.loaders.document_loader import load_all_documents

load_dotenv()

# Support either GEMINI_API_KEY or GOOGLE_API_KEY in .env; prefer GEMINI_API_KEY if set
API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    print("Error: GEMINI_API_KEY or GOOGLE_API_KEY must be set in your environment or .env file.")
    sys.exit(1)

# Ensure downstream libs that read GOOGLE_API_KEY from env see it
os.environ["GOOGLE_API_KEY"] = API_KEY

# Standard vector store path (must match loader/serving code)
VECTOR_STORE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "vector_store.faiss"))


def build_vector_store():
    print("🔍 Loading documents...")
    docs = load_all_documents()
    print(f"📚 Loaded {len(docs)} documents.")

    print("🧠 Generating embeddings...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=API_KEY)

    vector_store = FAISS.from_documents(docs, embeddings)

    # Save FAISS index safely
    os.makedirs(os.path.dirname(VECTOR_STORE_DIR), exist_ok=True)
    vector_store.save_local(VECTOR_STORE_DIR)
    print(f"✅ Vector store saved to {VECTOR_STORE_DIR}")


if __name__ == "__main__":
    build_vector_store()
