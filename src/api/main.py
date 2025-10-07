from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from fastapi.middleware.cors import CORSMiddleware

# Load environment variables
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# FastAPI app
app = FastAPI(title="ILP RAG Career Chatbot API")

# Enable CORS (for Cursor/React/Flutter apps)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or restrict to your app domain later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

load_dotenv()

# Support either GEMINI_API_KEY or GOOGLE_API_KEY
API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is required in environment")

os.environ["GOOGLE_API_KEY"] = API_KEY

# Load FAISS index once at startup
VECTOR_STORE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "vector_store.faiss"))
print("📦 Loading FAISS vector store...")
vector_store = FAISS.load_local(
    VECTOR_STORE_PATH,
    GoogleGenerativeAIEmbeddings(model="models/embedding-001"),
    allow_dangerous_deserialization=True
)
retriever = vector_store.as_retriever(search_kwargs={"k": 5})
print("✅ FAISS index loaded successfully!")

# Prompt template
prompt_template = """
You are an intelligent assistant for ILP (India Literacy Project).
Use the provided context to accurately and concisely answer the user's question.

If the answer is not found in the context, respond with:
"I’m sorry, I couldn’t find that information in the available documents."

Context:
{context}

Question:
{question}

Answer:
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

qa_chain = RetrievalQA.from_chain_type(
    llm=ChatGoogleGenerativeAI(model="models/gemini-2.0-flash"),
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt}
)

# Request model
class QueryRequest(BaseModel):
    query: str

# API route
@app.post("/query")
def query_rag(request: QueryRequest):
    try:
        result = qa_chain.invoke({"query": request.query})
        return {"answer": result["result"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
