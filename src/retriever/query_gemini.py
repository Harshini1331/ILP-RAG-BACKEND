import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ✅ Load environment variables
load_dotenv()

# Support either GEMINI_API_KEY or GOOGLE_API_KEY in .env
API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("❌ GEMINI_API_KEY or GOOGLE_API_KEY not found in environment. Please check your .env file.")

# Ensure downstream libs that read GOOGLE_API_KEY from env see it
os.environ["GOOGLE_API_KEY"] = API_KEY

# Standard vector store path
VECTOR_STORE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "vector_store.faiss"))

# ✅ Load FAISS index
print("📦 Loading FAISS vector store...")
vector_store = FAISS.load_local(
    VECTOR_STORE_PATH,
    GoogleGenerativeAIEmbeddings(model="models/embedding-001"),
    allow_dangerous_deserialization=True
)
retriever = vector_store.as_retriever(search_kwargs={"k": 5})
print("✅ FAISS index loaded successfully!")

# ✅ Define a custom prompt template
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

# ✅ Create Gemini QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=ChatGoogleGenerativeAI(model="models/gemini-2.0-flash"),
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt}
)

# ✅ Main interactive query loop
def main():
    print("\n🤖 ILP Gemini Q&A Chatbot Ready!")
    print("Type 'exit' to quit.\n")

    while True:
        user_query = input("🧑‍💻 You: ")
        if user_query.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break

        result = qa_chain({"query": user_query})
        print("\n💬 Assistant:", result["result"], "\n")


if __name__ == "__main__":
    main()
