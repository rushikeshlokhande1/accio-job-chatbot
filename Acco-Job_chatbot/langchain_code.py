from langchain_google_genai import GoogleGenerativeAI
from langchain_community.document_loaders import CSVLoader
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]

# Set LLM
llm = GoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.2
)

# Always save FAISS index in the same folder as app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
vecter_db_file_path = os.path.join(BASE_DIR, "faiss_index")

# Embeddings (explicit model name to avoid warning)
embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-base")

def create_vecter_dv():
    loader = CSVLoader(file_path=os.path.join(BASE_DIR, "acco.csv"))
    data = loader.load()
    Vector_db = FAISS.from_documents(data, embeddings)
    Vector_db.save_local(vecter_db_file_path)
    print("✅ FAISS index created and saved!")

def get_qa_chain():
    prompt_template = """
    Given the following context and a question, generate an answer based on this context only.
    In the answer, try to provide as much text as possible from the "response" section in the source document context.
    Keep the answer simple. 
    If the answer is not present in the context, reply with: "I don't know the answer."
    Context: {context}
    ---
    Question: {question}
    """
    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    retriever = FAISS.load_local(
        vecter_db_file_path, embeddings, allow_dangerous_deserialization=True
    ).as_retriever()

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        input_key="question",
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    return chain


if __name__ == "__main__":
    # Check if FAISS index exists, otherwise create it
    if not os.path.exists(vecter_db_file_path):
        print("⚠️ FAISS index not found. Creating one...")
        create_vecter_dv()

    chain = get_qa_chain()
    response = chain({"question": "Do you offer java full stack course"})
    print("🤖 Answer:", response["result"])
