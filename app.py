
import os
import shutil
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama


# -----------------------------
# CONFIGURATION
# -----------------------------

DATA_PATH = "documents"
DB_PATH = "chroma_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2:1b"

os.makedirs(DATA_PATH, exist_ok=True)


# -----------------------------
# LOAD PDF AND TXT DOCUMENTS
# -----------------------------

def load_documents():

    documents = []

    if not os.path.exists(DATA_PATH):
        return documents

    for filename in os.listdir(DATA_PATH):

        file_path = os.path.join(DATA_PATH, filename)

        if not os.path.isfile(file_path):
            continue

        # Skip empty files
        if os.path.getsize(file_path) == 0:
            continue

        try:

            if filename.lower().endswith(".pdf"):

                loader = PyPDFLoader(file_path)
                loaded_docs = loader.load()

            elif filename.lower().endswith(".txt"):

                loader = TextLoader(
                    file_path,
                    encoding="utf-8"
                )
                loaded_docs = loader.load()

            else:
                continue

            documents.extend(loaded_docs)

        except Exception as e:
            st.warning(f"Could not load {filename}: {e}")

    return documents


# -----------------------------
# CREATE VECTOR DATABASE
# -----------------------------

def create_vector_database():

    documents = load_documents()

    if not documents:
        st.error(
            "No valid PDF or TXT documents found. "
            "Please upload documents first."
        )
        return None

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        st.error("No text chunks were created.")
        return None

    # Load embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    # Remove old database to avoid duplicate chunks
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    # Create Chroma vector database
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    return vectorstore


# -----------------------------
# LOAD EXISTING VECTOR DATABASE
# -----------------------------

def load_vector_database():

    if not os.path.exists(DB_PATH):
        return None

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    try:
        vectorstore = Chroma(
            persist_directory=DB_PATH,
            embedding_function=embeddings
        )
        return vectorstore

    except Exception as e:
        st.error(f"Could not load vector database: {e}")
        return None


# -----------------------------
# GENERATE ANSWER USING OLLAMA
# -----------------------------

def get_answer(question, vectorstore):

    if vectorstore is None:
        return "Please process your documents first.", []

    # Find relevant document chunks
    relevant_docs = vectorstore.similarity_search(
        question,
        k=3
    )

    if not relevant_docs:
        return "The answer was not found in the uploaded documents.", []

    # Combine retrieved context
    context = "\n\n".join(
        [
            doc.page_content
            for doc in relevant_docs
        ]
    )

    # Create prompt
    prompt = f"""
You are a College Student Document Assistant.

Answer the student's question using ONLY the information
provided in the context below.

If the answer is not available in the context, clearly say:
"I could not find this information in the uploaded documents."

Do not make up information.

Context:
{context}

Student Question:
{question}

Answer:
"""

    # Load Ollama model
    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0
    )

    # Generate response
    response = llm.invoke(prompt)

    return response.content, relevant_docs


# -----------------------------
# STREAMLIT USER INTERFACE
# -----------------------------

st.set_page_config(
    page_title="College Student Document Assistant",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 College Student Document Assistant")

st.write(
    "Upload college documents and ask questions "
    "about admission, attendance, examinations, fees, "
    "and college guidelines."
)

st.sidebar.header("📁 Document Management")

# Upload documents
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if uploaded_files:

    for uploaded_file in uploaded_files:

        file_path = os.path.join(
            DATA_PATH,
            uploaded_file.name
        )

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

    st.sidebar.success("Documents uploaded successfully!")


# Display available documents
st.sidebar.subheader("Uploaded Documents")

if os.path.exists(DATA_PATH):

    files = [
        f for f in os.listdir(DATA_PATH)
        if f.lower().endswith((".pdf", ".txt"))
        and os.path.getsize(os.path.join(DATA_PATH, f)) > 0
    ]

    if files:
        for file in files:
            st.sidebar.write("📄 " + file)
    else:
        st.sidebar.info("No documents available.")


# Process documents button
if st.sidebar.button("🔄 Process Documents", use_container_width=True):

    with st.spinner("Processing documents and creating vector database..."):

        try:
            vectorstore = create_vector_database()

            if vectorstore is not None:

                st.session_state.vectorstore = vectorstore

                st.sidebar.success(
                    "Documents processed successfully!"
                )

        except Exception as e:
            st.error(f"Processing error: {e}")


# Load existing vector database if available
if "vectorstore" not in st.session_state:

    existing_db = load_vector_database()

    if existing_db is not None:
        st.session_state.vectorstore = existing_db


# -----------------------------
# QUESTION AND ANSWER SECTION
# -----------------------------

st.divider()

st.subheader("💬 Ask Your Question")

question = st.text_input(
    "Enter your question:",
    placeholder="Example: What is the minimum attendance required?"
)

if st.button("Get Answer"):

    if not question.strip():

        st.warning("Please enter a question.")

    elif "vectorstore" not in st.session_state:

        st.warning(
            "Please upload documents and click "
            "'Process Documents' first."
        )

    else:

        with st.spinner("Searching documents and generating answer..."):

            try:

                answer, sources = get_answer(
                    question,
                    st.session_state.vectorstore
                )

                st.subheader("🤖 Answer")

                st.write(answer)

                st.subheader("📚 Sources")

                if sources:

                    for i, doc in enumerate(sources, start=1):

                        source = doc.metadata.get(
                            "source",
                            "Unknown source"
                        )

                        page = doc.metadata.get(
                            "page",
                            None
                        )

                        st.write(f"**Source {i}:** {os.path.basename(source)}")

                        if page is not None:
                            st.write(f"Page: {page + 1}")

                        with st.expander(f"View source {i} content"):
                            st.write(doc.page_content)

            except Exception as e:

                st.error(f"Error generating answer: {e}")


# -----------------------------
# FOOTER
# -----------------------------

st.divider()

st.caption(
    "College Student Document Assistant | "
    "Powered by LangChain, ChromaDB, HuggingFace and Ollama"
)
