import os
from dotenv import load_dotenv
import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

st.title("AI Document Chatbot 📄")

# Model setup
llm = ChatOpenAI(model="gpt-4.1-nano", api_key=api_key)
embeddings = OpenAIEmbeddings(api_key=api_key)

# PDF load karo
@st.cache_resource
def load_pdf():
    loader = PyPDFLoader("restaurant.pdf")
    documents = loader.load()
    splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    chunks = splitter.split_documents(documents)
    vectorstore = Chroma.from_documents(chunks, embeddings)
    return vectorstore.as_retriever()

retriever = load_pdf()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Messages display
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# User input
user_input = st.chat_input("Ask anything about the document...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.chat_message("user").write(user_input)

    docs = retriever.invoke(user_input)
    context = "\n".join([doc.page_content for doc in docs])

    response = llm.invoke(f"Context: {context}\n\nQuestion: {user_input}")

    st.session_state.messages.append({"role": "assistant", "content": response.content})
    st.chat_message("assistant").write(response.content)