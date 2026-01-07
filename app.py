import streamlit as st
import os
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import google.generativeai as genai

# --- API KEY CONFIGURATION ---

if "GOOGLE_API_KEY" in st.secrets:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
    genai.configure(api_key=st.secrets["GOOGLE_API_KEY"])
else:
    
    st.warning("Please configure your API Key in Streamlit Secrets.")

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="PDF Chat Assistant",
    layout="wide"
)

# --- 1. LOAD MODEL (Cached) ---
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

embeddings = load_embedding_model()

# --- HELPER: Find Model ---
def get_working_model_name():
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                if 'flash' in m.name or 'pro' in m.name:
                    return m.name
        return 'gemini-pro'
    except:
        return 'gemini-1.5-flash'

# --- SESSION STATE MANAGEMENT ---
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "last_uploaded_file" not in st.session_state:
    st.session_state.last_uploaded_file = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- SIDEBAR ---
with st.sidebar:
    st.header("Settings")
    
    # 1. The Reset Button
    if st.button("Reset / New File", use_container_width=True):
        st.session_state.vector_store = None
        st.session_state.last_uploaded_file = None
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    
    # 2. File Uploader
    uploaded_file = st.file_uploader("Upload your PDF", type="pdf")
    
    # 3. Model Status Info
    valid_model = get_working_model_name()
    st.caption(f"Running on: {valid_model}")
    st.caption("Powered by Google Gemini & LangChain")

# --- MAIN APP UI ---
st.title("PDF Chat Assistant")
st.markdown("Upload a document and ask questions. The AI will answer based strictly on your file.")

# --- LOGIC: PROCESS PDF ---
if uploaded_file is not None:
    
    # Check if this is a NEW file
    if st.session_state.last_uploaded_file != uploaded_file.name:
        with st.spinner("Reading and analyzing your document..."):
            # A. Read PDF
            pdf_reader = PdfReader(uploaded_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()

            # B. Split Text
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=2000,
                chunk_overlap=300
            )
            chunks = text_splitter.split_text(text)

            # C. Create Vector Store
            st.session_state.vector_store = FAISS.from_texts(chunks, embeddings)
            st.session_state.last_uploaded_file = uploaded_file.name
            
        st.toast("Document processed successfully!")

# --- CHAT INTERFACE ---
if st.session_state.vector_store is not None:
    
    # 1. Display Chat History
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # 2. User Input Field
    if prompt := st.chat_input("Ask something about your PDF..."):
        
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        # 3. Generate Answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Retrieve Context
                docs = st.session_state.vector_store.similarity_search(prompt)
                context_text = "\n\n".join([doc.page_content for doc in docs])
                
                # Construct Prompt
                full_prompt = f"""
                You are a helpful AI assistant. Answer the question strictly based on the context below.
                If the answer is not in the context, say "I cannot find the answer in this document."
                
                Context:
                {context_text}
                
                Question: 
                {prompt}
                """
                
                # Call Gemini
                clean_model_name = valid_model.replace("models/", "")
                model = genai.GenerativeModel(clean_model_name)
                response = model.generate_content(full_prompt)
                
                st.write(response.text)
                
                # Add assistant message to history
                st.session_state.chat_history.append({"role": "assistant", "content": response.text})

elif uploaded_file is None:
    st.info("Please upload a PDF file from the sidebar to get started.")