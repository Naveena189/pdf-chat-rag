# import streamlit as st
# from pypdf import PdfReader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# from google import genai
# from google.genai import types # Required for config and metadata
# import time

# # --- 1. INITIALIZE SESSION STATE ---
# # This keeps track of your total "bill" since you opened the page
# if "total_in" not in st.session_state:
#     st.session_state.total_in = 0
# if "total_out" not in st.session_state:
#     st.session_state.total_out = 0

# # --- 2. CONFIG & CLIENT ---
# st.set_page_config(page_title="PDF Chat + Token Tracker", layout="wide")

# # Fetch API Key securely
# api_key = st.secrets.get("GEMINI_API_KEY")
# if not api_key:
#     st.error("Missing API Key in .streamlit/secrets.toml")
#     st.stop()

# client = genai.Client(api_key=api_key)
# MODEL_ID = "gemini-2.5-flash" # Current stable 2026 model

# # --- 3. SIDEBAR DASHBOARD ---
# with st.sidebar:
#     st.header("📊 Usage Dashboard")
#     st.metric("Total Input Tokens", f"{st.session_state.total_in:,}")
#     st.metric("Total Output Tokens", f"{st.session_state.total_out:,}")
    
#     # Progress towards 1M token daily/minute limit
#     minute_limit = 250000
#     usage_pct = (st.session_state.total_in + st.session_state.total_out) / minute_limit
#     st.write(f"Minute Budget: {usage_pct:.2%}")
#     st.progress(min(usage_pct, 1.0))

#     if st.button("Reset Session Stats"):
#         st.session_state.total_in = 0
#         st.session_state.total_out = 0
#         st.rerun()

# # --- 4. PDF PROCESSING ---
# st.title("📄 PDF Chat Intelligence")

# uploaded_file = st.file_uploader("Upload PDF", type="pdf")

# @st.cache_resource(show_spinner="Analyzing PDF...")
# def process_pdf(file):
#     reader = PdfReader(file)
#     text = "".join([page.extract_text() or "" for page in reader.pages])
#     splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
#     chunks = splitter.split_text(text)
#     embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
#     return FAISS.from_texts(chunks, embeddings)

# if uploaded_file:
#     vectorstore = process_pdf(uploaded_file)
#     user_query = st.text_input("Ask a question about your document:")

#     if user_query:
#         with st.spinner("Retrieving context..."):
#             docs = vectorstore.similarity_search(user_query, k=3)
#             context = "\n\n".join([d.page_content for d in docs])

#         prompt = f"Context: {context}\n\nQuestion: {user_query}\nAnswer in detail:"

#         with st.spinner("Gemini is calculating..."):
#             try:
#                 # Configuration for full, detailed output
#                 config = types.GenerateContentConfig(
#                     max_output_tokens=2048,
#                     temperature=0.7
#                 )

#                 response = client.models.generate_content(
#                     model=MODEL_ID,
#                     contents=prompt,
#                     config=config
#                 )
                
#                 # --- EXTRACT METADATA ---
#                 usage = response.usage_metadata
#                 st.session_state.total_in += usage.prompt_token_count
#                 st.session_state.total_out += usage.candidates_token_count
                
#                 # --- DISPLAY RESULTS ---
#                 st.subheader("Answer")
#                 st.write(response.text)
                
#                 # Local usage for this specific question
#                 st.caption(f"Last request: {usage.prompt_token_count} in / {usage.candidates_token_count} out")
                
#             except Exception as e:
#                 if "429" in str(e):
#                     st.error("⏳ Rate limit hit. Waiting 30s...")
#                     time.sleep(30)
#                     st.rerun()
#                 else:
#                     st.error(f"Error: {e}")


import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from google import genai
from google.genai import types
import time

# --- 1. SESSION INITIALIZATION ---
if "total_in" not in st.session_state:
    st.session_state.total_in = 0
if "total_out" not in st.session_state:
    st.session_state.total_out = 0

# --- 2. CONFIG & CLIENT ---
st.set_page_config(page_title="Deep PDF Intelligence", layout="wide")
api_key = st.secrets.get("GEMINI_API_KEY")

if not api_key:
    st.error("Please add GEMINI_API_KEY to .streamlit/secrets.toml")
    st.stop()

client = genai.Client(api_key=api_key)
MODEL_ID = "gemini-2.5-flash"  # Most stable 2026 model

# --- 3. SIDEBAR DASHBOARD ---
with st.sidebar:
    st.header("📊 Session Usage")
    st.metric("Total In", f"{st.session_state.total_in:,}")
    st.metric("Total Out", f"{st.session_state.total_out:,}")
    
    if st.button("Clear Cache & Stats"):
        st.cache_resource.clear()
        st.session_state.total_in = 0
        st.session_state.total_out = 0
        st.rerun()

# --- 4. DEEP-SCAN PDF PROCESSING ---
@st.cache_resource(show_spinner="Deep-scanning all pages...")
def process_pdf_deep(file):
    reader = PdfReader(file)
    all_text = ""
    
    # FIX: Explicit loop to ensure every page is appended
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            all_text += f"\n--- PAGE {i+1} ---\n{page_text}"
    
    # REFINED CHUNKING: Higher overlap helps bridge the gaps between pages
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, 
        chunk_overlap=200, 
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_text(all_text)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(chunks, embeddings)
    return vectorstore, len(reader.pages)

# --- 5. MAIN UI ---
st.title("📄 Deep PDF Chat")
uploaded_file = st.file_uploader("Upload your document", type="pdf")

if uploaded_file:
    vectorstore, page_count = process_pdf_deep(uploaded_file)
    st.sidebar.success(f"✅ Successfully read {page_count} pages")

    user_query = st.text_input("Ask a question (even about the last page!):")

    if user_query:
        with st.spinner("Searching through all pages..."):
            # BREADTH SEARCH: k=6 ensures we find matches even if similar text 
            # appears on earlier pages first.
            docs = vectorstore.similarity_search(user_query, k=6)
            context = "\n\n".join([d.page_content for d in docs])

        prompt = f"""Use the following PDF excerpts to answer. 
        If the answer is in a later section, look specifically for those details.
        
        CONTEXT:
        {context}
        
        QUESTION:
        {user_query}
        """

        with st.spinner("Gemini is analyzing..."):
            try:
                config = types.GenerateContentConfig(
                    max_output_tokens=2048,
                    temperature=0.3 # Lower temperature = more factual accuracy
                )

                response = client.models.generate_content(
                    model=MODEL_ID,
                    contents=prompt,
                    config=config
                )
                
                # Update Token Metrics
                usage = response.usage_metadata
                st.session_state.total_in += usage.prompt_token_count
                st.session_state.total_out += usage.candidates_token_count
                
                # Output
                st.subheader("💡 Answer")
                st.markdown(response.text)
                
                with st.expander("🔍 See Source Chunks (The data sent to Gemini)"):
                    st.write(context)
                    
            except Exception as e:
                if "429" in str(e):
                    st.warning("Rate limit hit. Auto-retrying in 25s...")
                    time.sleep(25)
                    st.rerun()
                else:
                    st.error(f"Error: {e}")