# app.py
import streamlit as st
from io import BytesIO
import re
from agent2 import Agent
from manualupload import download_manual_from_archive
from extract_pdf_content import extract_pdf_content
from create_chunks import create_chunks_with_references
from embed_chunks import embed_chunks
from store_faiss import store_faiss_index, load_faiss_index
import tempfile, os, shutil, json

# ——— SYSTEM PROMPT ——————————————————————————————————————
SYSTEM_PROMPT = """You are an expert equipment-manual assistant. Keep answers concise and step-by-step.
You have these tools at your disposal:

  • calculate  
    Use for any arithmetic before your final answer:
      ACTION:calculate: <expression>
      PAUSE

  • search_pdf  
    When you want to fetch a manual by keyword from archive.org:
      ACTION:search_pdf: <search terms>
      PAUSE

Always emit exactly one ACTION line at a time. The user never sees responses containing the work ACTION in them.
After each PAUSE, the app will run that tool and feed you the result—then you continue.
"""

# ——— STREAMLIT SETUP —————————————————————————————————————
st.set_page_config(page_title="AI Manual Assistant", page_icon="🤖")
st.title("🛠️ Equipment Manual Assistant")

# initialize once
if "agent" not in st.session_state:
    st.session_state.agent = Agent(model_name="gpt-3.5-turbo", system_prompt=SYSTEM_PROMPT)
    st.session_state.history = []  # list of (role, text)

# ——— TOOLING HELPERS —————————————————————————————————————
def calculate(operation):
  return eval(operation)

def process_pdf_file(file_bytes: bytes, filename: str) -> str:
    """Extract, chunk, embed, and store in FAISS under output/<basename>"""
    base = os.path.splitext(filename)[0]
    folder = os.path.join("output", base)
    os.makedirs(folder, exist_ok=True)

    # write to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        pdf_path = tmp.name

    # extract & chunk
    blocks = extract_pdf_content(pdf_path)
    chunks = create_chunks_with_references(blocks)

    # save chunks.json
    with open(os.path.join(folder, "chunks.json"), "w") as f:
        json.dump(chunks, f, indent=2)

    # embed & index
    embeddings, _ = embed_chunks(chunks)
    store_faiss_index(embeddings, dim=embeddings.shape[1],
                      path=os.path.join(folder, "faiss_index.index"))
    return base

def search_pdf(query: str) -> str:
    """Download from archive.org, then process exactly like an upload."""
    path = download_manual_from_archive(query)
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        data = f.read()
    filename = os.path.basename(path)
    return process_pdf_file(data, filename)

# ——— MANUAL UPLOAD & SEARCH UI —————————————————————————————
st.markdown("#### 📄 Add a new manual")
col1, col2 = st.columns([3,2])

with col1:
    uploaded = st.file_uploader("Upload PDF manual", type="pdf")
    if uploaded:
        name = uploaded.name
        st.session_state.history.append(("tool", f"Uploading {name}…"))
        base = process_pdf_file(uploaded.read(), name)
        st.success(f"✅ Manual '{base}' added to RAG")
        st.session_state.history.append(("assistant", f"Manual '{base}' is now available."))

with col2:
    q = st.text_input("Search & add manual")
    if st.button("🔍 Add from archive.org"):
        if q.strip():
            st.session_state.history.append(("tool", f"Searching for '{q}'…"))
            base = search_pdf(q)
            if base:
                st.success(f"✅ Found & added '{base}'")
                st.session_state.history.append(("assistant", f"Manual '{base}' is now available."))
            else:
                st.error("❌ No manual found.")

# ——— CHAT INTERFACE ——————————————————————————————————————
# 1) get user input
user_input = st.chat_input("Ask your question or give a command…")

# 2) handle it
if user_input:
    # append & display user
    st.session_state.history.append(("user", user_input))

    # call LLM
    # get agent response
    with st.spinner("Thinking…"):
        reply = st.session_state.agent.ask(user_input)
        response = reply
        while "PAUSE" in response and "ACTION" in response:
            print("TOOL CALLED: ",response)
            #observation =  str(eval(response.split("Action:")[-1].split(":")[0].strip()+"('"+response.split("Action:")[-1].split(":")[-1].split("\n")[0].strip()+"')"))
            action = re.findall(r"ACTION:\s*([a-z_]+):\s*(.+)", response, re.IGNORECASE)
            chosen_tool = action[0][0]
            arg = action[0][1]
            st.session_state.history.append(("tool", f"Doing for '{" ".join(action[0])}'…"))
            observation = str(eval(chosen_tool+"('''"+str(arg)+"''')"))
            print("DEBUG: New Observation:",observation)
            response = st.session_state.agent.ask(str(observation))
        reply = response
    # display assistant
    st.session_state.history.append(("assistant", reply))

# 3) render full history
for role, text in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)

# ——— RESET BUTTON ——————————————————————————————————————
if st.button("🔄 Reset Conversation"):
    st.session_state.agent.reset()
    st.session_state.history.clear()
    st.experimental_rerun()
