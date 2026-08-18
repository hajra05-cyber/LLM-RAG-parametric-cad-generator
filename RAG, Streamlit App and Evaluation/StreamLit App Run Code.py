import streamlit as st
import subprocess
import os
import re
import tempfile
from Pipeline import hybrid_retrieval, generate_response, model


# PAGE AND SESSION FORMATTING FOR APP OUTLOOK
st.set_page_config(page_title="OpenSCAD RAG IDE", layout="wide")

if "generated_code" not in st.session_state:
    st.session_state.generated_code = ""
if "retrieved_docs" not in st.session_state:
    st.session_state.retrieved_docs = []




# A TITLE TO BE PUT IN THE CENTRE OF THE APP 
with st.container():
    st.markdown(
        """
        <div style='border:2px solid #4CAF50; padding: 20px; border-radius:10px; text-align:center; background-color:#f9f9f9'>
            <h1>OpenSCAD RAG IDE 💻🛠️</h1>
            <p>Generate and run OpenSCAD code with RAG-assisted AI</p>
        </div>
        """,
        unsafe_allow_html=True
    )




# SETTING CGAL RENDER IN SIDEBAR AND PATH TO OPENSCAD EXECUTABLE
default_openscad = r"C:\Program Files\OpenSCAD\openscad.exe"
openscad_path = st.sidebar.text_input(
    "OpenSCAD executable path",
    value=os.environ.get("OPENSCAD_EXE", default_openscad)
)
use_render = st.sidebar.checkbox("Force CGAL render (--render)", value=False)
st.sidebar.info("If render fails, uncheck this and use preview export instead.")




# CLEAN CODE BEFORE DISPLAYING A 2D VIEW OF IT 
def sanitize_scad_head_tail(code: str) -> str:
    """
    Convert any text before the first code line and after the last code line into comments.
    Keeps everything in between intact.
    """
    if not code:
        return ""

    # Normalize newlines
    code = code.replace("\r\n", "\n").strip()
    lines = code.split("\n")

    
    lines = [re.sub(r'^```[\w\-]*', '', line).strip() for line in lines]   # REMOVE MARK DOWN FENCES
    lines = [line for line in lines if line != "```"]


    def is_code_line(line: str) -> bool:          # THIS FUNCTION DETECTS A CODE LINE FOR THE CODE GOTTEN FROM GENERATION RESULT
        stripped = line.strip()
        if not stripped:
            return False
        if stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*"):
            return True
        # Consider all common line endings in OpenSCAD
        if stripped.endswith(";") or stripped.endswith("}") or stripped.endswith("]") or stripped.endswith(")"):
            return True
        if "{" in stripped or "(" in stripped:
            return True
        if re.match(r"^(module|function)\s+\w+\s*\(", stripped):
            return True
        return False

    # Find first code line
    first_code_idx = 0
    for i, line in enumerate(lines):
        if is_code_line(line):
            first_code_idx = i
            break

    last_code_idx = 0
    for i in range(len(lines)-1, -1, -1):
        if is_code_line(lines[i]):              #WORKS TILL LAST CODE LINE FINDING 
            last_code_idx = i
            break

    head_lines = lines[:first_code_idx]
    body_lines = lines[first_code_idx:last_code_idx+1]      # COVERT THE CODE TO HEAD, BODY, TAIL
    
    tail_lines = lines[last_code_idx+1:]


    head_commented = [f"// {line}" for line in head_lines if line.strip()]               # HEAD AND TAIL ARE COMMENTS IN THIS SENSE

    tail_commented = [f"// {line}" for line in tail_lines if line.strip()]

    # Combine
    final_lines = head_commented + body_lines + tail_commented
    return "\n".join(final_lines).strip()




# USER INTERFACE, BUTTON GENERATION FOR QUERY, GENERATE CODE AND OPEN IN OPENSCAD GUI 
with st.container():
    st.markdown("<div style='max-width:800px; margin:auto'>", unsafe_allow_html=True)
    query = st.text_input("Enter your OpenSCAD prompt:")

    col1, col2 = st.columns([1,1])
    with col1:
        generate_clicked = st.button("Generate Code")
    with col2:
        open_clicked = st.button("Open in OpenSCAD GUI")
    st.markdown("</div>", unsafe_allow_html=True)


# HERE HYBRID RETRIEVAL FOR GENERATION 
if generate_clicked and query:
    docs = hybrid_retrieval(query, model)
    st.session_state.retrieved_docs = docs

    st.subheader("Retrieved Examples")
    for i, doc in enumerate(docs, 1):
        with st.expander(f"Example {i}"):
            st.code(doc, language="scad", line_numbers=True)

    code = generate_response(query, docs)
    st.session_state.generated_code = sanitize_scad_head_tail(code)



# SET A SCROLLABLE BOX FOR GENERATED CODE WITH CUSTOMIZE COLOUR, BORDER AND PADDING
if st.session_state.generated_code:
    st.subheader("Generated Code")
    st.markdown(
        f"<div style='border:1px solid #ccc; padding:10px; border-radius:5px; max-height:400px; overflow:auto; background-color:#f5f5f5'>"
        f"<pre>{st.session_state.generated_code}</pre></div>",
        unsafe_allow_html=True
    )



# OPENING THE RESULTING MODEL IN OPENSCAD GUI 
if open_clicked:
    if not os.path.exists(openscad_path):
        st.error(f"OpenSCAD not found at: {openscad_path}")
    elif not st.session_state.generated_code:
        st.warning("Generate code first.")
    else:
        with tempfile.NamedTemporaryFile(suffix=".scad", delete=False, mode="w", encoding="utf-8") as f:
            f.write(st.session_state.generated_code)
            scad_tmp = f.name
        try:
            subprocess.Popen([openscad_path, scad_tmp])
            st.success("Opened in OpenSCAD.")
        except Exception as e:
            st.error(f"Failed to open OpenSCAD: {e}")
