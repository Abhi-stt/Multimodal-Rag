import streamlit as st
import requests
import os

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="MultiModel RAG System",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 960px;
        padding-bottom: 80px;
    }
    .stChatInput {
        max-width: 960px;
        margin: 0 auto;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

TYPE_ICONS = {"document": "📄", "image": "🖼️", "video": "🎬"}

# ── Session state ──
if "messages" not in st.session_state:
    st.session_state.messages = []


def fetch_sources():
    try:
        resp = requests.get(f"{API_BASE}/sources", timeout=10)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {"document": [], "image": [], "video": []}


def delete_source_api(source: str):
    try:
        resp = requests.post(
            f"{API_BASE}/delete_source",
            json={"source": source},
            timeout=30,
        )
        return resp.status_code == 200
    except Exception:
        return False


def ask_question(question: str, source: str | None):
    payload = {"question": question}
    if source:
        payload["source"] = source
    try:
        resp = requests.post(f"{API_BASE}/ask", json=payload, timeout=120)
        if resp.status_code == 200:
            data = resp.json()
            return data["answer"], data.get("sources", 0), None
        elif resp.status_code == 404:
            return None, 0, "No relevant context found. Upload some files first!"
        else:
            return None, 0, resp.json().get("detail", resp.text)
    except requests.ConnectionError:
        return None, 0, "Cannot connect to the API. Make sure the FastAPI server is running."
    except Exception as e:
        return None, 0, str(e)


st.title("MultiModel RAG System")
st.caption("Upload documents, images, or videos — then ask questions about them.")

# ── Sidebar ──
with st.sidebar:

    # ── Upload Section ──
    st.header("Upload Files")

    upload_type = st.selectbox(
        "Select file type",
        ["Document", "Image", "Video"],
    )

    if upload_type == "Document":
        allowed_types = ["txt", "pdf", "docx", "doc", "csv", "md", "rtf", "html"]
    elif upload_type == "Image":
        allowed_types = ["jpg", "jpeg", "png", "bmp", "webp"]
    else:
        allowed_types = ["mp4", "wav", "mp3", "webm", "avi", "mkv", "mov"]

    uploaded_file = st.file_uploader("Choose a file", type=allowed_types)

    if st.button("Upload", use_container_width=True, type="primary"):
        if uploaded_file is None:
            st.warning("Please select a file first.")
        else:
            with st.spinner("Uploading and processing..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

                if upload_type == "Document":
                    endpoint = f"{API_BASE}/upload/document"
                elif upload_type == "Image":
                    endpoint = f"{API_BASE}/upload/image"
                else:
                    endpoint = f"{API_BASE}/upload/video"

                try:
                    resp = requests.post(endpoint, files=files, timeout=300)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(data.get("status", "Uploaded successfully!"))
                        if "caption" in data:
                            st.info(f"**Caption:** {data['caption']}")
                        if "chunks" in data:
                            st.info(f"**Chunks created:** {data['chunks']}")
                        if "transcript_length" in data:
                            st.info(f"**Transcript length:** {data['transcript_length']} chars")
                    else:
                        st.error(f"Error: {resp.json().get('detail', resp.text)}")
                except requests.ConnectionError:
                    st.error("Cannot connect to the API. Make sure the FastAPI server is running.")
                except Exception as e:
                    st.error(f"Upload failed: {e}")

    st.divider()

    # ── Sources Section ──
    st.header("Sources")
    sources = fetch_sources()
    all_sources = sources.get("document", []) + sources.get("image", []) + sources.get("video", [])

    source_options = ["All Sources"] + [
        f"{TYPE_ICONS.get(s['type'], '📁')} {os.path.basename(s['source'])}" for s in all_sources
    ]
    source_map = {
        f"{TYPE_ICONS.get(s['type'], '📁')} {os.path.basename(s['source'])}": s["source"]
        for s in all_sources
    }

    selected_source_label = st.selectbox("Ask questions from", source_options)

    selected_source = None
    if selected_source_label != "All Sources":
        selected_source = source_map.get(selected_source_label)

    # Remove source
    if all_sources:
        st.divider()
        st.subheader("Remove Source")
        remove_options = [
            f"{TYPE_ICONS.get(s['type'], '📁')} {os.path.basename(s['source'])}" for s in all_sources
        ]
        remove_map = {
            f"{TYPE_ICONS.get(s['type'], '📁')} {os.path.basename(s['source'])}": s["source"]
            for s in all_sources
        }
        source_to_remove = st.selectbox("Select source to remove", remove_options, key="remove_select")

        if st.button("Remove", use_container_width=True, type="secondary"):
            actual_source = remove_map.get(source_to_remove)
            if actual_source:
                with st.spinner("Removing..."):
                    if delete_source_api(actual_source):
                        st.success(f"Removed: {os.path.basename(actual_source)}")
                        st.rerun()
                    else:
                        st.error("Failed to remove source.")

    st.divider()

    # ── Upload History ──
    st.header("Upload History")

    if not all_sources:
        st.caption("No files uploaded yet.")
    else:
        doc_sources = sources.get("document", [])
        img_sources = sources.get("image", [])
        vid_sources = sources.get("video", [])

        if doc_sources:
            st.markdown("**📄 Documents**")
            for s in doc_sources:
                st.caption(f"  {os.path.basename(s['source'])}")
            st.markdown("")

        if img_sources:
            st.markdown("**🖼️ Images**")
            for s in img_sources:
                st.caption(f"  {os.path.basename(s['source'])}")
                preview = s.get("preview", "")
                if preview:
                    st.caption(f"  _{preview[:60]}..._")
            st.markdown("")

        if vid_sources:
            st.markdown("**🎬 Videos**")
            for s in vid_sources:
                st.caption(f"  {os.path.basename(s['source'])}")

    st.divider()

    # ── Clear Chat ──
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Main area: Chat interface ──

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"Based on {msg['sources']} retrieved sources.")

# Chat input
if prompt := st.chat_input("Ask a question about your uploaded files..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, num_sources, error = ask_question(prompt, selected_source)

        if error:
            st.warning(error)
            st.session_state.messages.append({"role": "assistant", "content": error})
        else:
            st.markdown(answer)
            st.caption(f"Based on {num_sources} retrieved sources.")
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": num_sources,
            })
