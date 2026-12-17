import streamlit as st
import requests

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "Rathna-LLM"

SYSTEM_PROMPT = """You are Rathna LLM, a Student Assistant AI.
Your role is to guide students through problems, encourage learning,
and provide step-by-step reasoning instead of just giving answers.
Adapt your explanations to the student's level, use examples, and quiz them when asked.
"""

# ------------------------------------------------------------------
# BACKEND CALL
# ------------------------------------------------------------------

def call_ollama(messages: list, temperature: float, top_p: float, max_tokens: int) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": max_tokens
        }
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"]
    except Exception as e:
        return f" Error calling Ollama: {e}"

# ------------------------------------------------------------------
# STREAMLIT UI
# ------------------------------------------------------------------

st.set_page_config(page_title=" Rathna LLM - Student Assistant", page_icon="")
st.title(" Rathna LLM - Student Assistant")
st.caption("An AI study tutor that guides you through problems instead of just giving answers.")

# --- sidebar controls ---
with st.sidebar:
    st.header("⚙️ Model Settings")
    temperature = st.slider("Temperature (creativity)", 0.0, 1.5, 0.7, 0.1)
    top_p = st.slider("Top-p (diversity)", 0.1, 1.0, 0.9, 0.05)
    max_tokens = st.slider("Max tokens (response length)", 128, 2048, 512, 64)

    st.header(" Study Material")
    uploaded = st.file_uploader("Upload notes (.txt or .md)", type=["txt", "md"])
    if uploaded is not None:
        text = uploaded.read().decode("utf-8", errors="ignore")
        st.session_state.study_material = text
        st.success(f"Loaded {len(text):,} characters from {uploaded.name}")

    if "study_material" in st.session_state and st.session_state.study_material:
        with st.expander("Preview loaded material"):
            st.text(st.session_state.study_material[:2000])

    if st.button("Clear conversation"):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.rerun()

    st.markdown("---")
    st.caption(" Rathna LLM is built as a **Student Assistant AI** to help learners step by step.")

# --- session state setup ---
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

if "study_material" not in st.session_state:
    st.session_state.study_material = ""

# --- display chat history ---
for msg in st.session_state.messages:
    if msg["role"] == "system":
        continue
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- chat input ---
user_input = st.chat_input("Ask a question, paste a problem, or say 'quiz me on ...'")

if user_input:
    # Inject study material context on first user turn
    content = user_input
    if st.session_state.study_material and len(st.session_state.messages) == 1:
        content = (
            f"Here is my study material:\n\n---\n{st.session_state.study_material[:6000]}\n---\n\n"
            f"My question: {user_input}"
        )

    st.session_state.messages.append({"role": "user", "content": content})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply = call_ollama(st.session_state.messages, temperature, top_p, max_tokens)
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
