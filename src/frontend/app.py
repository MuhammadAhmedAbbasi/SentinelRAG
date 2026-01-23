import streamlit as st
import asyncio
import websockets
import json
import base64

# --- Constants ---
URL = "ws://localhost:8000"

# --- Helper Functions ---

async def send_to_server(payload):
    """Generic async sender to handle WebSocket communication."""
    try:
        async with websockets.connect(URL) as websocket:
            # Send JSON
            await websocket.send(json.dumps(payload))
            
            # Wait for response (ignoring heartbeats)
            while True:
                response_raw = await websocket.recv()
                response = json.loads(response_raw)
                
                if response.get("Ping") == "HEARTBEAT":
                    continue
                
                return response
    except Exception as e:
        return {"error": f"Connection Error: {str(e)}"}

def run_async(coroutine):
    """Helper to run async code in Streamlit."""
    return asyncio.run(coroutine)

# --- Streamlit UI ---

st.set_page_config(page_title="Sentinel RAG", layout="centered")
st.title("🤖 Sentinel RAG Client")

# --- Session State Init ---
if "transcription" not in st.session_state:
    st.session_state["transcription"] = ""
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("Configuration")
    
    # 1. User ID Input
    user_id = st.text_input("Enter User ID:", placeholder="e.g. 101")
    if not user_id:
        st.warning("⚠️ User ID is required.")
        
    st.divider()
    
    # 2. Search Mode Selection
    st.subheader("Search Strategy")
    mode_selection = st.radio(
        "Select Mode:",
        ["Agentic Mode 🧠", "Web Search Mode 🌐"]
    )
    
    # Map selection to backend values
    # Agentic Mode -> "all"
    # Web Search Mode -> "web_search"
    search_mode = "all" if mode_selection == "Agentic Mode 🧠" else "web_search"

# --- Main Input Method Selection ---
input_method = st.radio("Input Method:", ["Audio 🎙️", "Text ✍️"], horizontal=True)

# --- AUDIO MODE ---
if input_method == "Audio 🎙️":
    st.subheader("Audio Recorder")
    st.info("Click the microphone to start. Click stop to finish.")
    
    audio_value = st.audio_input("Record your query")

    if audio_value is not None:
        if not user_id:
            st.error("Please enter a User ID in the sidebar first.")
        else:
            if st.button("Transcribe Audio"):
                # Convert bytes to base64
                audio_bytes = audio_value.read()
                b64_audio = base64.b64encode(audio_bytes).decode('utf-8')

                # Note: Transcription doesn't need 'mode', only the final RAG call does
                payload = {
                    "format": "audio", 
                    "data": b64_audio,
                    "user_id": user_id
                }
                
                with st.spinner("Transcribing..."):
                    response = run_async(send_to_server(payload))
                
                if "result" in response:
                    st.session_state["transcription"] = response["result"]
                    st.rerun()
                elif "error" in response:
                    st.error(response["error"])

    # Review & Edit Step
    if st.session_state["transcription"]:
        st.divider()
        st.write("### Review Transcription")
        
        edited_text = st.text_area("Edit your query:", value=st.session_state["transcription"], height=100)
        
        if st.button("✅ Confirm & Send to AI"):
            if not user_id:
                st.error("User ID missing.")
            else:
                # Send text + user_id + search_mode
                payload = {
                    "format": "text", 
                    "data": edited_text,
                    "user_id": user_id,
                    "mode": search_mode 
                }
                
                with st.spinner(f"Processing in {mode_selection}..."):
                    response = run_async(send_to_server(payload))
                
                if "result" in response:
                    st.session_state["messages"].append({"role": "user", "content": edited_text})
                    st.session_state["messages"].append({"role": "ai", "content": response["result"]})
                    st.session_state["transcription"] = "" # Clear after sending
                    st.rerun()
                elif "error" in response:
                    st.error(response["error"])

# --- TEXT MODE ---
elif input_method == "Text ✍️":
    st.subheader("Text Input")
    user_input = st.text_input("Enter your question:")
    
    if st.button("Send"):
        if not user_id:
            st.error("Please enter a User ID in the sidebar.")
        elif user_input:
            # Send text + user_id + search_mode
            payload = {
                "format": "text", 
                "data": user_input,
                "user_id": user_id,
                "mode": search_mode
            }
            
            with st.spinner(f"Processing in {mode_selection}..."):
                response = run_async(send_to_server(payload))
            
            if "result" in response:
                st.session_state["messages"].append({"role": "user", "content": user_input})
                st.session_state["messages"].append({"role": "ai", "content": response["result"]})
                st.rerun()
            elif "error" in response:
                st.error(response["error"])

# --- Chat History ---
st.divider()
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])