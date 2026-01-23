# 🛡️ Sentinel RAG - Advanced Medical Agentic AI

**Sentinel RAG** is a sophisticated, privacy-focused Medical AI Assistant designed to answer complex clinical queries with high accuracy. Built on an **Agentic RAG (Retrieval-Augmented Generation)** architecture, it features self-correcting workflows, multi-modal input (Audio/Text), and a dual-mode search strategy (Internal Knowledge Base vs. Live Web Search).
<img width="1912" height="922" alt="image" src="https://github.com/user-attachments/assets/3a304c75-3f8d-4e75-a619-3fa6acdb24b3" />

demo.mp4

## 🚀 Key Features

* **🧠 Agentic RAG Architecture:** powered by **LangGraph**, the system doesn't just retrieve data; it *thinks*. It evaluates the relevance of retrieved documents, rewrites poor queries, and checks its own answers for hallucinations.
* **🗣️ Multi-Modal Input:**
* **Text:** Type complex medical queries directly.
* **Audio:** Offline speech-to-text transcription using **FunASR (Paraformer)** for secure, latency-free voice interaction.


* **🔍 Dual Search Modes:**
* **Agentic Mode:** Queries a specialized internal vector database (Milvus/Chroma/Pinecone) for verified clinical data.
* **Web Search Mode:** Uses **Tavily API** to fetch real-time data for queries outside the internal knowledge base.


* **🛡️ robust Guardrails:**
* **Safety Check:** Filters out non-medical or unsafe queries before processing.
* **Hallucination Detection:** Verifies that the final answer is grounded in the retrieved context.


* **⚡ Real-Time WebSocket Communication:** The frontend (Streamlit) and backend communicate via high-performance WebSockets.

---

## 🏗️ System Architecture

The core logic resides in a state graph that orchestrates the flow of data.
<img width="1005" height="1072" alt="image" src="https://github.com/user-attachments/assets/d9cecc8c-a16b-4740-a640-20da54bf5a69" />



### The Workflow:

1. **Safety Guardrail:** Input is first analyzed to ensure it is medical-related and safe.
2. **Router:**
* **Agentic Mode:** Routes to the internal retrieval tool.
* **Web Search Mode:** Routes directly to the web search node.


3. **Retrieval & Grading:** The system retrieves documents and "grades" them for relevance.
* *If irrelevant:* The query is rewritten, and retrieval is retried.
* *If relevant:* The system proceeds to generation.


4. **Generation & Hallucination Check:** An answer is generated and immediately checked against the context.
* *If hallucinated:* The system attempts to self-correct or falls back to web search.



---

## 🛠️ Tech Stack

### Core Frameworks

* **LangChain & LangGraph:** For building the stateful agentic workflow.
* **Python 3.10+:** Core programming language.
* **Streamlit:** For the interactive frontend UI.

### AI & Models

* **LLM:** Google Gemini (`gemini-2.5-flash`) for reasoning and generation.
* **Embeddings:** Ollama (`nomic-embed-text`) for local, private embeddings.
* **Transcription:** FunASR (`paraformer-zh`) for offline audio processing.

### Database & Tools

* **Vector Stores:** Flexible support for **Milvus**, **ChromaDB**, and **Pinecone** (configurable in settings).
* **Web Search:** Tavily API for external retrieval.
* **Communication:** `websockets` library for async client-server handling.

---

## 📂 Project Structure

```bash
SentinelRAG/
├── src/
│   ├── config/             # Configuration settings (API keys, DB selection)
│   ├── frontend/           # Streamlit application (UI)
│   ├── handler/            # WebSocket handlers for Text/Audio
│   ├── models/             # Core Logic: SentinelRAG Graph & Audio Transcription
│   ├── prompts/            # Prompt templates (Safety, Grading, Generation)
│   ├── schema/             # Pydantic models for structured output
│   ├── testing/            # Scripts for testing websocket connections
│   ├── tools/              # Tools for Retrieval and Web Search
│   └── vector_database/    # Connectors for Milvus, Chroma, Pinecone
├── main.py                 # Entry point for the WebSocket Backend
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation

```

---

## ⚡ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/SentinelRAG.git
cd SentinelRAG

```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`

```

### 3. Install Dependencies

```bash
pip install -r requirements.txt

```

### 4. Configure Environment Variables

Create a `.env` file in the root directory and add your keys:

```ini
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
PINE_CONE_API_KEY=your_pinecone_key (optional)
MILVUS_URI=your_milvus_uri (optional)
MILVUS_API=your_milvus_token (optional)

```

### 5. Configure Settings

Open `src/config/settings.py` to select your Vector Database and adjust model parameters:

```python
# Example: src/config/settings.py
selected_vector_db: str = "milvus"  # Options: "milvus", "chroma", "pinecone"
generation_model: str = "gemini-2.5-flash"
embedding_model: str = "nomic-embed-text:latest"

```

---

## 🖥️ Usage Guide

### Step 1: Start the Backend Server

The backend runs a WebSocket server on port `8000`.

```bash
python main.py

```

*You should see "Websocket Started" in the terminal.*

### Step 2: Start the Frontend

Open a new terminal and run the Streamlit app.

```bash
streamlit run src/frontend/app.py

```

### Step 3: Interact with Sentinel RAG

1. **Enter User ID:** Input a numeric ID (e.g., `101`) in the sidebar.
2. **Select Mode:**
* Choose **Agentic Mode 🧠** for internal clinical data.
* Choose **Web Search Mode 🌐** for general queries.


3. **Input Query:**
* **Text:** Type your question and hit send.
* **Audio:** Click the microphone, record your query, and click "Transcribe" to convert speech to text before sending.

## 🤝 Contribution

Contributions are welcome! Please follow these steps:

1. Fork the repository.
2. Create a new feature branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
