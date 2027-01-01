# Autonomous AI Agent & Custom RAG Engine

A framework-free Autonomous AI Agent and Retrieval-Augmented Generation (RAG) engine built from scratch in Python. Designed to implement the core mechanics of modern AI agents—real-time streaming, multi-step tool calling, vector search, and persistent session memory—without relying on heavy orchestration frameworks like LangChain or LlamaIndex.

---

## Demo & Screenshots

### 1. Multi-Step Chained Tool Calling
> Resolves user location via `get_city` and chains the result into `get_city_weather` in a single turn.

![Multi-Step Tool Calling Demo](assets/screenshots/tool_calling_demo.png)

### 2. Custom RAG & Knowledge-Base Retrieval
> Embeds the query, scores top-k chunks via NumPy cosine similarity, and grounds the response in retrieved documents.

![RAG Retrieval Demo](assets/screenshots/rag_citation_demo.png)

### 3. Persistent Session Memory (`/new`, `/chats`, `/resume`)
> Resumes the previous session on startup, starts a new chat, and lists persisted JSON sessions.

![Session Auto-Resume and Listing](assets/screenshots/session_memory_demo1.png)

> Switches back to an earlier session by index using `/resume` and retains prior conversation context.

![Session Switching with /resume](assets/screenshots/session_memory_demo2.png)

---

## Key Features

- **Framework-Free Agent Loop:** Real-time token streaming with incremental tool-call delta reconstruction and a bounded multi-step execution loop (`MAX_STEPS = 10`) with graceful API error handling (`APIConnectionError`, `RateLimitError`, `APIError`).
- **Custom RAG Pipeline (From Scratch):**
  - Paragraph-level document chunking for `.txt` knowledge base files.
  - Dense vector embeddings using open-source `nomic-embed-text` via OpenAI-compatible APIs.
  - NumPy-based cosine similarity search with top-k retrieval and local JSON vector-store caching.
  - **ChromaDB Prototyping:** Includes a persistent ChromaDB (`HNSW` cosine index) prototype (`chroma_simple.py`) for scalable vector storage.
- **Modular Tool Registry & Dispatcher:** JSON-schema tool definitions and dynamic execution (`tools.py`) supporting:
  - `search_kb`: Queries the internal company knowledge base with mandatory source filename and chunk-ID citations.
  - `get_city_weather`: Fetches live weather data via external REST API (`wttr.in`).
  - `get_current_time` & `get_city`: Contextual utility tools.
- **Hallucination Guardrails:** Prompt-enforced grounding rules that require the agent to answer company-specific queries strictly from retrieved chunks or return a standardized HR fallback.
- **Atomic Persistent Memory:** Multi-session JSON chat storage (`memory.py`) using atomic temporary-file replacement (`os.replace`) to prevent I/O corruption, complete with CLI commands (`/new`, `/chats`, `/resume`).

---

## Project Structure

```text
Autonomous_AI_Agent/
├── simple_ai_assistant.py   # Main CLI entry point, streaming & chained tool-calling loop
├── rag.py                   # Custom RAG engine (chunking, embeddings, NumPy cosine search)
├── tools.py                 # JSON-schema tool definitions & dynamic tool dispatcher
├── memory.py                # Atomic JSON conversation persistence & session listing
├── chroma_simple.py         # ChromaDB (HNSW cosine index) scalable retrieval prototype
├── chunk_search.py          # Standalone testing script for chunk-level vector search
├── doc_search.py            # Standalone testing script for document-level vector search
├── embedding_test.py        # Embedding generation sanity check
├── Utilities/               # Logging and helper utilities
├── assets/
│   └── screenshots/
│       ├── tool_calling_demo.png
│       ├── rag_citation_demo.png
│       ├── session_memory_demo1.png
│       └── session_memory_demo2.png
├── .env                     # Environment variables (not committed)
└── README.md
```

---

## Tech Stack

- **Language:** Python 3.10+
- **LLM & Embeddings:** OpenAI Python SDK (OpenAI-compatible APIs), `nomic-embed-text`
- **Vector Search & Math:** NumPy, ChromaDB (HNSW)
- **Networking & Config:** `requests`, `python-dotenv`

---

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/sahildindwal/Autonomous_AI_Agent.git
cd Autonomous_AI_Agent
```

### 2. Install Dependencies
```bash
pip install openai numpy requests python-dotenv chromadb
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory:
```env
BASE_URL=your_openai_compatible_base_url
API_KEY=your_api_key
MODEL=your_chat_model_name
EMBED_MODEL=nomic-embed-text
KB_FOLDER=./knowledge_base
VECTOR_STORE_FILE=./vector_store.json
CHAT_FOLDER=./chats
```

### 4. Run the Assistant
```bash
python simple_ai_assistant.py
```

---

## CLI Commands

| Command | Description |
| :--- | :--- |
| `/new` | Start a fresh conversation (current chat remains saved) |
| `/chats` | List all saved chat sessions sorted by most recently updated |
| `/resume` | Select and resume a previous chat session by number |
| `exit` / `quit` | Exit the assistant |

---

## Roadmap

- [ ] Integrate ChromaDB directly into the main `rag.py` retrieval path.
- [ ] Add hybrid search (BM25 + dense vector similarity).
- [ ] Support PDF and Markdown ingestion for the knowledge base.
- [ ] Add automated unit tests for tool dispatching and vector search.