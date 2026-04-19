<div align="center">

# 🎓 AgentScholar
### Multi-Agent AI Research Assistant

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-green)](https://langchain.com)
[![CrewAI](https://img.shields.io/badge/CrewAI-1.10-orange)](https://crewai.com)
[![FAISS](https://img.shields.io/badge/FAISS-Local-purple)](https://faiss.ai)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.55-red?logo=streamlit)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-teal?logo=fastapi)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue?logo=docker)](https://docker.com)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Free](https://img.shields.io/badge/Cost-100%25_Free-brightgreen)](https://console.groq.com)

**Upload research papers → Ask questions → Get detailed, verified answers**

Powered by **Groq + Gemini** (free) · **FAISS** vector search · **Agentic RAG** pipeline

[Features](#-features) · [Architecture](#-architecture) · [Setup](#-quick-start) · [API](#-rest-api) · [Docker](#-docker)

</div>

---

## 📌 What is AgentScholar?

AgentScholar is a **production-grade Agentic RAG system** that transforms your documents into an intelligent research assistant. Upload PDFs, research papers, or text documents — then ask any question and receive detailed, fact-checked answers with source citations.

It uses **three specialized AI agents** that collaborate in sequence — one retrieves evidence, one writes a detailed answer, and one verifies every claim. The system runs **completely free** using Groq (primary LLM) and Google Gemini (automatic fallback).

---

## ✨ Features

| Feature | Details |
|---|---|
| 🤖 **Multi-Agent Pipeline** | Researcher → Analyzer → Fact Checker |
| 🔍 **Semantic Search** | FAISS + sentence-transformers (local, free) |
| 📄 **Multi-Format Support** | PDF, TXT, DOCX documents |
| 💡 **Detailed Answers** | 400–700 word responses with citations |
| 🔄 **Dual LLM Fallback** | Groq primary → Gemini auto-fallback |
| 📊 **Daily Usage Counter** | 30 questions/day with progress tracker |
| 📥 **PDF Export** | Download answers as formatted PDF reports |
| 🌐 **REST API** | Full FastAPI backend with Swagger UI |
| 🐳 **Docker Ready** | One-command deployment |
| 💰 **100% Free** | No paid APIs required |
| 🔓 **Open Source** | MIT license |

---

## 🏗️ Architecture

```
User Question
      │
      ▼
┌─────────────────────────────────────────────────────┐
│                  AgentScholar Pipeline               │
│                                                     │
│  ┌────────────┐    ┌────────────┐    ┌───────────┐  │
│  │ Researcher │───▶│  Analyzer  │───▶│   Fact    │  │
│  │   Agent    │    │   Agent    │    │  Checker  │  │
│  └────────────┘    └────────────┘    └───────────┘  │
│   vector_search     keyword_extract    fact_check    │
│   doc_summary       writes answer      verifies      │
└─────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────┐
│              FAISS Vector Database (Local)           │
│   all-MiniLM-L6-v2 · 512-token chunks · 64 overlap  │
│   PDF / TXT / DOCX → Embed → Store → Retrieve       │
└─────────────────────────────────────────────────────┘
      │
      ▼
┌──────────────────────┐    ┌──────────────────────┐
│   Groq (Primary)     │───▶│  Gemini (Fallback)   │
│  llama-3.3-70b-free  │    │  1.5-flash·1M/day    │
└──────────────────────┘    └──────────────────────┘
      │
      ▼
Detailed · Cited · Verified Answer + PDF Export
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Agent Framework** | CrewAI 1.10 | Multi-agent orchestration |
| **LLM Orchestration** | LangChain 0.2 | Document loading, chains, tools |
| **Primary LLM** | Groq (llama-3.3-70b) | Fast inference, free tier |
| **Fallback LLM** | Gemini 1.5 Flash | 1M tokens/day free fallback |
| **LLM Bridge** | LiteLLM | Unified API for all providers |
| **Vector Database** | FAISS | Local similarity search |
| **Embeddings** | sentence-transformers | all-MiniLM-L6-v2, runs locally |
| **Document Loading** | PyPDF, python-docx | PDF and DOCX extraction |
| **UI** | Streamlit | Interactive web interface |
| **REST API** | FastAPI + uvicorn | Programmatic access |
| **PDF Export** | fpdf2 | Professional report generation |
| **Containerisation** | Docker + Compose | One-command deployment |

---

## ⚡ Quick Start

### Prerequisites
- Python 3.11+
- Free Groq API key → [console.groq.com](https://console.groq.com) *(no credit card)*
- Free Gemini API key → [aistudio.google.com](https://aistudio.google.com) *(optional, for fallback)*

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/DivyaLathaSanaboyina/agentscholar.git
cd agentscholar

# 2. Create virtual environment
python -m venv .venv

# Activate (Linux/Mac)
source .venv/bin/activate

# Activate (Windows)
.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
pip install litellm langchain-google-genai langchain-groq fpdf2

# 4. Configure environment
cp .env.example .env
# Edit .env and add your API keys

# 5. Add your documents
# Drop PDF/TXT/DOCX files into the documents/ folder

# 6. Launch the app
streamlit run app.py
```

Open your browser at **http://localhost:8501**

### Environment Setup

Create a `.env` file:

```env
GROQ_API_KEY=gsk_your_groq_key_here
GEMINI_API_KEY=AIza_your_gemini_key_here
OPENAI_API_KEY=gsk_your_groq_key_here
EMBEDDING_MODEL=all-MiniLM-L6-v2
FAISS_INDEX_PATH=./faiss_index
DOCUMENTS_DIR=./documents
CHUNK_SIZE=512
CHUNK_OVERLAP=64
TOP_K_RESULTS=5
MAX_TOKENS=2048
AGENT_TEMPERATURE=0.1
LOG_LEVEL=INFO
CREWAI_DISABLE_DEFAULT_TOOLS=true
CREWAI_TELEMETRY_OPT_OUT=true
```

---

## 🤖 Agent Pipeline

### Agent 1 — Researcher
- **Tools:** `vector_search`, `document_summary`
- **Job:** Searches FAISS index for the 5 most relevant passages
- **Output:** Raw evidence with source file citations

### Agent 2 — Analyzer
- **Tools:** `keyword_extract`
- **Job:** Synthesizes evidence into a detailed 400–700 word answer
- **Output:** Structured answer with headers and inline citations

### Agent 3 — Fact Checker
- **Tools:** `fact_check`, `vector_search`
- **Job:** Verifies each major claim against the knowledge base
- **Output:** SUPPORTED/PARTIAL/UNSUPPORTED verdicts + confidence score + final answer

---

## 🌐 REST API

```bash
python api.py
# Swagger UI → http://localhost:8000/docs
```

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/status` | Index stats and daily usage |
| `POST` | `/api/ask` | Ask a research question |
| `POST` | `/api/upload` | Upload and index a document |
| `GET` | `/api/history` | Get question history |
| `GET` | `/docs` | Swagger UI |

```python
import requests

response = requests.post("http://localhost:8000/api/ask", json={
    "question": "What are the main findings in the paper?",
    "export_pdf": True
})
print(response.json()["answer"])
```

---

## 🐳 Docker

```bash
docker-compose up --build
# UI  → http://localhost:8501
# API → http://localhost:8000/docs
```

---

## 📁 Project Structure

```
agentscholar/
├── app.py              # Streamlit UI
├── api.py              # FastAPI REST API
├── agents.py           # CrewAI agents + dual LLM strategy
├── tasks.py            # Tasks, ResearchCrew, daily counter
├── tools.py            # 4 custom LangChain tools
├── vector_store.py     # FAISS vector store manager
├── export.py           # PDF report generation
├── documents/          # Drop your documents here
├── Dockerfile          # Container definition
├── docker-compose.yml  # Multi-service deployment
└── requirements.txt    # Python dependencies
```

---

## 🆓 Free Tier Limits

| Provider | Free Limit | Role |
|---|---|---|
| **Groq** | 12,000 tokens/min | Primary LLM |
| **Gemini Flash** | 1M tokens/day | Auto-fallback |
| **FAISS** | Unlimited | Local vector search |
| **Embeddings** | Unlimited | Runs on CPU |
| **Total Cost** | **$0** | Forever free |

---

## 🧠 RAG Type Used

**Agentic RAG** — agents autonomously control the retrieval process rather than a single fixed retrieval step. Base layer is standard dense retrieval (FAISS + sentence-transformers). Agent layer adds autonomous search decisions and claim verification.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit: `git commit -m 'Add your feature'`
4. Push: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

<div align="center">

Built by [DivyaLathaSanaboyina](https://github.com/DivyaLathaSanaboyina)

**LangChain · CrewAI · FAISS · Groq · Gemini · Streamlit · FastAPI · Docker**



</div>
