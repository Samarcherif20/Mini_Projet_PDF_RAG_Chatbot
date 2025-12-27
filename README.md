# PDF RAG Chatbot

A Flask-based Retrieval-Augmented Generation (RAG) system that lets you upload PDFs and ask questions about their content using **free, local AI models** (Ollama & Sentence Transformers).

## ✨ Features
- 📤 **Upload PDFs** and automatically chunk & index them.
- 🧠 **Local & Free**: Uses Ollama for LLM and Sentence Transformers for embeddings—no API costs.
- 💬 **Interactive Chat Interface**: Clean web UI to ask questions and get answers with sources.
- ⚡ **FAISS Vector Store**: For fast and efficient similarity search.

## 🚀 Quick Start
1.  **Clone the repo & install dependencies:**
    ```bash
    git clone https://github.com/your-username/pdf-rag-chatbot.git
    cd pdf-rag-chatbot
    pip install -r requirements.txt
    ```
2.  **Install & run Ollama:**
    ```bash
    # Install from https://ollama.com/
    ollama pull mistral
    ollama serve
    ```
3.  **Run the Flask application:**
    ```bash
    python app.py
    ```
4.  **Open your browser** to `http://127.0.0.1:5000`

## 🛠️ Tech Stack
- **Backend**: Python, Flask
- **AI/ML**: LangChain, Ollama, Sentence Transformers, FAISS
- **Frontend**: HTML, CSS, JavaScript

