import os
from flask import Flask, request, render_template, jsonify
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
# We remove the OpenAI import and use HuggingFace embeddings
from langchain_huggingface import HuggingFaceEmbeddings
# For the LLM part, we'll use a local model via Ollama (free) instead of OpenAI
import requests
import json

# ========================
# CONFIG
# ========================

UPLOAD_FOLDER = "uploads"
DB_FOLDER = "vector_db"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DB_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# ========================
# GLOBALS - USING FREE MODELS
# ========================

vector_store = None

# ========================
# INITIALIZE FREE EMBEDDINGS
# ========================

print("🔄 Initializing FREE Sentence Transformers embeddings (this may download the model once)...")
# Using a small, efficient, and free model from Hugging Face
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",  # Lightweight and effective
    model_kwargs={'device': 'cpu'},  # Use CPU
    encode_kwargs={'normalize_embeddings': False}
)
print("✅ FREE Embeddings model loaded successfully!")

# ========================
# FREE LLM SETUP (via Ollama)
# ========================
# This requires installing Ollama and pulling a model like 'llama3.2' or 'mistral'
# Install from: https://ollama.com/
# Then run in terminal: `ollama pull mistral`

OLLAMA_URL = "http://localhost:11434/api/generate"  # Default Ollama URL
OLLAMA_MODEL = "mistral"  # You can change this to llama3.2, gemma, etc.

def ask_ollama_with_context(question, context_text):
    """Send a question with context to a local LLM via Ollama"""
    try:
        prompt = f"""Use the following context to answer the question at the end.
If you don't know the answer based on the context, just say you don't know.

Context:
{context_text}

Question: {question}

Answer based on the context:"""

        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1}  # Lower temperature for more factual answers
        }

        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "Sorry, I couldn't generate an answer.")
    except Exception as e:
        return f"Error querying local LLM: {str(e)}. Make sure Ollama is running (`ollama serve`)."

# Load existing database
def load_existing_db():
    global vector_store
    try:
        if os.path.exists(os.path.join(DB_FOLDER, "index.faiss")):
            vector_store = FAISS.load_local(
                DB_FOLDER,
                embeddings,
                allow_dangerous_deserialization=True
            )
            doc_count = vector_store.index.ntotal if hasattr(vector_store.index, 'ntotal') else "unknown"
            print(f"✅ FAISS database loaded with {doc_count} documents")
            return True
        else:
            print("ℹ️ No existing FAISS index found.")
            return False
    except Exception as e:
        print(f"❌ Error loading FAISS: {e}")
        return False

load_existing_db()

# ========================
# ROUTES (Updated for Free Models)
# ========================

@app.route("/")
def home():
    return render_template("upload.html")

@app.route("/upload", methods=["POST"])
def upload_pdf():
    global vector_store

    if "pdf" not in request.files:
        print("❌ No file part in request")
        return jsonify({"error": "No file sent"}), 400

    file = request.files["pdf"]

    if file.filename == "":
        print("❌ Empty filename")
        return jsonify({"error": "Empty filename"}), 400

    if not file.filename.lower().endswith(".pdf"):
        print(f"❌ Invalid file type: {file.filename}")
        return jsonify({"error": "Only PDF files are allowed"}), 400

    try:
        filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filename)
        print(f"📄 Processing PDF: {file.filename}")

        loader = PyPDFLoader(filename)
        documents = loader.load()
        print(f"📖 Loaded {len(documents)} pages")

        splitter = CharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separator="\n",
        )
        chunks = splitter.split_documents(documents)
        print(f"✂️ Split into {len(chunks)} chunks")

        # Create embeddings locally (FREE!)
        if vector_store is None:
            vector_store = FAISS.from_documents(chunks, embeddings)
            print("🆕 Created new FAISS database using FREE embeddings")
        else:
            vector_store.add_documents(chunks)
            print("📈 Added documents to existing FAISS database")

        vector_store.save_local(DB_FOLDER)
        print("💾 Saved FAISS database locally")

        doc_count = vector_store.index.ntotal if hasattr(vector_store.index, 'ntotal') else len(chunks)

        return jsonify({
            "success": True,
            "message": "PDF processed successfully with FREE embeddings!",
            "filename": file.filename,
            "pages": len(documents),
            "chunks": len(chunks),
            "total_documents": doc_count
        })

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        if 'filename' in locals() and os.path.exists(filename):
            os.remove(filename)
        return jsonify({"error": str(e)}), 500

@app.route("/ask", methods=["POST"])
def ask_question():
    if vector_store is None:
        return jsonify({"error": "No documents available. Please upload a PDF first."}), 400

    data = request.json
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please ask a question"}), 400

    print(f"❓ Question: {question}")

    try:
        docs = vector_store.similarity_search(question, k=3)
        context_text = "\n\n".join([doc.page_content for doc in docs])

        # Use FREE local LLM (Ollama)
        answer = ask_ollama_with_context(question, context_text)

        sources = []
        for i, doc in enumerate(docs):
            sources.append({
                "id": i + 1,
                "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                "page": doc.metadata.get("page", 0) + 1,
                "source": os.path.basename(doc.metadata.get("source", "Unknown"))
            })

        return jsonify({
            "success": True,
            "question": question,
            "answer": answer,
            "sources": sources,
            "sources_count": len(sources)
        })

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/status", methods=["GET"])
def get_status():
    db_exists = os.path.exists(os.path.join(DB_FOLDER, "index.faiss"))

    status_info = {
        "status": "ready" if vector_store else "waiting_for_pdf",
        "vector_db_exists": db_exists,
        "free_embeddings": True,
        "local_llm": "Ollama (" + OLLAMA_MODEL + ")",
        "document_count": vector_store.index.ntotal if vector_store and hasattr(vector_store.index, 'ntotal') else 0
    }

    return jsonify(status_info)

if __name__ == "__main__":
    print("=" * 50)
    print("🚀 Starting FREE Flask RAG Application")
    print("=" * 50)
    print("💰 Using FREE local models - No OpenAI costs!")
    print(f"📁 Upload folder: {os.path.abspath(UPLOAD_FOLDER)}")
    print(f"📁 Vector DB folder: {os.path.abspath(DB_FOLDER)}")
    print(f"🔤 Embeddings: sentence-transformers/all-MiniLM-L6-v2")
    print(f"🧠 LLM: Ollama ({OLLAMA_MODEL})")
    print("🌐 Server running on http://127.0.0.1:5000")
    print("=" * 50)
    print("\n⚠️  PREREQUISITES for local LLM (Ollama):")
    print("   1. Install Ollama from https://ollama.com/")
    print(f"   2. Run in terminal: `ollama pull {OLLAMA_MODEL}`")
    print("   3. Start Ollama: `ollama serve` (keep this running)")
    print("=" * 50)

    app.run(debug=True, host='0.0.0.0', port=5000)