# 📄 DocChat: Dynamic RAG-based Question Answering System

DocChat is a powerful **Retrieval-Augmented Generation (RAG)** application that allows users to chat with their documents in real-time. Built with **Streamlit**, **LangChain**, and **Google Gemini**, it provides an intelligent layer over your private data.

---

## ✨ Features

- **🌐 Dynamic Knowledge Base**: Upload, delete, or reset documents (PDF, TXT, CSV, DOCX) while the app is running. The vector store updates instantly.
- **🤖 Intelligent Reasoning**: Leverages Google Gemini (with automatic fallback logic) to provide accurate, grounded answers.
- **🔍 Advanced Retrieval**: Uses ChromaDB and Max Marginal Relevance (MMR) search to find the most relevant and diverse context for every query.
- **📎 Source Transparency**: Every answer includes a list of sources, showing exactly which document was used to generate the response.
- **🎨 Premium UI**: A sleek, dark-themed interface built for a smooth user experience.

---

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **LLM**: [Google Gemini Pro / Flash](https://aistudio.google.com/)
- **Orchestration**: [LangChain](https://www.langchain.com/)
- **Vector Database**: [ChromaDB](https://www.trychroma.com/)
- **Embeddings**: [HuggingFace (all-MiniLM-L6-v2)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.9+
- A Google Gemini API Key ([Get one here](https://aistudio.google.com/app/apikey))

### 2. Clone the Repository

```bash
git clone https://github.com/Allen-Kurian-Thomas/RAG-based-Question-Answering-system..git
cd RAG-based-Question-Answering-system
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory and add your API key:

```env
GEMINI_API_KEY=your_api_key_here
```

### 5. Run the Application

```bash
streamlit run streamlit_app.py
```

---

## 📂 Project Structure

```text
├── app.py                # Core RAG logic, loaders, and Gemini wrapper
├── streamlit_app.py      # Streamlit UI and chat management
├── requirements.txt      # Project dependencies
├── .env                  # API keys (not tracked by Git)
├── .gitignore            # Git ignore rules
├── data/
│   ├── clean_laptops.csv # Sample dataset
│   └── uploads/          # Directory for temp document storage
└── chroma_db/            # Local vector database storage
```

---

## 📝 Usage

1. **Upload Documents**: Use the sidebar to upload your PDF, TXT, CSV, or DOCX files.
2. **Process**: Click "Process & Add" to embed the documents into the vector store.
3. **Chat**: Ask questions in the chat box. The AI will answer based _only_ on the documents you provided.
4. **Inspect**: Expand the "Sources" tab under any answer to see which files were used.

---

**Developed by Allen Kurian Thomas | Exult Global Intern**
