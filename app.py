import os
import csv
import time
import shutil
from dotenv import load_dotenv
from google import genai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.language_models.llms import LLM
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# config

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
UPLOADS_DIR = os.path.join(BASE_DIR, "data", "uploads")

os.makedirs(UPLOADS_DIR, exist_ok=True)

#splitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)

# loader

def _load_pdf(path):
    from langchain_community.document_loaders import PyPDFLoader
    return PyPDFLoader(path).load()


def _load_txt(path):
    from langchain_community.document_loaders import TextLoader
    return TextLoader(path, encoding="utf-8").load()


def _load_csv(path):
    docs = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            content = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
            docs.append(Document(page_content=content, metadata={"source": path}))
    return docs


def _load_docx(path):
    from langchain_community.document_loaders import Docx2txtLoader
    return Docx2txtLoader(path).load()


LOADERS = {
    ".pdf": _load_pdf,
    ".txt": _load_txt,
    ".csv": _load_csv,
    ".docx": _load_docx,
}


#gemini llm

class GeminiLLM(LLM):
    """Wrapper around Google Gemini with automatic model fallback."""

    def _call(self, prompt, stop=None):
        models_to_try = [
            "gemini-2.0-flash",
            "gemini-2.5-flash",
            "gemini-2.5-pro",
        ]
        for model in models_to_try:
            for attempt in range(3):
                try:
                    response = client.models.generate_content(
                        model=model, contents=prompt
                    )
                    return response.text
                except Exception as e:
                    err = str(e)
                    if any(code in err for code in ("503", "UNAVAILABLE", "429")):
                        time.sleep(2 ** attempt)
                    else:
                        raise
            print(f"[Gemini] {model} unavailable, trying next...")
        raise Exception("All Gemini models unavailable. Try again later.")

    @property
    def _llm_type(self):
        return "gemini"


#document store

class DocumentStore:
    """Manages documents in a ChromaDB-backed vector store."""

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
        )
        self._init_vectorstore()

    def _init_vectorstore(self):
        """Initialize or load the Chroma vector store."""
        self.vectorstore = Chroma(
            collection_name="qa_documents",
            embedding_function=self.embeddings,
            persist_directory=CHROMA_DIR,
        )

    def add_document(self, file_path, file_name):
        """Parse a file, split into chunks, and add to the vector store."""
        ext = os.path.splitext(file_name)[1].lower()
        loader = LOADERS.get(ext)
        if loader is None:
            raise ValueError(f"Unsupported file type: {ext}")

        raw_docs = loader(file_path)

        # Tag every chunk with the original file name
        for doc in raw_docs:
            doc.metadata["source"] = file_name

        chunks = splitter.split_documents(raw_docs)

        if not chunks:
            raise ValueError("No content could be extracted from the file.")

        self.vectorstore.add_documents(chunks)
        return len(chunks)

    def delete_document(self, file_name):
        """Remove all chunks associated with a file name."""
        collection = self.vectorstore._collection
        results = collection.get(where={"source": file_name})
        ids = results.get("ids", [])
        if ids:
            collection.delete(ids=ids)
        return len(ids)

    def list_documents(self):
        """Return a list of unique source file names in the store."""
        collection = self.vectorstore._collection
        all_meta = collection.get(include=["metadatas"])
        sources = set()
        for meta in all_meta.get("metadatas", []):
            if meta and "source" in meta:
                sources.add(meta["source"])
        return sorted(sources)

    def document_count(self):
        """Return total number of chunks in the store."""
        return self.vectorstore._collection.count()

    def get_retriever(self, k=6):
        """Return a retriever over the current vector store."""
        return self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": 20},
        )

    def reset(self):
        """Delete all documents and reset the store."""
        if os.path.exists(CHROMA_DIR):
            shutil.rmtree(CHROMA_DIR)
        self._init_vectorstore()


#qa chain builder

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful and knowledgeable assistant.
Answer the user's question using ONLY the provided context.
If the context contains relevant information, provide a detailed answer.
If the question asks for comparison, list differences clearly.
If you cannot find the answer in the context, say "I don't have enough information in the uploaded documents to answer this."

Context:
{context}

Question: {question}

Answer:""",
)


def build_qa_chain(retriever):
    """Build a RetrievalQA chain with the given retriever."""
    return RetrievalQA.from_chain_type(
        llm=GeminiLLM(),
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_PROMPT},
    )