import os
import shutil
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    TextLoader,
    DirectoryLoader
)

from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# Load environment variables
load_dotenv()


# -------------------- LOAD DOCUMENTS --------------------
def load_documents(docs_path="docs"):
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"Path '{docs_path}' does not exist")

    loader = DirectoryLoader(
        path=docs_path,
        glob="**/*.txt",
        loader_cls=TextLoader
    )

    documents = loader.load()

    if not documents:
        raise ValueError("No documents found inside docs folder")

    return documents


# -------------------- SPLIT DOCUMENTS --------------------
def split_documents(documents, chunk_size=800, chunk_overlap=100):
    splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_documents(documents)

    return chunks


# -------------------- CREATE VECTOR STORE --------------------
def create_vector_store(chunks, persist_directory="db/chroma_db"):
    # Delete existing database if it exists
    if os.path.exists(persist_directory):
        print(f"🗑️ Deleting existing database at {persist_directory}")
        shutil.rmtree(persist_directory)
    
    print("📦 Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("💾 Creating vector store...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )

    print(f"✅ Vector store created with {len(chunks)} chunks")
    return vector_store


# -------------------- MAIN --------------------
def main():
    print("\n🚀 Starting RAG Data Ingestion Pipeline\n")

    documents = load_documents()
    print(f"✅ Loaded {len(documents)} documents")
    
    chunks = split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks")
    
    create_vector_store(chunks)

    print("\n🎉 INGESTION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()