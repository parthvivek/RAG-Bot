import os
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    TextLoader,
    DirectoryLoader
)

from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings


# Load environment variables
load_dotenv()


# -------------------- LOAD DOCUMENTS --------------------
def load_documents(docs_path="docs"):
    # print("📄 Loading documents...")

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

    # print(f"✅ Loaded {len(documents)} documents")

    # for i, doc in enumerate(documents[:3]):
    #     print(f"\nDocument {i+1}")
    #     print(f"Source: {doc.metadata['source']}")
    #     print(f"Preview: {doc.page_content[:100]}...")

    return documents


# -------------------- SPLIT DOCUMENTS --------------------
def split_documents(documents, chunk_size=800, chunk_overlap=100):
    # print("\n✂️ Splitting documents into chunks...")

    splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_documents(documents)

    # print(f"✅ Created {len(chunks)} chunks")

    # for i, chunk in enumerate(chunks[:3]):
    #     print(f"\nChunk {i+1}")
    #     print(f"Source: {chunk.metadata['source']}")
    #     print(f"Length: {len(chunk.page_content)}")
    #     print(f"Preview: {chunk.page_content[:100]}...")

    return chunks


# -------------------- CREATE VECTOR STORE --------------------
from langchain_core.embeddings import FakeEmbeddings
from langchain_chroma import Chroma


def create_vector_store(chunks, persist_directory="db/chroma_db"):
    # print("\n🧠 Creating embeddings & storing in ChromaDB (FakeEmbeddings)...")

    # ✅ LangChain-only embeddings (no API, no billing)
    embeddings = FakeEmbeddings(size=768)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )

    # print("--------------Vector store created successfully------------")
    # print(f"📦 Persisted at: {persist_directory}")

    return vector_store


# -------------------- MAIN --------------------
def main():
    # print("\n🚀 Starting RAG Data Ingestion Pipeline\n")

    documents = load_documents()
    chunks = split_documents(documents)
    create_vector_store(chunks)

    # print("\n🎉 INGESTION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
