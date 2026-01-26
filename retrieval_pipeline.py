from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os

load_dotenv()

def retrieve_documents(query, k=5):
    """
    Retrieve relevant documents from ChromaDB based on query
    
    Args:
        query: Question to search for
        k: Number of documents to retrieve
    """
    persist_directory = "db/chroma_db"
    
    # Check if database exists
    if not os.path.exists(persist_directory):
        raise FileNotFoundError(
            f"Vector database not found at {persist_directory}. "
            "Please run data_ingestion.py first to create the database."
        )
    
    # Initialize embeddings (must match the embeddings used during ingestion)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    # Load existing vector store
    db = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"}
    )
    
    # Create retriever
    retriever = db.as_retriever(
        search_type="similarity",  # or "mmr" for diversity
        search_kwargs={"k": k},
        score_threshold=0.3
    )
    
    # Retrieve documents
    relevant_docs = retriever.invoke(query)
    
    return relevant_docs


def main():
    # Example queries
    queries = [
        "Which organization is the parent company of Google?"
    ]
    
    for query in queries:
        print(f"\n{'='*80}")
        print(f"🔍 Query: {query}")
        print('='*80)
        
        try:
            relevant_docs = retrieve_documents(query, k=3)
            
            if not relevant_docs:
                print("❌ No relevant documents found")
                continue
            
            print(f"\n📚 Found {len(relevant_docs)} relevant documents:\n")
            
            for i, doc in enumerate(relevant_docs, 1):
                print(f"\n--- Document {i} ---")
                print(f"📄 Source: {doc.metadata.get('source', 'Unknown')}")
                print(f"📝 Content Preview:")
                # Show first 300 characters
                content = doc.page_content[:300].strip()
                print(f"{content}...")
                print("-" * 80)
                
        except Exception as e:
            print(f"❌ Error: {e}")
        
        combined_input = f"""Based on the followoing documents, answer the question: {query}\n\n"""


if __name__ == "__main__":
    main()