import os
from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from retrieval_pipeline import retrieve_documents  # your existing retriever

# ------------------------------------------------------------------
# ENV SETUP
# ------------------------------------------------------------------
load_dotenv()

GOOGLE_API_KEY = os.getenv("gemini_key")
if not GOOGLE_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found in environment variables")

# ------------------------------------------------------------------
# LLM SETUP (LangChain Gemini)
# ------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=GOOGLE_API_KEY
)

# ------------------------------------------------------------------
# PROMPT TEMPLATE (RAG)
# ------------------------------------------------------------------
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a helpful assistant that answers questions STRICTLY using the provided context.

RULES:
1. Use ONLY the information in the context
2. If the answer is not present, say: "I don't know based on the provided documents"
3. Do NOT use external knowledge
4. Be concise and factual
5. Mention document numbers inline where relevant

Context:
{context}

Question:
{question}

Answer:
"""
)

# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------
def format_docs(docs):
    """Format retrieved documents into a readable context"""
    formatted = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", f"Document {i+1}")
        formatted.append(
            f"Document {i+1} (Source: {source}):\n{doc.page_content}"
        )
    return "\n\n".join(formatted)

# ------------------------------------------------------------------
# RAG PIPELINE
# ------------------------------------------------------------------
def rag_answer(query: str, k: int = 3, verbose: bool = False):
    try:
        # 1. Retrieve documents
        docs = retrieve_documents(query, k=k)

        if not docs:
            return {
                "query": query,
                "answer": "I don't know based on the provided documents",
                "sources": [],
                "num_sources": 0
            }

        # 2. Optional similarity sorting
        docs = sorted(
            docs,
            key=lambda d: d.metadata.get("similarity", 1),
            reverse=True
        )

        # 3. Build context
        context = format_docs(docs)

        if verbose:
            print(f"\n📚 Retrieved {len(docs)} documents")
            print(f"📝 Context length: {len(context)} characters\n")

        # 4. Build LCEL chain
        chain = prompt | llm

        # 5. Invoke LLM
        response = chain.invoke({
            "context": context,
            "question": query
        })

        answer = response.content.strip()

        # 6. Extract sources
        sources = list(set(
            doc.metadata.get("source", f"Document {i+1}")
            for i, doc in enumerate(docs)
        ))

        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "num_sources": len(docs)
        }

    except Exception as e:
        return {
            "query": query,
            "answer": "Error occurred during generation",
            "sources": [],
            "num_sources": 0,
            "error": str(e)
        }

# ------------------------------------------------------------------
# PRETTY PRINT
# ------------------------------------------------------------------
def pretty_print_result(result):
    print("\n" + "=" * 80)
    print(f"🔍 Query: {result.get('query', 'N/A')}")
    print("=" * 80)

    if "error" in result:
        print(f"\n❌ Error: {result['error']}")
        return

    print("\n💡 Answer:")
    print("-" * 80)
    print(result["answer"])
    print("-" * 80)

    print(f"\n📚 Sources ({result['num_sources']} documents):")
    if result["sources"]:
        for i, src in enumerate(result["sources"], 1):
            print(f"  {i}. {src}")
    else:
        print("  No sources found")

    print("=" * 80 + "\n")

# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
def main():
    queries = input("Enter your questions separated by semicolons (;): ").split(";")
    
    

    for q in queries:
        result = rag_answer(q, k=3, verbose=True)
        pretty_print_result(result)

if __name__ == "__main__":
    main()
