import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()


def load_faiss_index(faiss_path: str = "./faiss_httpx_index"):
    """Loads the local FAISS index using the same OpenAI embedding model."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.load_local(
        faiss_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def retrieve_chunks(
    question: str,
    k: int = 4,
    faiss_path: str = "./faiss_index"
) -> list[dict]:
    """
    Retrieves the top-k most relevant chunks and their similarity scores for a question.
    Note: FAISS returns L2 distance by default (lower score = higher similarity).
    """
    vectorstore = load_faiss_index(faiss_path)

    # Returns list of (Document, float) tuples
    results_with_scores = vectorstore.similarity_search_with_score(question, k=k)

    retrieved_items = []
    for doc, score in results_with_scores:
        retrieved_items.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "Unknown"),
            "section": doc.metadata.get("section", "General"),
            "score": float(score),  # Convert numpy.float32 to standard Python float
        })

    return retrieved_items


# --- Example Usage ---
if __name__ == "__main__":
    sample_question = "How do I configure timeouts in HTTPX?"
    top_chunks = retrieve_chunks(sample_question, k=3)

    print(f"Question: {sample_question}\n")
    for idx, item in enumerate(top_chunks, start=1):
        print(f"--- Rank {idx} | L2 Distance Score: {item['score']:.4f} ---")
        print(f"Source: {item['source']} | Section: {item['section']}")
        print(f"Content:\n{item['content'][:250]}...\n")
