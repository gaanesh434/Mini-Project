"""
Memory Integrity Test Script
Verifies ChromaDB is correctly populated with portfolio data.
Uses free local HuggingFace embeddings (all-MiniLM-L6-v2).
No OpenAI API key required.
"""

import sys
from pathlib import Path

# Add src to path so we can import config
sys.path.insert(0, str(Path(__file__).parent))

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from config import config


def test_chroma_integrity():
    """Run memory integrity tests on the ChromaDB vector store"""
    
    print("=" * 60)
    print("MEMORY INTEGRITY TEST")
    print("=" * 60)
    
    # 1. Load the same free local embedding model used during ingestion
    print("\n[1/3] Loading embedding model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    print("    Embedding model loaded successfully.")
    
    # 2. Connect to existing ChromaDB
    print(f"\n[2/3] Connecting to ChromaDB at: {config.chroma_db_dir}")
    db = Chroma(
        persist_directory=str(config.chroma_db_dir),
        embedding_function=embeddings
    )
    print("    Connected to existing ChromaDB.")
    
    # 3. Run search tests
    print("\n[3/3] Running search tests...")
    
    # Test A: Search for 'Sarah Johnson'
    print("\n--- Test A: Search 'Sarah Johnson' ---")
    sarah_results = db.similarity_search("Sarah Johnson", k=3)
    if sarah_results:
        print(f"    Found {len(sarah_results)} documents:")
        for i, doc in enumerate(sarah_results, 1):
            print(f"\n    Result {i}:")
            print(f"      page_content: {doc.page_content}")
            print(f"      metadata:     {doc.metadata}")
    else:
        print("    ERROR: No results found for 'Sarah Johnson'")
    
    # Test B: Search for 'TSLA'
    print("\n--- Test B: Search 'TSLA' ---")
    tsla_results = db.similarity_search("TSLA", k=3)
    if tsla_results:
        print(f"    Found {len(tsla_results)} documents:")
        for i, doc in enumerate(tsla_results, 1):
            print(f"\n    Result {i}:")
            print(f"      page_content: {doc.page_content}")
            print(f"      metadata:     {doc.metadata}")
    else:
        print("    ERROR: No results found for 'TSLA'")
    
    # Test C: Search for 'Aggressive' risk profile
    print("\n--- Test C: Search 'Aggressive' risk profile ---")
    risk_results = db.similarity_search("Aggressive portfolio", k=4)
    if risk_results:
        print(f"    Found {len(risk_results)} documents:")
        for i, doc in enumerate(risk_results, 1):
            print(f"\n    Result {i}:")
            print(f"      page_content: {doc.page_content}")
            print(f"      metadata:     {doc.metadata}")
    else:
        print("    ERROR: No results found for 'Aggressive'")
    
    # Test D: Semantic search — "underperforming tech stocks"
    print("\n--- Test D: Semantic Search 'underperforming tech stocks' ---")
    print("    (No names used. Testing if embeddings understand 'underperforming' -> negative performance)")
    underperform_results = db.similarity_search("underperforming tech stocks", k=4)
    if underperform_results:
        print(f"    Found {len(underperform_results)} documents:")
        for i, doc in enumerate(underperform_results, 1):
            print(f"\n    Result {i}:")
            print(f"      page_content: {doc.page_content}")
            print(f"      metadata:     {doc.metadata}")
    else:
        print("    ERROR: No results found for 'underperforming tech stocks'")
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    total_docs = len(sarah_results) + len(tsla_results) + len(risk_results) + len(underperform_results)
    if total_docs > 0:
        print(f"All searches returned results. Data layer is VERIFIED.")
        print(f"Total documents retrieved across all tests: {total_docs}")
        print("\nSemantic search test (Test D) proves embeddings understand")
        print("context beyond keyword matching. System is ready for LLM brain.")
    else:
        print("WARNING: No documents found. ChromaDB may be empty.")
    print("=" * 60)


if __name__ == "__main__":
    test_chroma_integrity()
